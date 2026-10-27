"""Tests for gpt.viz.memory_controls."""
import numpy as np

from gpt.config import GPTConfig
from gpt.memory.graph import KnowledgeGraph
from gpt.memory.mem_gpt import init_slow_params
from gpt.nn.init import init_params
from gpt.viz.memory_controls import (
    build_windows,
    evaluate_controls,
    ids_to_context,
    pack_context_ids,
    persona_word_mask,
    quick_controls,
)

CFG = GPTConfig(vocab_size=17, ctx=8, n_layer=2, n_head=2, d_model=8)


def _graph(n=6, seed=0):
    g = KnowledgeGraph(max_nodes=16, d_model=CFG.d_model)
    rng = np.random.default_rng(seed)
    for i in range(n):
        g.add_node(f"fact{i}", rng.standard_normal(CFG.d_model).astype(np.float32))
    return g


def _records(n=4, length=20, seed=0):
    rng = np.random.default_rng(seed)
    return [{"input_ids": rng.integers(0, CFG.vocab_size, size=length).tolist(),
             "persona_facts": [f"fact{i}", f"fact{(i + 1) % 6}"]} for i in range(n)]


def _params(nonzero_adapter: bool):
    p = dict(init_params(CFG, seed=0))
    slow = init_slow_params(CFG, seed=1)
    if nonzero_adapter:
        rng = np.random.default_rng(3)
        for k in slow:
            if k.endswith("cross.o.W"):
                slow[k] = rng.normal(0, 0.3, size=slow[k].shape).astype(np.float32)
    p.update(slow)
    return p


def test_pack_context_ids_matches_loader_semantics():
    g = _graph()
    assert pack_context_ids(g, ["fact1", "fact2"], 4) == [1, 2, 2, 2]          # pad by repeating last
    assert pack_context_ids(g, ["fact1", "fact1", "fact3"], 2) == [1, 3]       # dedupe, cap at K
    assert pack_context_ids(g, ["unknown"], 3) == [-1, -1, -1]                 # sentinel
    ctx = ids_to_context(g, np.array([[0, -1]]))
    assert np.allclose(ctx[0, 0], g.E[0]) and np.allclose(ctx[0, 1], 0)


def test_build_windows_scores_every_target_exactly_once():
    recs = _records(n=2, length=20)                           # 19 targets per dialogue
    w = build_windows(recs, ctx=6)
    # windows at 0, 6, 12 cover targets 0..17; tail window at 13 scores only target 18
    assert len(w) == 2 * 4
    di, x, y, sm = w[1]
    assert di == 0 and np.array_equal(x, recs[0]["input_ids"][6:12])
    assert np.array_equal(y, recs[0]["input_ids"][7:13]) and sm.all()
    di, x, y, sm = w[3]
    assert np.array_equal(y, recs[0]["input_ids"][14:20]) and sm.tolist() == [False] * 5 + [True]
    assert sum(int(win[3].sum()) for win in w if win[0] == 0) == 19


def test_zero_init_adapter_makes_all_conditions_identical():
    """cross.o.* is zero-initialised, so no memory condition can change the loss."""
    res = evaluate_controls(_params(False), CFG, _graph(), _records(), tokenizer=None,
                            ctx=6, k_context=3, batch_size=4, n_boot=50)
    losses = [v["all"] for v in res["conditions"].values()]
    assert np.allclose(losses, losses[0], atol=1e-6)
    for v in res["lifts"].values():
        assert abs(v["all"]["mean"]) < 1e-6


def test_active_adapter_separates_conditions():
    res = evaluate_controls(_params(True), CFG, _graph(), _records(), tokenizer=None,
                            ctx=6, k_context=3, batch_size=4, n_boot=50)
    c = res["conditions"]
    assert abs(c["true"]["all"] - c["empty"]["all"]) > 1e-4
    assert abs(c["true"]["all"] - c["shuffled"]["all"]) > 1e-6
    lo, hi = res["lifts"]["headline (empty - true)"]["all"]["ci95"]
    assert lo <= res["lifts"]["headline (empty - true)"]["all"]["mean"] <= hi


def test_quick_controls_true_and_empty_match_direct_forward():
    from gpt.memory.mem_gpt import mem_gpt_forward
    p, g = _params(True), _graph()
    rng = np.random.default_rng(5)
    x = rng.integers(0, CFG.vocab_size, size=(3, 6)); y = rng.integers(0, CFG.vocab_size, size=(3, 6))
    ci = np.array([[0, 1], [2, 3], [4, -1]])
    qc = quick_controls(p, CFG, g, x, y, ci)
    _, l_true, _ = mem_gpt_forward(x, p, CFG, graph_context=ids_to_context(g, ci), targets=y)
    _, l_empty, _ = mem_gpt_forward(x, p, CFG, graph_context=None, targets=y)
    assert abs(qc["true"] - l_true) < 1e-9 and abs(qc["empty"] - l_empty) < 1e-9


def test_persona_word_mask():
    # pieces as the BPE emits them: whitespace is its own token, words may span pieces
    text = {1: "pizza.", 2: " ", 3: "the", 4: "fire", 5: "fi", 6: "gh", 7: "ter", 8: "dogs", 9: "<|b|>"}
    y = np.array([[1, 2, 3, 2, 4, 5, 6, 7, 2, 8, 9]])
    m = persona_word_mask(y, [["pizza", "brother firefighter", "dog"]], lambda t: text[t])
    # pizza. -> pizza (match); the (no: not a substring match any more); fire|fi|gh|ter -> firefighter
    # (all four pieces marked); dogs ~ dog (inflection)
    assert m.tolist() == [[True, False, False, False, True, True, True, True, False, True, False]]
