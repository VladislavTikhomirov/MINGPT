"""Identity test: with zero-init cross.o.* and an empty graph context, the
memory-augmented GPT must produce logits bit-identical to the base GPT."""
import numpy as np

from gpt.config import GPTConfig
from gpt.memory.mem_gpt import init_slow_params, mem_gpt_backward, mem_gpt_forward
from gpt.nn.gpt import gpt_backward, gpt_forward
from gpt.nn.init import init_params


def _merge(base, slow):
    out = dict(base)
    out.update(slow)
    return out


def test_mem_gpt_identity_with_empty_graph():
    cfg = GPTConfig(vocab_size=17, ctx=6, n_layer=2, n_head=2, d_model=8)
    base = init_params(cfg, seed=0)
    slow = init_slow_params(cfg, seed=1)  # cross.o.* are zero
    full = _merge(base, slow)

    rng = np.random.default_rng(0)
    ids = rng.integers(0, cfg.vocab_size, size=(2, cfg.ctx))
    targets = rng.integers(0, cfg.vocab_size, size=(2, cfg.ctx))

    logits_base, loss_base, _ = gpt_forward(ids, base, cfg, targets)
    logits_mem, loss_mem, _ = mem_gpt_forward(ids, full, cfg, graph_context=None, targets=targets)

    assert np.allclose(logits_mem, logits_base), \
        f"max diff = {np.max(np.abs(logits_mem - logits_base))}"
    assert abs(loss_mem - loss_base) < 1e-10


def test_mem_gpt_grad_matches_base_on_shared_params():
    """With empty context and zero adapter output, gradients on the shared
    parameters (wte, wpe, ln_f, head, self-attn, ffn) must match the base model's
    gradients. Adapter params should get zero gradient because their contribution
    to the output is zero."""
    cfg = GPTConfig(vocab_size=17, ctx=6, n_layer=2, n_head=2, d_model=8)
    base = {k: v.astype(np.float64) for k, v in init_params(cfg, seed=0).items()}
    slow = {k: v.astype(np.float64) for k, v in init_slow_params(cfg, seed=1).items()}
    full = _merge(base, slow)

    rng = np.random.default_rng(2)
    ids = rng.integers(0, cfg.vocab_size, size=(2, cfg.ctx))
    targets = rng.integers(0, cfg.vocab_size, size=(2, cfg.ctx))

    _, _, cache_base = gpt_forward(ids, base, cfg, targets)
    grads_base = gpt_backward(cache_base, base, cfg)

    _, _, cache_mem = mem_gpt_forward(ids, full, cfg, graph_context=None, targets=targets)
    grads_mem, _ = mem_gpt_backward(cache_mem, full, cfg)

    for name in grads_base:
        err = np.max(np.abs(grads_base[name] - grads_mem[name]))
        assert err < 1e-9, f"grad mismatch on {name}: err={err}"

    # cross.q.* and cross.kv.* receive gradient from zero output projection,
    # which multiplies through by 0 -> zero grad expected.
    # (LN_slow and cross.o.* also see zero grad in the empty-context case.)
    for k, g in grads_mem.items():
        if ".ln_slow." in k or ".cross." in k:
            assert np.allclose(g, 0), f"expected zero grad on adapter param {k}, got max {np.abs(g).max()}"


def test_mem_gpt_forward_with_nonempty_context_changes_output():
    """Sanity: with non-zero cross.o.W and a real context, output should differ from base."""
    cfg = GPTConfig(vocab_size=17, ctx=6, n_layer=2, n_head=2, d_model=8)
    base = init_params(cfg, seed=0)
    slow = init_slow_params(cfg, seed=1)
    # give cross.o non-zero weights so the slow pathway can actually contribute
    for k in slow:
        if k.endswith("cross.o.W"):
            slow[k] = np.random.default_rng(3).normal(0, 0.02, size=slow[k].shape).astype(np.float32)
    full = _merge(base, slow)

    rng = np.random.default_rng(0)
    ids = rng.integers(0, cfg.vocab_size, size=(2, cfg.ctx))
    context = rng.standard_normal((3, cfg.d_model)).astype(np.float32)

    logits_base, _, _ = gpt_forward(ids, base, cfg)
    logits_mem, _, _ = mem_gpt_forward(ids, full, cfg, graph_context=context)

    diff = np.max(np.abs(logits_mem - logits_base))
    assert diff > 1e-3, f"expected non-trivial change with real context, got max diff {diff}"
