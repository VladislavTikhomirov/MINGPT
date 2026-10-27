"""Memory controls: does the slow pathway use the *content* of memory?

A drop in validation loss when memory is switched on is not evidence that the
model reads the memory. The adapter can also learn a content-free bias that
fires whenever *any* context is present (a "this is a dialogue" shift). This
module separates the two by evaluating the same token windows under five
memory conditions:

    true      the dialogue's own persona facts (what the model was trained with)
    shuffled  the persona facts of a different dialogue
    random    K random graph nodes
    zeros     K zero vectors (a context is present, but it carries no content)
    empty     K = 0 (the adapter short-circuits to zeros)

Reading the results:
    empty - true        headline "memory lift" (what train_masked logs as `lift`)
    shuffled - true     content-specific lift: the part that depends on WHICH
                        facts are in memory. This is the number that matters.
    empty - zeros       content-free lift: what the adapter gains from the mere
                        presence of a context.

Losses are also split into persona-word tokens (target tokens whose text is
part of one of the dialogue's persona-fact words) and all other tokens, because
only a few percent of tokens depend on the persona and their signal is
otherwise averaged away. The persona-word match is lexical: whole words rebuilt
from BPE pieces, matched exactly or up to a short suffix (dog/dogs).

Confidence intervals are bootstrapped over dialogues (not windows), so windows
from the same dialogue are not treated as independent.

Usage:
  python -m gpt.viz.memory_controls runs/personachat-masked-frozen/ckpt_002000.npz
  python -m gpt.viz.memory_controls <ckpt> --graph runs/<run>/graph_002000 --max-windows 200

Writes memory_controls.json and memory_controls.md next to the checkpoint
(or into --out-dir).
"""
import argparse
import json
import re
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np

from gpt.config import GPTConfig
from gpt.memory.graph import KnowledgeGraph
from gpt.memory.mem_gpt import mem_gpt_forward
from gpt.nn.ops import log_softmax

CONDITIONS = ("true", "shuffled", "random", "zeros", "empty")
_WORD_RE = re.compile(r"[a-z']+")
_LETTERS_RE = re.compile(r"[^a-z']")


# --------------------------------------------------------------------------- helpers
def pack_context_ids(graph: KnowledgeGraph, facts: list[str], k_context: int) -> list[int]:
    """Same semantics as MaskedLoader._pack_context_ids: resolve up to K distinct
    facts to node ids, repeat the last one to pad, -1 sentinel if none resolve."""
    resolved: list[int] = []
    for f in facts:
        nid = graph.id_of(f)
        if nid is not None and nid not in resolved:
            resolved.append(nid)
        if len(resolved) >= k_context:
            break
    if not resolved:
        return [-1] * k_context
    while len(resolved) < k_context:
        resolved.append(resolved[-1])
    return resolved


def ids_to_context(graph: KnowledgeGraph, ctx_ids: np.ndarray) -> np.ndarray:
    """(B, K) node ids -> (B, K, D) embeddings; -1 -> zero row (as in training)."""
    B, K = ctx_ids.shape
    out = np.zeros((B, K, graph.d_model), dtype=np.float32)
    valid = ctx_ids >= 0
    out[valid] = graph.E[ctx_ids[valid]]
    return out


def token_nll(params, cfg: GPTConfig, x, y, context) -> np.ndarray:
    """Per-token negative log-likelihood, shape (B, T)."""
    logits, _, _ = mem_gpt_forward(x, params, cfg, graph_context=context)
    lp = log_softmax(logits, axis=-1)
    return -np.take_along_axis(lp, y[..., None], axis=-1)[..., 0]


def make_token_text(tokenizer):
    """Cache of token id -> lowercase decoded piece (whitespace kept, so word
    boundaries can be recovered: this BPE emits whitespace as its own tokens)."""
    cache: dict[int, str] = {}

    def tok_text(t: int) -> str:
        if t not in cache:
            cache[t] = tokenizer.decode([int(t)]).lower()
        return cache[t]
    return tok_text


def _word_matches(word: str, persona_words: set[str], min_len: int) -> bool:
    """Exact match, or a small inflection (dog/dogs, bake/baking) of a persona word."""
    if len(word) < min_len:
        return False
    if word in persona_words:
        return True
    for w in persona_words:
        short, long_ = (word, w) if len(word) <= len(w) else (w, word)
        if len(short) >= min_len and long_.startswith(short) and len(long_) - len(short) <= 3:
            return True
    return False


def persona_word_mask(y: np.ndarray, facts_per_row: list[list[str]], tok_text,
                      min_len: int = 3) -> np.ndarray:
    """True for every target token that is part of a whole word matching one of
    that row's persona-fact words. Words are rebuilt from runs of BPE pieces
    between whitespace/special tokens, so 'the' never matches inside 'brother'.
    A word cut off at the start of a window is matched on its visible part."""
    mask = np.zeros(y.shape, dtype=bool)
    for b, facts in enumerate(facts_per_row):
        words = set()
        for f in facts:
            words |= {w for w in _WORD_RE.findall(f.lower()) if len(w) >= min_len}
        if not words:
            continue
        group: list[int] = []
        pieces: list[str] = []

        def flush():
            if group:
                word = _LETTERS_RE.sub("", "".join(pieces))
                if _word_matches(word, words, min_len):
                    mask[b, group] = True
            group.clear(); pieces.clear()

        for t in range(y.shape[1]):
            piece = tok_text(int(y[b, t]))
            if piece.strip() == "" or piece.startswith("<|") or any(ch.isspace() for ch in piece):
                flush()
                continue
            group.append(t); pieces.append(piece)
        flush()
    return mask


def build_windows(records: list[dict], ctx: int, max_windows: int | None = None):
    """Deterministic windows that score every target token of every dialogue exactly
    once: non-overlapping windows of `ctx`, plus one end-aligned tail window that
    scores only the tokens the earlier windows did not reach.
    Returns a list of (dialogue_index, x_row, y_row, score_mask_row)."""
    out = []
    for di, rec in enumerate(records):
        tok = np.asarray(rec["input_ids"])
        n_targets = len(tok) - 1
        if n_targets < ctx:
            continue
        covered = 0
        start = 0
        while start + ctx <= n_targets:
            out.append((di, tok[start:start + ctx], tok[start + 1:start + ctx + 1], np.ones(ctx, bool)))
            covered = start + ctx
            start += ctx
        if covered < n_targets:                       # tail: align to the end, score the rest
            start = n_targets - ctx
            score = np.zeros(ctx, bool)
            score[covered - start:] = True
            out.append((di, tok[start:start + ctx], tok[start + 1:start + ctx + 1], score))
    if max_windows is not None and len(out) > max_windows:
        keep = np.linspace(0, len(out) - 1, max_windows).round().astype(int)
        out = [out[i] for i in keep]
    return out


def _bootstrap_ratio(num: np.ndarray, den: np.ndarray, n_boot: int, rng) -> tuple[float, float, float]:
    """Mean of a per-token quantity, CI by resampling dialogues: sum(num)/sum(den)."""
    keep = den > 0
    num, den = num[keep], den[keep]
    if len(den) == 0:
        return float("nan"), float("nan"), float("nan")
    point = num.sum() / den.sum()
    idx = rng.integers(0, len(den), size=(n_boot, len(den)))
    sims = num[idx].sum(1) / den[idx].sum(1)
    return float(point), float(np.percentile(sims, 2.5)), float(np.percentile(sims, 97.5))


# --------------------------------------------------------------------------- main evaluation
def evaluate_controls(params, cfg: GPTConfig, graph: KnowledgeGraph, records: list[dict],
                      tokenizer=None, ctx: int = 64, k_context: int = 4, batch_size: int = 32,
                      max_windows: int | None = None, seed: int = 0, n_boot: int = 2000,
                      conditions=CONDITIONS, verbose: bool = False) -> dict:
    """Evaluate every window under each memory condition. `tokenizer` is only used
    for the persona-word split; pass None to skip it."""
    assert "true" in conditions and "empty" in conditions
    rng = np.random.default_rng(seed)
    n_dlg = len(records)
    assert n_dlg >= 2, "need at least two dialogues to build the shuffled control"
    true_ids = [pack_context_ids(graph, r["persona_facts"], k_context) for r in records]
    # shuffled: dialogue i reads dialogue (i+1)'s facts — a derangement over dialogues
    shuf_ids = [true_ids[(i + 1) % n_dlg] for i in range(n_dlg)]
    tok_text = make_token_text(tokenizer) if tokenizer is not None else None

    windows = build_windows(records, ctx, max_windows)
    D = graph.d_model
    # per-dialogue accumulators: sums of NLL and token counts, all / persona tokens
    sums = {c: np.zeros((n_dlg, 2)) for c in conditions}      # [:,0]=all, [:,1]=persona
    cnt = np.zeros((n_dlg, 2))
    for s in range(0, len(windows), batch_size):
        chunk = windows[s:s + batch_size]
        dids = np.array([w[0] for w in chunk])
        x = np.stack([w[1] for w in chunk]).astype(np.int64)
        y = np.stack([w[2] for w in chunk]).astype(np.int64)
        sm = np.stack([w[3] for w in chunk])               # which targets this window scores
        B = len(chunk)
        ci_true = np.array([true_ids[d] for d in dids])
        ci_shuf = np.array([shuf_ids[d] for d in dids])
        ctxs = {
            "true": ids_to_context(graph, ci_true),
            "shuffled": ids_to_context(graph, ci_shuf),
            "random": graph.E[rng.integers(0, graph.n_nodes, size=(B, k_context))].astype(np.float32),
            "zeros": np.zeros((B, k_context, D), np.float32),
            "empty": np.zeros((B, 0, D), np.float32),
        }
        if tok_text is not None:
            pm = persona_word_mask(y, [records[d]["persona_facts"] for d in dids], tok_text)
        else:
            pm = np.zeros(y.shape, dtype=bool)
        pm &= sm
        np.add.at(cnt, dids, np.stack([sm.sum(1), pm.sum(1)], 1))
        for c in conditions:
            nll = token_nll(params, cfg, x, y, ctxs[c]) * sm
            np.add.at(sums[c], dids, np.stack([nll.sum(1), (nll * pm).sum(1)], 1))
        if verbose:
            print(f"  windows {min(s + batch_size, len(windows))}/{len(windows)}", flush=True)

    res = {"n_dialogues": int((cnt[:, 0] > 0).sum()), "n_windows": len(windows),
           "n_tokens": int(cnt[:, 0].sum()), "n_persona_tokens": int(cnt[:, 1].sum()),
           "ctx": ctx, "k_context": k_context, "conditions": {}, "lifts": {}}
    for c in conditions:
        a = sums[c][:, 0].sum() / cnt[:, 0].sum()
        p = sums[c][:, 1].sum() / max(cnt[:, 1].sum(), 1)
        o = (sums[c][:, 0] - sums[c][:, 1]).sum() / max((cnt[:, 0] - cnt[:, 1]).sum(), 1)
        res["conditions"][c] = {"all": float(a), "persona": float(p), "other": float(o)}

    boot = np.random.default_rng(seed + 1)

    def lift(minuend: str, subtrahend: str, col: int) -> dict:
        num = sums[minuend][:, col] - sums[subtrahend][:, col]
        m, lo, hi = _bootstrap_ratio(num, cnt[:, col], n_boot, boot)
        return {"mean": m, "ci95": [lo, hi]}

    res["lifts"]["headline (empty - true)"] = {"all": lift("empty", "true", 0), "persona": lift("empty", "true", 1)}
    if "shuffled" in conditions:
        res["lifts"]["content-specific (shuffled - true)"] = {"all": lift("shuffled", "true", 0),
                                                               "persona": lift("shuffled", "true", 1)}
    if "zeros" in conditions:
        res["lifts"]["content-free (empty - zeros)"] = {"all": lift("empty", "zeros", 0),
                                                         "persona": lift("empty", "zeros", 1)}
    if "random" in conditions:
        res["lifts"]["vs random (random - true)"] = {"all": lift("random", "true", 0),
                                                      "persona": lift("random", "true", 1)}
    return res


def quick_controls(params, cfg: GPTConfig, graph: KnowledgeGraph, x, y, ctx_ids) -> dict:
    """Cheap per-batch controls for use inside a training loop's eval: mean loss
    with true, shuffled (rows rolled by one), zero-vector and empty contexts."""
    B, K = ctx_ids.shape
    D = graph.d_model
    ctxs = {
        "true": ids_to_context(graph, ctx_ids),
        "shuffled": ids_to_context(graph, np.roll(ctx_ids, 1, axis=0)),
        "zeros": np.zeros((B, K, D), np.float32),
        "empty": np.zeros((B, 0, D), np.float32),
    }
    out = {}
    for c, ctxv in ctxs.items():
        _, loss, _ = mem_gpt_forward(x, params, cfg, graph_context=ctxv, targets=y)
        out[c] = float(loss)
    return out


# --------------------------------------------------------------------------- reporting
def format_markdown(res: dict, title: str = "Memory controls") -> str:
    lines = [f"# {title}", "",
             f"{res['n_dialogues']} dialogues, {res['n_windows']} windows of {res['ctx']} tokens, "
             f"{res['n_tokens']:,} target tokens, of which {res['n_persona_tokens']:,} "
             f"({100 * res['n_persona_tokens'] / max(res['n_tokens'], 1):.1f}%) are persona-word tokens. "
             f"K = {res['k_context']} memory slots.", "",
             "## Validation loss (nats/token)", "",
             "| memory condition | all tokens | persona-word tokens | other tokens |",
             "|---|---|---|---|"]
    for c, v in res["conditions"].items():
        lines.append(f"| {c} | {v['all']:.4f} | {v['persona']:.4f} | {v['other']:.4f} |")
    lines += ["", "## Lifts (positive = the first condition is worse than `true`), 95% CI over dialogues", "",
              "| comparison | all tokens | persona-word tokens |", "|---|---|---|"]
    for name, v in res["lifts"].items():
        a, p = v["all"], v["persona"]
        lines.append(f"| {name} | {a['mean']:+.4f} [{a['ci95'][0]:+.4f}, {a['ci95'][1]:+.4f}] | "
                     f"{p['mean']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}] |")
    head = res["lifts"]["headline (empty - true)"]["all"]["mean"]
    cs = res["lifts"].get("content-specific (shuffled - true)", {}).get("all", {}).get("mean")
    if cs is not None and head > 0:
        lines += ["", f"Content-specific share of the headline lift (all tokens): "
                      f"{100 * cs / head:.0f}% ({cs:+.4f} of {head:+.4f})."]
    return "\n".join(lines) + "\n"


def _default_graph_stem(ckpt: Path) -> Path:
    m = re.search(r"ckpt_(\d+)", ckpt.stem)
    if m:
        cand = ckpt.parent / f"graph_{m.group(1)}"
        if cand.with_suffix(".npz").exists():
            return cand
    return ckpt.parent / "graph_init"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoint")
    ap.add_argument("--config", default=None, help="defaults to config.json next to the checkpoint")
    ap.add_argument("--graph", default=None, help="graph stem; defaults to graph_<step> or graph_init")
    ap.add_argument("--data-dir", default="data/personachat_masked")
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--tokenizer-dir", default="data/personachat_bpe")
    ap.add_argument("--ctx", type=int, default=64)
    ap.add_argument("--k-context", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-windows", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    from gpt.tokenizer.bpe import BPETokenizer

    ckpt = Path(args.checkpoint)
    cfg = GPTConfig(**json.loads(Path(args.config or ckpt.parent / "config.json").read_text()))
    params = {k: v for k, v in np.load(ckpt).items()}
    graph = KnowledgeGraph.load(Path(args.graph) if args.graph else _default_graph_stem(ckpt))
    tokenizer = BPETokenizer.load(args.tokenizer_dir)
    with (Path(args.data_dir) / f"{args.split}.jsonl").open() as f:
        records = [json.loads(line) for line in f]
    records = [r for r in records if len(r["input_ids"]) >= args.ctx + 1]  # same filter as MaskedLoader
    print(f"checkpoint {ckpt}  graph {graph.n_nodes:,} nodes  {len(records)} {args.split} dialogues")

    res = evaluate_controls(params, cfg, graph, records, tokenizer, ctx=args.ctx,
                            k_context=args.k_context, batch_size=args.batch_size,
                            max_windows=args.max_windows, seed=args.seed, n_boot=args.n_boot,
                            verbose=True)
    res["checkpoint"] = str(ckpt)
    out_dir = Path(args.out_dir) if args.out_dir else ckpt.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "memory_controls.json").write_text(json.dumps(res, indent=2))
    md = format_markdown(res, title=f"Memory controls: {ckpt}")
    (out_dir / "memory_controls.md").write_text(md)
    print()
    print(md)
    print(f"wrote {out_dir / 'memory_controls.json'} and {out_dir / 'memory_controls.md'}")


if __name__ == "__main__":
    main()
