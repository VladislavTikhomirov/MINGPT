"""Persona-MASKED training regime.

Every batch element is a single dialogue whose persona block is *not* in the
token sequence — only the dialogue turns. The persona facts are supplied via
the graph pathway as cross-attention context. This creates the training signal
the previous mem run was missing: the LM loss for persona-conditioned tokens
is only reducible by USING the cross-attention pathway.

Batching: fixed ctx (default 64), fixed K persona facts per sample. If a
dialogue has fewer than K persona facts, we repeat the last fact to pad
(no masking needed — same fact twice is a valid context).

Usage:
  python -m gpt.memory.train_masked \\
    --base-ckpt runs/personachat-base/ckpt_002000.npz \\
    --data-dir data/personachat_masked \\
    --run-dir runs/personachat-masked \\
    --ctx 64 --k-context 4 --lr 3e-4 --max-steps 2000
"""
import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np

from gpt.config import GPTConfig
from gpt.memory.build_graph import build_from_personachat
from gpt.memory.ewc import compute_fisher, ewc_penalty, merge_grads_
from gpt.memory.graph import KnowledgeGraph
from gpt.memory.mem_gpt import init_slow_params, mem_gpt_backward, mem_gpt_forward
from gpt.memory.surgery import load_base_checkpoint
from gpt.optim.adamw import AdamW
from gpt.tokenizer.bpe import BPETokenizer
from gpt.train import clip_grads_, lr_schedule
from gpt.viz.logger import RunLogger
from gpt.viz.memory_controls import quick_controls


class MaskedLoader:
    """Yields (x, y, context_ids) where context_ids is (B, K) node ids that
    each row of x should attend to via cross-attention."""

    def __init__(self, jsonl_train: Path, jsonl_val: Path, graph: KnowledgeGraph,
                 ctx: int, batch_size: int, k_context: int, seed: int = 0,
                 permute_facts: bool = False):
        self.ctx = ctx
        self.batch_size = batch_size
        self.k_context = k_context
        self.graph = graph
        self.rng = np.random.default_rng(seed)
        self.permute_facts = permute_facts
        self.train = self._load(jsonl_train)
        self.val = self._load(jsonl_val)
        assert len(self.train) > 0, f"no train dialogues in {jsonl_train}"
        assert len(self.val) > 0, f"no val dialogues in {jsonl_val}"
        stats_train = self._resolvable_stats(self.train)
        stats_val = self._resolvable_stats(self.val)
        print(f"[loader] train {len(self.train)} dialogues, "
              f"{stats_train[1] / stats_train[0] * 100:.1f}% have >=1 resolvable fact")
        print(f"[loader] val   {len(self.val)} dialogues, "
              f"{stats_val[1] / stats_val[0] * 100:.1f}% have >=1 resolvable fact")

    def _load(self, path: Path) -> list[dict]:
        out = []
        with path.open() as f:
            for line in f:
                rec = json.loads(line)
                if len(rec["input_ids"]) >= self.ctx + 1:
                    out.append(rec)
        return out

    def _resolvable_stats(self, records):
        n = len(records)
        ok = 0
        for r in records:
            if any(self.graph.id_of(f) is not None for f in r["persona_facts"]):
                ok += 1
        return n, ok

    def _pack_context_ids(self, facts: list[str]) -> list[int]:
        """Return K node ids. Skip unresolvable facts; if <K resolved, repeat
        the last one. If none resolved, return -1 sentinel (caller uses zeros)."""
        if self.permute_facts and len(facts) > 1:
            idx = list(range(len(facts)))
            self.rng.shuffle(idx)
            facts = [facts[i] for i in idx]
        resolved = []
        for f in facts:
            nid = self.graph.id_of(f)
            if nid is not None and nid not in resolved:
                resolved.append(nid)
            if len(resolved) >= self.k_context:
                break
        if not resolved:
            return [-1] * self.k_context
        while len(resolved) < self.k_context:
            resolved.append(resolved[-1])
        return resolved

    def get_batch(self, split: str):
        data = self.train if split == "train" else self.val
        idxs = self.rng.integers(0, len(data), size=self.batch_size)
        x = np.zeros((self.batch_size, self.ctx), dtype=np.int64)
        y = np.zeros((self.batch_size, self.ctx), dtype=np.int64)
        ctx_ids = np.zeros((self.batch_size, self.k_context), dtype=np.int64)
        for b, idx in enumerate(idxs):
            rec = data[int(idx)]
            tok = rec["input_ids"]
            # random start within the dialogue if it's longer than ctx+1
            max_start = len(tok) - self.ctx - 1
            start = int(self.rng.integers(0, max_start + 1)) if max_start > 0 else 0
            x[b] = tok[start : start + self.ctx]
            y[b] = tok[start + 1 : start + 1 + self.ctx]
            ctx_ids[b] = self._pack_context_ids(rec["persona_facts"])
        return x, y, ctx_ids


def build_context(graph: KnowledgeGraph, ctx_ids: np.ndarray) -> np.ndarray:
    """(B, K) node ids -> (B, K, D) embeddings. -1 sentinel -> zero row."""
    B, K = ctx_ids.shape
    out = np.zeros((B, K, graph.d_model), dtype=np.float32)
    for b in range(B):
        for k in range(K):
            nid = int(ctx_ids[b, k])
            if nid >= 0:
                out[b, k] = graph.E[nid]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", required=True)
    ap.add_argument("--tokenizer-dir", default="data/personachat_bpe")
    ap.add_argument("--data-dir", default="data/personachat_masked")
    ap.add_argument("--persona-corpus", default="data/personachat.txt")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=64)
    ap.add_argument("--k-context", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ewc-lambda", type=float, default=0.0,
                    help="EWC anchoring; disabled by default (base retrains freely)")
    ap.add_argument("--fisher-batches", type=int, default=0)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--eval-interval", type=int, default=200)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--checkpoint-interval", type=int, default=500)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--drop-p", type=float, default=0.0,
                    help="dropout on attention + residuals (training only)")
    ap.add_argument("--permute-facts", action="store_true",
                    help="shuffle persona facts order each batch (data aug)")
    ap.add_argument("--adapter-mult", type=int, default=1,
                    help="width multiplier for the slow-pathway cross-attention. "
                    "Larger = more adapter capacity. inner_dim = adapter_mult * d_model.")
    ap.add_argument("--freeze-base", action="store_true",
                    help="DIAGNOSTIC: freeze everything except the slow-pathway adapter. "
                    "no_ctx val then equals the base model's val loss exactly, so any gap "
                    "between mem and no_ctx is unambiguously the adapter's contribution.")
    ap.add_argument("--no-eval-controls", action="store_true",
                    help="skip the shuffled/zero-context controls at eval time "
                    "(they cost two extra forward passes per eval batch)")
    ap.add_argument("--max-nodes", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    run_dir = Path(args.run_dir or f"runs/masked-{time.strftime('%Y%m%d-%H%M%S')}")
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(run_dir)

    tokenizer = BPETokenizer.load(args.tokenizer_dir)
    base_params, cfg = load_base_checkpoint(args.base_ckpt, tokenizer)
    cfg.batch_size = args.batch_size
    # NOTE: don't override cfg.ctx — it must match the pretrained wpe shape.
    # The `args.ctx` controls how many tokens per sample we sample; the model
    # itself supports any T <= cfg.ctx.
    train_ctx = args.ctx
    assert train_ctx <= cfg.ctx, f"train ctx {train_ctx} exceeds model ctx {cfg.ctx}"
    cfg.lr = args.lr
    cfg.max_steps = args.max_steps
    cfg.warmup_steps = args.warmup_steps
    cfg.eval_interval = args.eval_interval
    cfg.eval_batches = args.eval_batches
    cfg.checkpoint_interval = args.checkpoint_interval
    cfg.grad_clip = args.grad_clip
    cfg.seed = args.seed
    cfg.drop_p = args.drop_p
    print(f"config: {cfg}")
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    graph = build_from_personachat(args.persona_corpus, tokenizer,
                                    wte=base_params["wte"], max_nodes=args.max_nodes)
    print(f"graph: {graph.n_nodes:,} nodes, {int(graph.adj.sum() // 2):,} edges")
    graph.save(run_dir / "graph_init")

    slow = init_slow_params(cfg, seed=args.seed, inner_mult=args.adapter_mult)
    print(f"adapter inner_dim = {args.adapter_mult * cfg.d_model} (mult={args.adapter_mult})")
    params = dict(base_params); params.update(slow)
    print(f"n_params (mem model): {sum(v.size for v in params.values()):,}")

    loader = MaskedLoader(Path(args.data_dir) / "train.jsonl",
                          Path(args.data_dir) / "val.jsonl",
                          graph, ctx=train_ctx, batch_size=cfg.batch_size,
                          k_context=args.k_context, seed=cfg.seed,
                          permute_facts=args.permute_facts)

    if args.ewc_lambda > 0 and args.fisher_batches > 0:
        print(f"computing empirical Fisher ({args.fisher_batches} batches) ...")
        def _base_batch(split):
            x, y, _ = loader.get_batch(split)
            return x, y
        F = compute_fisher(base_params, cfg, _base_batch,
                            n_batches=args.fisher_batches, verbose=False)
    else:
        F = None

    # If freezing base, build the optimizer only over slow-pathway params.
    if args.freeze_base:
        trainable = {k: v for k, v in params.items()
                     if (".cross." in k) or (".ln_slow." in k)}
        print(f"freezing base weights; training {len(trainable)} adapter params "
              f"({sum(v.size for v in trainable.values()):,} values)")
        optimizer = AdamW(trainable, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2),
                          eps=cfg.eps, weight_decay=cfg.weight_decay)
    else:
        trainable = params
        optimizer = AdamW(params, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2),
                          eps=cfg.eps, weight_decay=cfg.weight_decay)

    drop_rng = np.random.default_rng(cfg.seed + 1)
    t_last = time.time()
    for step in range(cfg.max_steps + 1):
        x, y, ctx_ids = loader.get_batch("train")
        context = build_context(graph, ctx_ids)
        _, lm_loss, cache = mem_gpt_forward(x, params, cfg,
                                             graph_context=context, targets=y,
                                             drop_p=cfg.drop_p, rng=drop_rng)
        grads, _ = mem_gpt_backward(cache, params, cfg)

        if F is not None:
            ewc_val, ewc_g = ewc_penalty(params, base_params, F, args.ewc_lambda)
            merge_grads_(grads, ewc_g)
        else:
            ewc_val = 0.0

        if args.freeze_base:
            # restrict grads to the trainable subset so the optimizer only touches those
            grads = {k: grads[k] for k in trainable}
        grad_norm = clip_grads_(grads, cfg.grad_clip)
        lr = lr_schedule(step, cfg.warmup_steps, cfg.max_steps, cfg.lr)
        optimizer.step(trainable if args.freeze_base else params, grads, lr=lr)

        if step % 10 == 0:
            now = time.time()
            dt = (now - t_last) / max(1, min(10, step + 1))
            t_last = now
            print(f"step {step:5d} | LM {lm_loss:.4f} | EWC {ewc_val:.4f} | "
                  f"grad {grad_norm:.3f} | lr {lr:.2e} | ms/step {1000*dt:.0f}")
            logger.log(step=step, train_loss=float(lm_loss), val_loss="",
                       grad_norm=float(grad_norm), lr=float(lr))

        if step > 0 and step % cfg.eval_interval == 0:
            # Two-fold eval: WITH persona context (the "does memory help" number)
            #                and WITHOUT context (the "did the model regress on base LM" number)
            # Controls (unless --no-eval-controls): the same batches with another
            # dialogue's facts (shuffled) and with K zero vectors. A lift that
            # survives shuffling is content-free, not memory use.
            vs_mem, vs_none, vs_shuf, vs_zero = [], [], [], []
            for _ in range(cfg.eval_batches):
                xv, yv, ci = loader.get_batch("val")
                if args.no_eval_controls:
                    cv = build_context(graph, ci)
                    empty = np.zeros((cv.shape[0], 0, cv.shape[2]), dtype=cv.dtype)
                    _, m, _ = mem_gpt_forward(xv, params, cfg, graph_context=cv, targets=yv)
                    _, n, _ = mem_gpt_forward(xv, params, cfg, graph_context=empty, targets=yv)
                    vs_mem.append(float(m)); vs_none.append(float(n))
                else:
                    qc = quick_controls(params, cfg, graph, xv, yv, ci)
                    vs_mem.append(qc["true"]); vs_none.append(qc["empty"])
                    vs_shuf.append(qc["shuffled"]); vs_zero.append(qc["zeros"])
            vm, vn = sum(vs_mem)/len(vs_mem), sum(vs_none)/len(vs_none)
            print(f"          val_loss  mem={vm:.4f}  no-ctx={vn:.4f}  lift={vn-vm:+.4f}")
            logger.log(step=step, train_loss="", val_loss=vm, grad_norm="", lr="")
            # Also drop the no-context number into a second CSV column so we can plot both.
            with (run_dir / "val_split.csv").open("a") as f:
                f.write(f"{step},{vm:.6f},{vn:.6f}\n")
            if vs_shuf:
                vsh, vz = sum(vs_shuf)/len(vs_shuf), sum(vs_zero)/len(vs_zero)
                print(f"          controls  shuffled={vsh:.4f}  zeros={vz:.4f}  "
                      f"content-specific lift={vsh-vm:+.4f}  content-free lift={vn-vz:+.4f}")
                ctrl_path = run_dir / "val_controls.csv"
                new_file = not ctrl_path.exists()
                with ctrl_path.open("a") as f:
                    if new_file:
                        f.write("step,true,shuffled,zeros,empty\n")
                    f.write(f"{step},{vm:.6f},{vsh:.6f},{vz:.6f},{vn:.6f}\n")

        if step > 0 and step % cfg.checkpoint_interval == 0:
            ckpt = run_dir / f"ckpt_{step:06d}.npz"
            np.savez(ckpt, **params)
            graph.save(run_dir / f"graph_{step:06d}")
            print(f"  saved {ckpt}")

    logger.close()
    print("done.")


if __name__ == "__main__":
    main()
