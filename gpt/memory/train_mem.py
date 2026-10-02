"""Training loop for the memory-augmented GPT.

Loads a base PersonaChat checkpoint, wraps it in the dual-pathway model,
computes empirical Fisher for EWC anchoring, and trains on the <MEM>-annotated
corpus. At each step we sample K random graph nodes to serve as context for
the whole batch — this teaches the cross-attention pathway to make use of
arbitrary retrieved context.

Usage:
  python -m gpt.memory.train_mem \\
    --base-ckpt runs/personachat-base/ckpt_002000.npz \\
    --data-stem data/personachat_mem \\
    --tokenizer-dir data/personachat_bpe \\
    --run-dir runs/personachat-mem

"""
import argparse
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import json

import numpy as np

from gpt.config import GPTConfig
from gpt.data.loader import BatchLoader
from gpt.memory.build_graph import build_from_personachat
from gpt.memory.ewc import compute_fisher, ewc_penalty, merge_grads_
from gpt.memory.mem_gpt import init_slow_params, mem_gpt_backward, mem_gpt_forward
from gpt.memory.surgery import load_base_checkpoint
from gpt.optim.adamw import AdamW
from gpt.tokenizer.bpe import BPETokenizer
from gpt.train import clip_grads_, global_grad_norm, lr_schedule
from gpt.viz.logger import RunLogger


def sample_batch_context(graph, K: int, B: int, rng: np.random.Generator):
    """Sample K distinct random nodes; broadcast over batch. Returns (B, K, D).
    If graph is empty or K=0 or graph has fewer than K nodes, returns a
    sensible fallback (all-zeros of shape (B, 0, D))."""
    n = graph.n_nodes
    d = graph.d_model
    if n == 0 or K == 0:
        return np.zeros((B, 0, d), dtype=np.float32)
    K_eff = min(K, n)
    idxs = rng.choice(n, size=K_eff, replace=False)
    ctx = graph.E[idxs][None].repeat(B, axis=0).astype(np.float32)
    return ctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", required=True,
                    help=".npz checkpoint from a PersonaChat base run")
    ap.add_argument("--tokenizer-dir", default="data/personachat_bpe")
    ap.add_argument("--data-stem", default="data/personachat_mem",
                    help="stem for {.train,.val}.npy of the ANNOTATED corpus")
    ap.add_argument("--persona-corpus", default="data/personachat.txt",
                    help="original personachat text used to bootstrap the graph")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--ewc-lambda", type=float, default=1e3)
    ap.add_argument("--fisher-batches", type=int, default=32)
    ap.add_argument("--k-context", type=int, default=8,
                    help="how many random graph nodes to attend to per batch")
    ap.add_argument("--no-context", action="store_true",
                    help="DIAGNOSTIC: force graph_context=None every step. Same code path, "
                    "same params, same loss, same batches — only the slow-pathway signal is "
                    "killed. Val curve should match the with-context run if that pathway is inert.")
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--eval-interval", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--checkpoint-interval", type=int, default=500)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--max-nodes", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    run_dir = Path(args.run_dir or f"runs/mem-{time.strftime('%Y%m%d-%H%M%S')}")
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(run_dir)

    tokenizer = BPETokenizer.load(args.tokenizer_dir)
    print(f"tokenizer vocab_size = {tokenizer.vocab_size}")

    base_params, cfg = load_base_checkpoint(args.base_ckpt, tokenizer)
    # override runtime hyperparams
    cfg.batch_size = args.batch_size
    cfg.ctx = args.ctx
    cfg.lr = args.lr
    cfg.max_steps = args.max_steps
    cfg.warmup_steps = args.warmup_steps
    cfg.eval_interval = args.eval_interval
    cfg.eval_batches = args.eval_batches
    cfg.checkpoint_interval = args.checkpoint_interval
    cfg.grad_clip = args.grad_clip
    cfg.seed = args.seed
    print(f"config: {cfg}")

    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    # === Build the offline graph from persona blocks ===
    print(f"building graph from {args.persona_corpus} ...")
    graph = build_from_personachat(args.persona_corpus, tokenizer,
                                    wte=base_params["wte"], max_nodes=args.max_nodes)
    print(f"graph: {graph.n_nodes:,} nodes, {int(graph.adj.sum() // 2):,} edges")
    graph.save(run_dir / "graph_init")

    # === Init slow-pathway params + merge ===
    slow = init_slow_params(cfg, seed=args.seed)
    params = dict(base_params)
    params.update(slow)
    n_params = sum(v.size for v in params.values())
    print(f"n_params (mem model): {n_params:,}")

    # === Data ===
    loader = BatchLoader(args.data_stem, ctx=cfg.ctx,
                         batch_size=cfg.batch_size, seed=cfg.seed)

    # === Compute Fisher for EWC on BASE params only ===
    if args.ewc_lambda > 0:
        print(f"computing empirical Fisher ({args.fisher_batches} batches) ...")
        t0 = time.time()
        F = compute_fisher(base_params, cfg, loader.get_batch,
                            n_batches=args.fisher_batches, verbose=True)
        print(f"fisher done in {time.time()-t0:.1f}s")
    else:
        F = None

    # === Optimizer ===
    optimizer = AdamW(params, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2),
                      eps=cfg.eps, weight_decay=cfg.weight_decay)

    rng = np.random.default_rng(args.seed)
    t_last = time.time()

    for step in range(cfg.max_steps + 1):
        x, y = loader.get_batch("train")
        if args.no_context:
            context = np.zeros((cfg.batch_size, 0, cfg.d_model), dtype=np.float32)
        else:
            context = sample_batch_context(graph, args.k_context, cfg.batch_size, rng)

        _, lm_loss, cache = mem_gpt_forward(x, params, cfg, graph_context=context, targets=y)
        grads, _ = mem_gpt_backward(cache, params, cfg)

        if F is not None:
            ewc_val, ewc_g = ewc_penalty(params, base_params, F, args.ewc_lambda)
            merge_grads_(grads, ewc_g)
            total_loss = lm_loss + ewc_val
        else:
            ewc_val = 0.0
            total_loss = lm_loss

        grad_norm = clip_grads_(grads, cfg.grad_clip)
        lr = lr_schedule(step, cfg.warmup_steps, cfg.max_steps, cfg.lr)
        optimizer.step(params, grads, lr=lr)

        if step % 10 == 0:
            now = time.time()
            dt = (now - t_last) / max(1, min(10, step + 1))
            t_last = now
            print(f"step {step:5d} | LM {lm_loss:.4f} | EWC {ewc_val:.4f} | "
                  f"grad {grad_norm:.3f} | lr {lr:.2e} | ms/step {1000*dt:.0f}")
            logger.log(step=step, train_loss=float(lm_loss), val_loss="",
                       grad_norm=float(grad_norm), lr=float(lr))

        if step > 0 and step % cfg.eval_interval == 0:
            vs = []
            for _ in range(cfg.eval_batches):
                xv, yv = loader.get_batch("val")
                if args.no_context:
                    cv = np.zeros((cfg.batch_size, 0, cfg.d_model), dtype=np.float32)
                else:
                    cv = sample_batch_context(graph, args.k_context, cfg.batch_size, rng)
                _, vloss, _ = mem_gpt_forward(xv, params, cfg, graph_context=cv, targets=yv)
                vs.append(float(vloss))
            vl = sum(vs) / len(vs)
            print(f"          val_loss {vl:.4f}")
            logger.log(step=step, train_loss="", val_loss=vl, grad_norm="", lr="")

        if step > 0 and step % cfg.checkpoint_interval == 0:
            ckpt = run_dir / f"ckpt_{step:06d}.npz"
            np.savez(ckpt, **params)
            graph.save(run_dir / f"graph_{step:06d}")
            print(f"  saved {ckpt}")

    logger.close()
    print("done.")


if __name__ == "__main__":
    main()
