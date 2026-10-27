"""Training loop.

Usage:
  python -m gpt.train                       # train with defaults
  python -m gpt.train --overfit             # single-batch overfit sanity check
"""
import argparse
import math
import sys
import time
from pathlib import Path

# Allow `python gpt/train.py` in addition to `python -m gpt.train`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from gpt.config import GPTConfig
from gpt.data.download import ensure_tiny_shakespeare
from gpt.data.loader import BatchLoader, prepare
from gpt.nn.gpt import gpt_backward, gpt_forward
from gpt.nn.init import count_params, init_params
from gpt.optim.adamw import AdamW
from gpt.sample import generate
from gpt.tokenizer.bpe import BPETokenizer
from gpt.tokenizer.bpe import train as train_bpe
from gpt.viz.logger import RunLogger


def lr_schedule(step, warmup, max_steps, lr_max):
    if step < warmup:
        return lr_max * step / max(1, warmup)
    # cosine decay to 10% of lr_max
    progress = (step - warmup) / max(1, max_steps - warmup)
    progress = min(1.0, progress)
    return lr_max * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def global_grad_norm(grads):
    total = 0.0
    for g in grads.values():
        total += float((g * g).sum())
    return math.sqrt(total)


def clip_grads_(grads, max_norm: float):
    n = global_grad_norm(grads)
    if n > max_norm and n > 0:
        scale = max_norm / n
        for g in grads.values():
            g *= scale
    return n


def ensure_tokenizer_and_data(corpus_path: Path, out_stem: Path, vocab_size: int,
                              tokenizer_dir: Path | None = None) -> BPETokenizer:
    tok_dir = tokenizer_dir if tokenizer_dir is not None else out_stem.parent / "bpe"
    if (tok_dir / "vocab.json").exists() and (tok_dir / "merges.txt").exists():
        tok = BPETokenizer.load(tok_dir)
    else:
        print(f"training BPE (vocab_size={vocab_size}) ...")
        text = corpus_path.read_text(encoding="utf-8")
        vocab, merges = train_bpe(text, vocab_size)
        tok = BPETokenizer(vocab, merges)
        tok.save(tok_dir)
        print(f"BPE saved -> {tok_dir}")

    train_path = out_stem.with_suffix(".train.npy")
    val_path = out_stem.with_suffix(".val.npy")
    if not (train_path.exists() and val_path.exists()):
        prepare(corpus_path, tok, out_stem)
    return tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/tiny_shakespeare.txt")
    ap.add_argument("--data-stem", default="data/shakespeare")
    ap.add_argument("--tokenizer-dir", default=None,
                    help="use an existing tokenizer directory (skip BPE training)")
    ap.add_argument("--sample-prompt", default="\n",
                    help="prompt for periodic samples during training")
    ap.add_argument("--run-dir", default=None, help="defaults to runs/<timestamp>")
    ap.add_argument("--vocab-size", type=int, default=1024)
    ap.add_argument("--overfit", action="store_true", help="overfit a single batch (sanity)")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--ctx", type=int, default=None)
    ap.add_argument("--n-layer", type=int, default=None)
    ap.add_argument("--n-head", type=int, default=None)
    ap.add_argument("--d-model", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--drop-p", type=float, default=None,
                    help="dropout probability on attention + residuals during training")
    args = ap.parse_args()

    corpus = Path(args.corpus)
    if not corpus.exists() and corpus.name == "tiny_shakespeare.txt":
        ensure_tiny_shakespeare(corpus)

    tokenizer_dir = Path(args.tokenizer_dir) if args.tokenizer_dir else None
    tok = ensure_tokenizer_and_data(corpus, Path(args.data_stem), args.vocab_size,
                                     tokenizer_dir=tokenizer_dir)

    cfg = GPTConfig(vocab_size=tok.vocab_size)
    if args.max_steps is not None: cfg.max_steps = args.max_steps
    if args.batch_size is not None: cfg.batch_size = args.batch_size
    if args.ctx is not None: cfg.ctx = args.ctx
    if args.n_layer is not None: cfg.n_layer = args.n_layer
    if args.n_head is not None: cfg.n_head = args.n_head
    if args.d_model is not None: cfg.d_model = args.d_model
    if args.lr is not None: cfg.lr = args.lr
    if args.drop_p is not None: cfg.drop_p = args.drop_p

    run_dir = Path(args.run_dir or f"runs/{time.strftime('%Y%m%d-%H%M%S')}")
    logger = RunLogger(run_dir)
    print(f"run dir: {run_dir}")
    print(f"config: {cfg}")

    import json
    from dataclasses import asdict
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    params = init_params(cfg)
    print(f"n_params: {count_params(params):,}")
    optimizer = AdamW(params, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2),
                      eps=cfg.eps, weight_decay=cfg.weight_decay)

    loader = BatchLoader(args.data_stem, ctx=cfg.ctx, batch_size=cfg.batch_size, seed=cfg.seed)
    drop_rng = np.random.default_rng(cfg.seed + 1)  # dedicated rng for dropout masks

    # optional: overfit a single fixed batch to sanity-check backprop
    fixed_batch = loader.get_batch("train") if args.overfit else None

    t_last = time.time()
    for step in range(cfg.max_steps + 1):
        x, y = fixed_batch if fixed_batch is not None else loader.get_batch("train")

        _, loss, cache = gpt_forward(x, params, cfg, targets=y,
                                      drop_p=cfg.drop_p, rng=drop_rng)
        grads = gpt_backward(cache, params, cfg)
        grad_norm = clip_grads_(grads, cfg.grad_clip)

        lr = lr_schedule(step, cfg.warmup_steps, cfg.max_steps, cfg.lr)
        optimizer.step(params, grads, lr=lr)

        if step % 10 == 0:
            now = time.time()
            dt = (now - t_last) / max(1, min(10, step + 1))
            t_last = now
            print(f"step {step:6d} | loss {loss:.4f} | grad_norm {grad_norm:.3f} | "
                  f"lr {lr:.2e} | ms/step {1000*dt:.0f}")
            logger.log(step=step, train_loss=float(loss), val_loss="",
                       grad_norm=float(grad_norm), lr=float(lr))

        if not args.overfit and step > 0 and step % cfg.eval_interval == 0:
            val_losses = []
            for _ in range(cfg.eval_batches):
                xv, yv = loader.get_batch("val")
                _, vloss, _ = gpt_forward(xv, params, cfg, targets=yv)
                val_losses.append(float(vloss))
            vl = sum(val_losses) / len(val_losses)
            print(f"          val_loss {vl:.4f}")
            logger.log(step=step, train_loss="", val_loss=vl, grad_norm="", lr="")

        if not args.overfit and step > 0 and step % cfg.sample_interval == 0:
            prompt = args.sample_prompt
            ids = generate(params, cfg, tok.encode(prompt), n_new=cfg.sample_tokens,
                           temperature=1.0, top_k=40)
            text = tok.decode(ids)
            logger.log_sample(step, text)
            print(f"  sample @ step {step}:\n{text[:200]}...\n")

        if step > 0 and step % cfg.checkpoint_interval == 0:
            ckpt = run_dir / f"ckpt_{step:06d}.npz"
            np.savez(ckpt, **params)
            print(f"  saved {ckpt}")

    logger.close()
    print("done.")


if __name__ == "__main__":
    main()
