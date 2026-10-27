"""Load a pretrained GPT checkpoint and continue training on different data.

Shared training loop with gpt.train, but:
  - starts from an existing .npz instead of random init
  - uses a lower default LR (1e-4 vs 3e-4)
  - re-uses the pretrained config (same n_layer / n_head / d_model / ctx / vocab)

Typical use: pretrain on TinyStories, then fine-tune on PersonaChat.

Usage:
  python -m gpt.finetune \\
    --pretrain-ckpt runs/pretrain-tinystories/ckpt_best.npz \\
    --tokenizer-dir data/personachat_bpe \\
    --data-stem data/personachat \\
    --run-dir runs/finetune-personachat
"""
import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from gpt.config import GPTConfig
from gpt.data.loader import BatchLoader
from gpt.nn.gpt import gpt_backward, gpt_forward
from gpt.nn.init import count_params
from gpt.optim.adamw import AdamW
from gpt.sample import generate
from gpt.tokenizer.bpe import BPETokenizer
from gpt.train import clip_grads_, lr_schedule
from gpt.viz.logger import RunLogger


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrain-ckpt", required=True,
                    help=".npz checkpoint from a prior run (pretrain or earlier finetune)")
    ap.add_argument("--pretrain-config", default=None,
                    help="defaults to <pretrain-ckpt>/../config.json")
    ap.add_argument("--tokenizer-dir", required=True)
    ap.add_argument("--data-stem", required=True,
                    help="stem for {.train,.val}.npy")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=None,
                    help="if set, override — else inherit from pretrain config")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--drop-p", type=float, default=0.1)
    ap.add_argument("--eval-interval", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--sample-interval", type=int, default=1000)
    ap.add_argument("--sample-tokens", type=int, default=200)
    ap.add_argument("--sample-prompt", default="\n")
    ap.add_argument("--checkpoint-interval", type=int, default=1000)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    # Load pretrain config and params
    ckpt = Path(args.pretrain_ckpt)
    cfg_path = Path(args.pretrain_config or ckpt.parent / "config.json")
    assert cfg_path.exists(), f"missing pretrain config.json at {cfg_path}"
    cfg = GPTConfig(**json.loads(cfg_path.read_text()))

    # Override runtime hyperparams
    cfg.batch_size = args.batch_size
    cfg.lr = args.lr
    cfg.max_steps = args.max_steps
    cfg.warmup_steps = args.warmup_steps
    cfg.drop_p = args.drop_p
    cfg.eval_interval = args.eval_interval
    cfg.eval_batches = args.eval_batches
    cfg.sample_interval = args.sample_interval
    cfg.sample_tokens = args.sample_tokens
    cfg.checkpoint_interval = args.checkpoint_interval
    cfg.grad_clip = args.grad_clip
    cfg.seed = args.seed
    if args.ctx is not None:
        cfg.ctx = args.ctx

    run_dir = Path(args.run_dir or f"runs/finetune-{time.strftime('%Y%m%d-%H%M%S')}")
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(run_dir)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    print(f"run dir: {run_dir}")
    print(f"config: {cfg}")

    # Load pretrained params
    params = {k: v.copy() for k, v in np.load(ckpt).items()}
    tokenizer = BPETokenizer.load(args.tokenizer_dir)
    assert tokenizer.vocab_size == cfg.vocab_size, (
        f"tokenizer vocab {tokenizer.vocab_size} != pretrain cfg vocab {cfg.vocab_size}. "
        "Fine-tuning requires the same tokenizer the pretrain used."
    )
    print(f"loaded pretrained ckpt: {count_params(params):,} params")

    optimizer = AdamW(params, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2),
                      eps=cfg.eps, weight_decay=cfg.weight_decay)
    loader = BatchLoader(args.data_stem, ctx=cfg.ctx,
                         batch_size=cfg.batch_size, seed=cfg.seed)
    drop_rng = np.random.default_rng(cfg.seed + 1)

    t_last = time.time()
    for step in range(cfg.max_steps + 1):
        x, y = loader.get_batch("train")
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
            print(f"step {step:5d} | loss {loss:.4f} | grad {grad_norm:.3f} | "
                  f"lr {lr:.2e} | ms/step {1000*dt:.0f}")
            logger.log(step=step, train_loss=float(loss), val_loss="",
                       grad_norm=float(grad_norm), lr=float(lr))

        if step > 0 and step % cfg.eval_interval == 0:
            vs = []
            for _ in range(cfg.eval_batches):
                xv, yv = loader.get_batch("val")
                _, vloss, _ = gpt_forward(xv, params, cfg, targets=yv)  # eval: no dropout
                vs.append(float(vloss))
            vl = sum(vs) / len(vs)
            print(f"          val_loss {vl:.4f}")
            logger.log(step=step, train_loss="", val_loss=vl, grad_norm="", lr="")

        if step > 0 and step % cfg.sample_interval == 0:
            ids = generate(params, cfg, tokenizer.encode(args.sample_prompt),
                           n_new=cfg.sample_tokens, temperature=0.9, top_k=40)
            text = tokenizer.decode(ids)
            logger.log_sample(step, text)
            print(f"  sample @ step {step}:\n{text[:300]}\n")

        if step > 0 and step % cfg.checkpoint_interval == 0:
            np.savez(run_dir / f"ckpt_{step:06d}.npz", **params)

    logger.close()
    print("done.")


if __name__ == "__main__":
    main()
