"""Autoregressive sampling from a GPT."""
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from gpt.config import GPTConfig
from gpt.nn.gpt import gpt_forward
from gpt.nn.ops import softmax


def generate(params, config: GPTConfig, prompt_ids: list[int], n_new: int,
             temperature: float = 1.0, top_k: int | None = 40,
             rng: np.random.Generator | None = None) -> list[int]:
    if rng is None:
        rng = np.random.default_rng()
    ids = list(prompt_ids) if prompt_ids else [0]
    for _ in range(n_new):
        ctx_ids = ids[-config.ctx:]
        x = np.asarray(ctx_ids, dtype=np.int64)[None]
        logits, _, _ = gpt_forward(x, params, config)
        # logits: (1, T, V) — take last position
        logit = logits[0, -1] / max(temperature, 1e-8)
        if top_k is not None and top_k < logit.shape[0]:
            kth = np.partition(logit, -top_k)[-top_k]
            logit = np.where(logit < kth, -np.inf, logit)
        probs = softmax(logit)
        next_id = int(rng.choice(len(probs), p=probs))
        ids.append(next_id)
    return ids


def _main():
    import argparse
    import json
    from gpt.tokenizer.bpe import BPETokenizer

    ap = argparse.ArgumentParser(description="Generate text from a trained GPT checkpoint.")
    ap.add_argument("checkpoint", help="path to .npz checkpoint")
    ap.add_argument("--prompt", default="\n", help="text prompt to condition on")
    ap.add_argument("--tokens", type=int, default=300, help="number of new tokens to generate")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--tokenizer", default="data/bpe", help="dir containing vocab.json + merges.txt")
    ap.add_argument("--config", default=None, help="config.json (defaults to <ckpt-dir>/config.json)")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    ckpt = Path(args.checkpoint)
    cfg_path = Path(args.config) if args.config else ckpt.parent / "config.json"
    cfg = GPTConfig(**json.loads(cfg_path.read_text())) if cfg_path.exists() else GPTConfig()

    params = {k: v for k, v in np.load(ckpt).items()}
    tok = BPETokenizer.load(args.tokenizer)
    if tok.vocab_size != cfg.vocab_size:
        cfg.vocab_size = tok.vocab_size

    rng = np.random.default_rng(args.seed) if args.seed is not None else np.random.default_rng()
    prompt_ids = tok.encode(args.prompt) if args.prompt else [0]
    out_ids = generate(params, cfg, prompt_ids, args.tokens,
                       temperature=args.temperature, top_k=args.top_k, rng=rng)
    print(tok.decode(out_ids))


if __name__ == "__main__":
    _main()
