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
