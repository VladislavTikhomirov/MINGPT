"""Elastic Weight Consolidation (empirical Fisher variant).

Two phases:

1. `compute_fisher(base_params, base_cfg, get_batch, n_batches)` — accumulates
   the *squared* per-parameter gradients across `n_batches` (real labels, not
   model samples — this is the "empirical Fisher"). Returns `F` shaped like
   `base_params`.

2. `ewc_penalty(params, base_params, F, lam)` — computes the scalar
   L = (lam/2) * Σ_k F[k] · (θ[k] − θ_0[k])²
   and returns both the value and a grads dict {name: lam * F[k] * (θ[k]-θ_0[k])}.
   The grads dict is *added into* the LM-loss grads before AdamW.step.
"""
import numpy as np

from gpt.config import GPTConfig
from gpt.nn.gpt import gpt_backward, gpt_forward


def compute_fisher(base_params, base_cfg: GPTConfig, get_batch,
                   n_batches: int = 32, verbose: bool = False) -> dict:
    """Empirical Fisher: average of gradient^2 over `n_batches` random batches."""
    F: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in base_params.items()}
    for i in range(n_batches):
        x, y = get_batch("train")
        _, loss, cache = gpt_forward(x, base_params, base_cfg, targets=y)
        grads = gpt_backward(cache, base_params, base_cfg)
        for k, g in grads.items():
            F[k] += g * g
        if verbose and (i + 1) % 8 == 0:
            print(f"  fisher batch {i+1}/{n_batches}  loss={loss:.4f}")
    for k in F:
        F[k] /= n_batches
    return F


def ewc_penalty(params, base_params, F, lam: float
                ) -> tuple[float, dict[str, np.ndarray]]:
    """Compute L = (lam/2) Σ F (θ - θ_0)² and its gradient."""
    total = 0.0
    grads: dict[str, np.ndarray] = {}
    for k, theta in params.items():
        if k not in F:
            continue  # not a base-model param (e.g. slow-pathway adapters)
        diff = theta - base_params[k]
        total += float((F[k] * diff * diff).sum())
        grads[k] = (lam * F[k] * diff).astype(theta.dtype)
    return 0.5 * lam * total, grads


def merge_grads_(lm_grads, ewc_grads):
    """Add ewc_grads into lm_grads in-place. Skips params without an EWC anchor."""
    for k, g in ewc_grads.items():
        if k in lm_grads:
            lm_grads[k] += g
