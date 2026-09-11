import numpy as np


def _should_decay(name: str) -> bool:
    """AdamW weight decay applies to 2D+ weight matrices only (not biases,
    LayerNorm scales/shifts, or embeddings — the GPT-2 convention)."""
    if name.endswith(".b") or name.endswith(".beta") or name.endswith(".gamma"):
        return False
    if name in ("wte", "wpe"):
        return False
    return True


class AdamW:
    def __init__(self, params, lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1):
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.decay_mask = {k: _should_decay(k) for k in params}

    def step(self, params, grads, lr=None):
        self.t += 1
        lr = self.lr if lr is None else lr
        b1, b2, eps, wd = self.b1, self.b2, self.eps, self.wd
        bc1 = 1.0 - b1**self.t
        bc2 = 1.0 - b2**self.t
        for k, p in params.items():
            g = grads[k]
            m = self.m[k]
            v = self.v[k]
            m[...] = b1 * m + (1 - b1) * g
            v[...] = b2 * v + (1 - b2) * (g * g)
            m_hat = m / bc1
            v_hat = v / bc2
            update = m_hat / (np.sqrt(v_hat) + eps)
            if self.decay_mask[k] and wd > 0:
                update = update + wd * p
            p -= lr * update
