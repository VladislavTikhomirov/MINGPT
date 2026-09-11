import numpy as np

from gpt.config import GPTConfig


def init_params(config: GPTConfig, seed: int | None = None) -> dict:
    """Return a flat dict of parameter arrays following GPT-2 init conventions."""
    rng = np.random.default_rng(config.seed if seed is None else seed)
    d = config.d_model
    V = config.vocab_size
    N = config.n_layer
    resid_std = 0.02 / np.sqrt(2 * N)

    def normal(shape, std=0.02):
        return rng.normal(0.0, std, size=shape).astype(np.float32)

    def zeros(shape):
        return np.zeros(shape, dtype=np.float32)

    def ones(shape):
        return np.ones(shape, dtype=np.float32)

    p: dict[str, np.ndarray] = {}
    p["wte"] = normal((V, d))
    p["wpe"] = normal((config.ctx, d))

    for i in range(N):
        prefix = f"blocks.{i}."
        p[prefix + "ln1.gamma"] = ones((d,))
        p[prefix + "ln1.beta"] = zeros((d,))
        p[prefix + "attn.qkv.W"] = normal((d, 3 * d))
        p[prefix + "attn.qkv.b"] = zeros((3 * d,))
        p[prefix + "attn.proj.W"] = normal((d, d), std=resid_std)
        p[prefix + "attn.proj.b"] = zeros((d,))
        p[prefix + "ln2.gamma"] = ones((d,))
        p[prefix + "ln2.beta"] = zeros((d,))
        p[prefix + "ffn.fc.W"] = normal((d, 4 * d))
        p[prefix + "ffn.fc.b"] = zeros((4 * d,))
        p[prefix + "ffn.proj.W"] = normal((4 * d, d), std=resid_std)
        p[prefix + "ffn.proj.b"] = zeros((d,))

    p["ln_f.gamma"] = ones((d,))
    p["ln_f.beta"] = zeros((d,))
    p["head.W"] = normal((d, V))
    p["head.b"] = zeros((V,))
    return p


def zero_grads(params: dict) -> dict:
    return {k: np.zeros_like(v) for k, v in params.items()}


def count_params(params: dict) -> int:
    return sum(v.size for v in params.values())
