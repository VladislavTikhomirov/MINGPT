import numpy as np

GELU_A = np.sqrt(2.0 / np.pi)
GELU_B = 0.044715


def softmax(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def log_softmax(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    shifted = x - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))


def gelu(x):
    u = GELU_A * (x + GELU_B * x**3)
    return 0.5 * x * (1.0 + np.tanh(u))


def gelu_backward(dout, x):
    u = GELU_A * (x + GELU_B * x**3)
    t = np.tanh(u)
    du_dx = GELU_A * (1.0 + 3.0 * GELU_B * x**2)
    dgelu_dx = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du_dx
    return dout * dgelu_dx


def cross_entropy(logits, targets):
    """logits: (N, V), targets: (N,) int. Returns scalar mean NLL."""
    N = logits.shape[0]
    lp = log_softmax(logits, axis=-1)
    return -lp[np.arange(N), targets].mean()


def cross_entropy_backward(logits, targets):
    """Returns dlogits with shape (N, V)."""
    N = logits.shape[0]
    p = softmax(logits, axis=-1)
    p[np.arange(N), targets] -= 1.0
    return p / N


def dropout_forward(x, p, rng):
    """Inverted dropout. If rng is None or p<=0, no-op (returns x, mask=None).
    Otherwise samples a boolean mask with keep-prob (1-p), scales survivors
    by 1/(1-p) so expected magnitude is unchanged, and returns the SCALED mask
    (same dtype as x) in the cache so backward just multiplies by it.
    """
    if rng is None or p <= 0.0:
        return x, None
    keep_prob = 1.0 - p
    # mask is 1/keep_prob where kept, 0 where dropped
    mask = (rng.random(x.shape) < keep_prob).astype(x.dtype) / keep_prob
    return x * mask, mask


def dropout_backward(dout, mask):
    if mask is None:
        return dout
    return dout * mask
