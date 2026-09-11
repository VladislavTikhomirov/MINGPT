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
