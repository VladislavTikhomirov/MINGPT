import numpy as np


def linear_forward(x, W, b):
    """x: (..., in), W: (in, out), b: (out,). Returns out (..., out), cache."""
    out = x @ W + b
    return out, (x, W)


def linear_backward(dout, cache):
    x, W = cache
    in_dim = W.shape[0]
    out_dim = W.shape[1]
    dx = dout @ W.T
    dW = x.reshape(-1, in_dim).T @ dout.reshape(-1, out_dim)
    db = dout.reshape(-1, out_dim).sum(axis=0)
    return dx, dW, db
