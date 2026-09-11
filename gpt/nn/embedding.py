import numpy as np


def token_embed_forward(ids, Wte):
    """ids: (B, T) int, Wte: (V, D). Returns (B, T, D)."""
    return Wte[ids], ids


def token_embed_backward(dout, cache, V):
    ids = cache
    dWte = np.zeros((V, dout.shape[-1]), dtype=dout.dtype)
    np.add.at(dWte, ids, dout)
    return dWte


def pos_embed_forward(T, Wpe):
    """Returns Wpe[:T] with shape (T, D). Broadcasts against (B, T, D)."""
    return Wpe[:T], T


def pos_embed_backward(dout, cache, ctx):
    T = cache
    dWpe = np.zeros((ctx, dout.shape[-1]), dtype=dout.dtype)
    dWpe[:T] = dout.reshape(-1, T, dout.shape[-1]).sum(axis=0)
    return dWpe
