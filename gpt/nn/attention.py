import numpy as np

from gpt.nn.linear import linear_forward, linear_backward
from gpt.nn.ops import softmax, dropout_forward, dropout_backward


def _causal_mask(T):
    m = np.triu(np.ones((T, T), dtype=bool), k=1)
    return m


def mha_forward(x, W_qkv, b_qkv, W_o, b_o, n_head, drop_p=0.0, rng=None):
    """x: (B, T, D). Returns out (B, T, D), cache.

    If rng is provided and drop_p > 0, applies dropout to the attention
    weights (softmax output) before multiplying with V — standard GPT-2 recipe.
    """
    B, T, D = x.shape
    head_dim = D // n_head
    scale = 1.0 / np.sqrt(head_dim)

    qkv, cache_qkv = linear_forward(x, W_qkv, b_qkv)  # (B, T, 3D)
    q, k, v = np.split(qkv, 3, axis=-1)  # each (B, T, D)

    def split_heads(t):
        return t.reshape(B, T, n_head, head_dim).transpose(0, 2, 1, 3)

    q = split_heads(q)  # (B, H, T, hd)
    k = split_heads(k)
    v = split_heads(v)

    scores = q @ k.transpose(0, 1, 3, 2) * scale  # (B, H, T, T)
    mask = _causal_mask(T)
    scores = np.where(mask, -np.inf, scores)
    raw_attn = softmax(scores, axis=-1)  # (B, H, T, T)
    attn, drop_mask = dropout_forward(raw_attn, drop_p, rng)

    ctx = attn @ v  # (B, H, T, hd)
    ctx_merged = ctx.transpose(0, 2, 1, 3).reshape(B, T, D)
    out, cache_out = linear_forward(ctx_merged, W_o, b_o)

    cache = (cache_qkv, q, k, v, raw_attn, drop_mask, ctx_merged, cache_out,
             n_head, scale, B, T, D, head_dim)
    return out, cache


def mha_backward(dout, cache):
    (cache_qkv, q, k, v, raw_attn, drop_mask, ctx_merged, cache_out,
     n_head, scale, B, T, D, head_dim) = cache

    # output projection
    dctx_merged, dW_o, db_o = linear_backward(dout, cache_out)

    # split into heads
    dctx = dctx_merged.reshape(B, T, n_head, head_dim).transpose(0, 2, 1, 3)  # (B, H, T, hd)

    # Recompute the post-dropout attention used in forward.
    attn = raw_attn * drop_mask if drop_mask is not None else raw_attn

    # ctx = attn @ v  (where attn is the dropped version)
    dattn = dctx @ v.transpose(0, 1, 3, 2)  # (B, H, T, T) — gradient wrt post-dropout attn
    dv = attn.transpose(0, 1, 3, 2) @ dctx  # (B, H, T, hd)

    # Dropout backward: route through the mask back to raw softmax output
    d_raw_attn = dropout_backward(dattn, drop_mask)

    # softmax backward:  dscores = attn * (d_raw_attn - sum(d_raw_attn*raw_attn, axis=-1, keepdims))
    ds = (d_raw_attn - (d_raw_attn * raw_attn).sum(axis=-1, keepdims=True)) * raw_attn

    # scores = q @ k^T * scale
    ds = ds * scale
    dq = ds @ k  # (B, H, T, hd)
    dk = ds.transpose(0, 1, 3, 2) @ q  # (B, H, T, hd)

    # merge heads back
    def merge(t):
        return t.transpose(0, 2, 1, 3).reshape(B, T, D)

    dq_m = merge(dq)
    dk_m = merge(dk)
    dv_m = merge(dv)

    dqkv = np.concatenate([dq_m, dk_m, dv_m], axis=-1)  # (B, T, 3D)

    dx, dW_qkv, db_qkv = linear_backward(dqkv, cache_qkv)

    return dx, dW_qkv, db_qkv, dW_o, db_o
