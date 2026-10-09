"""Multi-head cross-attention (Q from sequence x, K/V from external context).

Supports a wider inner dim than the model's d_model: Q projects (D -> D_inner),
KV projects (D -> 2*D_inner), O projects (D_inner -> D). When D_inner == D we're
in the original 'square' adapter mode. D_inner is inferred from W_q.shape[1].

No causal mask - the context (retrieved graph nodes) has no temporal order.
Handles the empty-context case by short-circuiting to zeros.
"""
import numpy as np

from gpt.nn.linear import linear_backward, linear_forward
from gpt.nn.ops import softmax


def cross_attn_forward(x, context, W_q, b_q, W_kv, b_kv, W_o, b_o, n_head):
    B, T, D = x.shape
    D_inner = W_q.shape[1]
    assert D_inner % n_head == 0, f"D_inner={D_inner} not divisible by n_head={n_head}"
    head_dim = D_inner // n_head
    scale = 1.0 / np.sqrt(head_dim)

    if context.ndim == 2:
        context = np.broadcast_to(context[None], (B, context.shape[0], context.shape[-1])).copy()
    _, K, _ = context.shape

    if K == 0:
        out = np.zeros_like(x)
        cache = ("empty", x.shape, W_q, b_q, W_kv, b_kv, W_o, b_o, n_head, context.shape)
        return out, cache

    q, cache_q = linear_forward(x, W_q, b_q)              # (B, T, D_inner)
    kv, cache_kv = linear_forward(context, W_kv, b_kv)    # (B, K, 2*D_inner)
    k, v = np.split(kv, 2, axis=-1)                       # each (B, K, D_inner)

    def split_heads(t, seq):
        return t.reshape(B, seq, n_head, head_dim).transpose(0, 2, 1, 3)

    q_h = split_heads(q, T)                               # (B, H, T, hd)
    k_h = split_heads(k, K)                               # (B, H, K, hd)
    v_h = split_heads(v, K)                               # (B, H, K, hd)

    scores = q_h @ k_h.transpose(0, 1, 3, 2) * scale      # (B, H, T, K)
    attn = softmax(scores, axis=-1)                       # (B, H, T, K)
    ctx = attn @ v_h                                      # (B, H, T, hd)
    ctx_merged = ctx.transpose(0, 2, 1, 3).reshape(B, T, D_inner)
    out, cache_o = linear_forward(ctx_merged, W_o, b_o)   # (B, T, D)

    cache = ("full", cache_q, cache_kv, q_h, k_h, v_h, attn, ctx_merged,
             cache_o, n_head, scale, B, T, D, K, head_dim, context, D_inner)
    return out, cache


def cross_attn_backward(dout, cache):
    tag = cache[0]
    if tag == "empty":
        _, x_shape, W_q, b_q, W_kv, b_kv, W_o, b_o, n_head, context_shape = cache
        dx = np.zeros(x_shape, dtype=dout.dtype)
        dctx = np.zeros(context_shape, dtype=dout.dtype)
        dW_q = np.zeros_like(W_q); db_q = np.zeros_like(b_q)
        dW_kv = np.zeros_like(W_kv); db_kv = np.zeros_like(b_kv)
        dW_o = np.zeros_like(W_o); db_o = np.zeros_like(b_o)
        return dx, dctx, dW_q, db_q, dW_kv, db_kv, dW_o, db_o

    (_, cache_q, cache_kv, q_h, k_h, v_h, attn, ctx_merged,
     cache_o, n_head, scale, B, T, D, K, head_dim, context, D_inner) = cache

    # Output projection: (B, T, D_inner) -> (B, T, D)
    dctx_merged, dW_o, db_o = linear_backward(dout, cache_o)

    # Split heads
    dctx = dctx_merged.reshape(B, T, n_head, head_dim).transpose(0, 2, 1, 3)  # (B, H, T, hd)

    # ctx = attn @ v
    dattn = dctx @ v_h.transpose(0, 1, 3, 2)             # (B, H, T, K)
    dv_h = attn.transpose(0, 1, 3, 2) @ dctx             # (B, H, K, hd)

    # softmax backward
    dscores = (dattn - (dattn * attn).sum(axis=-1, keepdims=True)) * attn
    dscores = dscores * scale                            # (B, H, T, K)

    # scores = q @ k^T
    dq_h = dscores @ k_h                                 # (B, H, T, hd)
    dk_h = dscores.transpose(0, 1, 3, 2) @ q_h           # (B, H, K, hd)

    def merge(t, seq):
        return t.transpose(0, 2, 1, 3).reshape(B, seq, D_inner)

    dq = merge(dq_h, T)                                  # (B, T, D_inner)
    dk = merge(dk_h, K)                                  # (B, K, D_inner)
    dv = merge(dv_h, K)                                  # (B, K, D_inner)

    # Concat K,V then linear backward
    dkv = np.concatenate([dk, dv], axis=-1)              # (B, K, 2*D_inner)
    dcontext, dW_kv, db_kv = linear_backward(dkv, cache_kv)
    dx, dW_q, db_q = linear_backward(dq, cache_q)

    return dx, dcontext, dW_q, db_q, dW_kv, db_kv, dW_o, db_o
