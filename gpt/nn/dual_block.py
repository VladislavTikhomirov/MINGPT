"""Dual-pathway transformer block: existing self-attention + a new cross-attention
sublayer over an external context. Pre-norm, three residual adds.

Layout:
    x1 = x + MHA_self(LN1(x))                    # existing self-attention (frozen path)
    x2 = x1 + CrossAttn(LN_slow(x1), context)    # NEW slow pathway (zero-init W_o)
    x3 = x2 + FFN(LN2(x2))                       # existing FFN (frozen path)

With W_o_slow zero-initialised, x2 == x1 at step 0 → the block is behaviourally
equivalent to the original `block_forward` on empty init.
"""
from gpt.nn.attention import mha_backward, mha_forward
from gpt.nn.cross_attention import cross_attn_backward, cross_attn_forward
from gpt.nn.ffn import ffn_backward, ffn_forward
from gpt.nn.layernorm import layernorm_backward, layernorm_forward


def dual_block_forward(x, p, prefix, n_head, graph_context):
    """Same signature as `block_forward` plus `graph_context: (B, K, D)` (K can be 0)."""
    # Self-attention (fast pathway)
    ln1_out, ln1_cache = layernorm_forward(x, p[prefix + "ln1.gamma"], p[prefix + "ln1.beta"])
    attn_out, attn_cache = mha_forward(
        ln1_out,
        p[prefix + "attn.qkv.W"], p[prefix + "attn.qkv.b"],
        p[prefix + "attn.proj.W"], p[prefix + "attn.proj.b"],
        n_head,
    )
    x1 = x + attn_out

    # Cross-attention (slow pathway)
    lns_out, lns_cache = layernorm_forward(x1, p[prefix + "ln_slow.gamma"], p[prefix + "ln_slow.beta"])
    cross_out, cross_cache = cross_attn_forward(
        lns_out, graph_context,
        p[prefix + "cross.q.W"], p[prefix + "cross.q.b"],
        p[prefix + "cross.kv.W"], p[prefix + "cross.kv.b"],
        p[prefix + "cross.o.W"], p[prefix + "cross.o.b"],
        n_head,
    )
    x2 = x1 + cross_out

    # FFN
    ln2_out, ln2_cache = layernorm_forward(x2, p[prefix + "ln2.gamma"], p[prefix + "ln2.beta"])
    ffn_out, ffn_cache = ffn_forward(
        ln2_out,
        p[prefix + "ffn.fc.W"], p[prefix + "ffn.fc.b"],
        p[prefix + "ffn.proj.W"], p[prefix + "ffn.proj.b"],
    )
    x3 = x2 + ffn_out

    cache = (ln1_cache, attn_cache, lns_cache, cross_cache, ln2_cache, ffn_cache)
    return x3, cache


def dual_block_backward(dout, cache, prefix, grads):
    """Accumulate block param grads into `grads` in place. Returns (dx, dcontext)."""
    (ln1_cache, attn_cache, lns_cache, cross_cache, ln2_cache, ffn_cache) = cache

    # x3 = x2 + ffn_out
    dx2 = dout.copy()
    dln2, dW_fc, db_fc, dW_proj_f, db_proj_f = ffn_backward(dout, ffn_cache)
    dx_ln2, dgamma2, dbeta2 = layernorm_backward(dln2, ln2_cache)
    dx2 += dx_ln2

    # x2 = x1 + cross_out
    dx1 = dx2.copy()
    (dlns, dctx, dW_qc, db_qc, dW_kvc, db_kvc, dW_oc, db_oc) = cross_attn_backward(dx2, cross_cache)
    dx_lns, dgamma_s, dbeta_s = layernorm_backward(dlns, lns_cache)
    dx1 += dx_lns

    # x1 = x + attn_out
    dx = dx1.copy()
    dln1, dW_qkv, db_qkv, dW_proj_a, db_proj_a = mha_backward(dx1, attn_cache)
    dx_ln1, dgamma1, dbeta1 = layernorm_backward(dln1, ln1_cache)
    dx += dx_ln1

    # Store grads
    grads[prefix + "ln1.gamma"] = dgamma1
    grads[prefix + "ln1.beta"] = dbeta1
    grads[prefix + "attn.qkv.W"] = dW_qkv
    grads[prefix + "attn.qkv.b"] = db_qkv
    grads[prefix + "attn.proj.W"] = dW_proj_a
    grads[prefix + "attn.proj.b"] = db_proj_a
    grads[prefix + "ln_slow.gamma"] = dgamma_s
    grads[prefix + "ln_slow.beta"] = dbeta_s
    grads[prefix + "cross.q.W"] = dW_qc
    grads[prefix + "cross.q.b"] = db_qc
    grads[prefix + "cross.kv.W"] = dW_kvc
    grads[prefix + "cross.kv.b"] = db_kvc
    grads[prefix + "cross.o.W"] = dW_oc
    grads[prefix + "cross.o.b"] = db_oc
    grads[prefix + "ln2.gamma"] = dgamma2
    grads[prefix + "ln2.beta"] = dbeta2
    grads[prefix + "ffn.fc.W"] = dW_fc
    grads[prefix + "ffn.fc.b"] = db_fc
    grads[prefix + "ffn.proj.W"] = dW_proj_f
    grads[prefix + "ffn.proj.b"] = db_proj_f

    return dx, dctx
