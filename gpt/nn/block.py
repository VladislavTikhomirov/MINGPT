from gpt.nn.attention import mha_forward, mha_backward
from gpt.nn.ffn import ffn_forward, ffn_backward
from gpt.nn.layernorm import layernorm_forward, layernorm_backward


def block_forward(x, p, prefix, n_head):
    """Pre-norm transformer block.
       p is the flat param dict; prefix is like 'blocks.0.'.
       Returns (out, cache).
    """
    ln1_out, ln1_cache = layernorm_forward(x, p[prefix + "ln1.gamma"], p[prefix + "ln1.beta"])
    attn_out, attn_cache = mha_forward(
        ln1_out,
        p[prefix + "attn.qkv.W"], p[prefix + "attn.qkv.b"],
        p[prefix + "attn.proj.W"], p[prefix + "attn.proj.b"],
        n_head,
    )
    x1 = x + attn_out

    ln2_out, ln2_cache = layernorm_forward(x1, p[prefix + "ln2.gamma"], p[prefix + "ln2.beta"])
    ffn_out, ffn_cache = ffn_forward(
        ln2_out,
        p[prefix + "ffn.fc.W"], p[prefix + "ffn.fc.b"],
        p[prefix + "ffn.proj.W"], p[prefix + "ffn.proj.b"],
    )
    x2 = x1 + ffn_out

    cache = (ln1_cache, attn_cache, ln2_cache, ffn_cache)
    return x2, cache


def block_backward(dout, cache, prefix, grads):
    """Adds block param grads into `grads` in place. Returns dx (grad w.r.t. input)."""
    ln1_cache, attn_cache, ln2_cache, ffn_cache = cache

    # x2 = x1 + ffn_out
    dx1 = dout.copy()
    dffn = dout

    dln2, dW_fc, db_fc, dW_proj_f, db_proj_f = ffn_backward(dffn, ffn_cache)
    dx_ln2, dgamma2, dbeta2 = layernorm_backward(dln2, ln2_cache)
    dx1 += dx_ln2

    # x1 = x + attn_out
    dx = dx1.copy()
    dattn = dx1
    dln1, dW_qkv, db_qkv, dW_proj_a, db_proj_a = mha_backward(dattn, attn_cache)
    dx_ln1, dgamma1, dbeta1 = layernorm_backward(dln1, ln1_cache)
    dx += dx_ln1

    grads[prefix + "ln1.gamma"] = dgamma1
    grads[prefix + "ln1.beta"] = dbeta1
    grads[prefix + "attn.qkv.W"] = dW_qkv
    grads[prefix + "attn.qkv.b"] = db_qkv
    grads[prefix + "attn.proj.W"] = dW_proj_a
    grads[prefix + "attn.proj.b"] = db_proj_a
    grads[prefix + "ln2.gamma"] = dgamma2
    grads[prefix + "ln2.beta"] = dbeta2
    grads[prefix + "ffn.fc.W"] = dW_fc
    grads[prefix + "ffn.fc.b"] = db_fc
    grads[prefix + "ffn.proj.W"] = dW_proj_f
    grads[prefix + "ffn.proj.b"] = db_proj_f

    return dx
