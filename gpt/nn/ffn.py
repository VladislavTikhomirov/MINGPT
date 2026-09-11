from gpt.nn.linear import linear_forward, linear_backward
from gpt.nn.ops import gelu, gelu_backward


def ffn_forward(x, W_fc, b_fc, W_proj, b_proj):
    h, cache_fc = linear_forward(x, W_fc, b_fc)
    a = gelu(h)
    out, cache_proj = linear_forward(a, W_proj, b_proj)
    cache = (cache_fc, h, cache_proj)
    return out, cache


def ffn_backward(dout, cache):
    cache_fc, h, cache_proj = cache
    da, dW_proj, db_proj = linear_backward(dout, cache_proj)
    dh = gelu_backward(da, h)
    dx, dW_fc, db_fc = linear_backward(dh, cache_fc)
    return dx, dW_fc, db_fc, dW_proj, db_proj
