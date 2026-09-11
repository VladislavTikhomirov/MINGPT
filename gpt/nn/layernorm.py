import numpy as np

EPS = 1e-5


def layernorm_forward(x, gamma, beta):
    """x: (..., D). Normalizes over the last axis."""
    mu = x.mean(axis=-1, keepdims=True)
    xc = x - mu
    var = (xc * xc).mean(axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + EPS)
    xhat = xc * inv
    out = xhat * gamma + beta
    return out, (xhat, inv, gamma)


def layernorm_backward(dout, cache):
    xhat, inv, gamma = cache
    D = xhat.shape[-1]
    dgamma = (dout * xhat).reshape(-1, D).sum(axis=0)
    dbeta = dout.reshape(-1, D).sum(axis=0)

    dxhat = dout * gamma
    # dx = (1/D) * inv * (D*dxhat - sum(dxhat) - xhat * sum(dxhat*xhat))
    sum_dxhat = dxhat.sum(axis=-1, keepdims=True)
    sum_dxhat_xhat = (dxhat * xhat).sum(axis=-1, keepdims=True)
    dx = (1.0 / D) * inv * (D * dxhat - sum_dxhat - xhat * sum_dxhat_xhat)
    return dx, dgamma, dbeta
