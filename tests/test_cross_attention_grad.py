import numpy as np

from gpt.nn.cross_attention import cross_attn_backward, cross_attn_forward

TOL = 1e-6


def numgrad(f, x, eps=1e-5):
    g = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        v = x[idx]
        x[idx] = v + eps
        a = f(x)
        x[idx] = v - eps
        b = f(x)
        x[idx] = v
        g[idx] = (a - b) / (2 * eps)
        it.iternext()
    return g


def _fresh_params(D, rng):
    return dict(
        x=rng.standard_normal((2, 5, D)),
        context=rng.standard_normal((2, 3, D)),
        W_q=rng.standard_normal((D, D)) * 0.1,
        b_q=rng.standard_normal(D) * 0.1,
        W_kv=rng.standard_normal((D, 2 * D)) * 0.1,
        b_kv=rng.standard_normal(2 * D) * 0.1,
        W_o=rng.standard_normal((D, D)) * 0.1,
        b_o=rng.standard_normal(D) * 0.1,
    )


def test_cross_attn_grad():
    rng = np.random.default_rng(0)
    D, H = 8, 2
    p = _fresh_params(D, rng)
    out, cache = cross_attn_forward(p["x"], p["context"], p["W_q"], p["b_q"],
                                    p["W_kv"], p["b_kv"], p["W_o"], p["b_o"], H)
    dout = rng.standard_normal(out.shape)
    dx, dctx, dW_q, db_q, dW_kv, db_kv, dW_o, db_o = cross_attn_backward(dout, cache)

    def f(name, tensor):
        args = dict(p)
        args[name] = tensor
        o, _ = cross_attn_forward(args["x"], args["context"], args["W_q"], args["b_q"],
                                  args["W_kv"], args["b_kv"], args["W_o"], args["b_o"], H)
        return (o * dout).sum()

    for name, ana in [("x", dx), ("context", dctx), ("W_q", dW_q), ("b_q", db_q),
                      ("W_kv", dW_kv), ("b_kv", db_kv), ("W_o", dW_o), ("b_o", db_o)]:
        num = numgrad(lambda t, n=name: f(n, t), p[name])
        err = np.max(np.abs(num - ana))
        assert err < TOL, f"{name}: err={err}"


def test_cross_attn_empty_context():
    rng = np.random.default_rng(0)
    D, H = 8, 2
    p = _fresh_params(D, rng)
    empty = np.zeros((2, 0, D))
    out, cache = cross_attn_forward(p["x"], empty, p["W_q"], p["b_q"],
                                    p["W_kv"], p["b_kv"], p["W_o"], p["b_o"], H)
    # Empty context => zero output and zero grads for every param.
    assert out.shape == p["x"].shape
    assert np.allclose(out, 0)
    dout = rng.standard_normal(out.shape)
    dx, dctx, dW_q, db_q, dW_kv, db_kv, dW_o, db_o = cross_attn_backward(dout, cache)
    for g in (dx, dctx, dW_q, db_q, dW_kv, db_kv, dW_o, db_o):
        assert np.allclose(g, 0)


def test_cross_attn_zero_output_projection_is_identity_free():
    """If W_o and b_o are zero, the cross-attention output must be exactly zero
    regardless of the other inputs. This is what makes the 'adapter' init work
    — new blocks start behaviourally invisible."""
    rng = np.random.default_rng(0)
    D, H = 8, 2
    p = _fresh_params(D, rng)
    p["W_o"] = np.zeros_like(p["W_o"])
    p["b_o"] = np.zeros_like(p["b_o"])
    out, _ = cross_attn_forward(p["x"], p["context"], p["W_q"], p["b_q"],
                                p["W_kv"], p["b_kv"], p["W_o"], p["b_o"], H)
    assert np.allclose(out, 0)
