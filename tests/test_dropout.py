import numpy as np

from gpt.nn.ops import dropout_backward, dropout_forward


def test_dropout_noop_when_rng_none():
    x = np.random.default_rng(0).standard_normal((3, 4))
    out, mask = dropout_forward(x, p=0.5, rng=None)
    assert mask is None
    assert np.allclose(out, x)
    assert np.allclose(dropout_backward(x, None), x)


def test_dropout_noop_when_p_zero():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3, 4))
    out, mask = dropout_forward(x, p=0.0, rng=rng)
    assert mask is None
    assert np.allclose(out, x)


def test_dropout_scaling_preserves_expectation():
    """Expected magnitude of inverted dropout output == input."""
    rng = np.random.default_rng(42)
    x = np.ones((2000,), dtype=np.float32) * 3.0
    out, mask = dropout_forward(x, p=0.3, rng=rng)
    # mean survivor magnitude = 3.0 * (1/0.7) * 0.7 (expectation) ~= 3.0
    assert abs(out.mean() - 3.0) < 0.1
    # ~30% of positions are exactly zero
    assert 0.25 < (out == 0).mean() < 0.35


def test_dropout_grad_check():
    """Dropout is piecewise linear; analytical grad = dout * mask, which must
    match the numerical grad of the forward with the SAME fixed mask."""
    rng = np.random.default_rng(7)
    x = rng.standard_normal((4, 5)).astype(np.float64)
    p = 0.4

    # Snapshot a mask from one forward and reuse it (dropout is only stochastic
    # on the mask, so pinning the mask makes it deterministic).
    _, mask = dropout_forward(x, p, np.random.default_rng(123))

    def forward_with_fixed_mask(xi):
        return (xi * mask).sum()  # same as (dropout_forward with that mask)[0].sum()

    # analytical grad
    dout = np.ones_like(x)
    dx_ana = dropout_backward(dout, mask)

    # numerical grad
    eps = 1e-5
    dx_num = np.zeros_like(x)
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            xp = x.copy(); xp[i, j] += eps
            xm = x.copy(); xm[i, j] -= eps
            dx_num[i, j] = (forward_with_fixed_mask(xp) - forward_with_fixed_mask(xm)) / (2 * eps)
    assert np.max(np.abs(dx_ana - dx_num)) < 1e-6
