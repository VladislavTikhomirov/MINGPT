import numpy as np

from gpt.memory.ewc import ewc_penalty, merge_grads_


def test_ewc_penalty_and_grad():
    rng = np.random.default_rng(0)
    theta0 = {"a": rng.standard_normal(4), "b": rng.standard_normal((3, 2))}
    theta = {k: v + 0.1 for k, v in theta0.items()}
    F = {k: np.abs(rng.standard_normal(v.shape)) for k, v in theta0.items()}
    lam = 2.0

    L, grads = ewc_penalty(theta, theta0, F, lam)
    expected_L = 0.5 * lam * sum(float((F[k] * (theta[k] - theta0[k])**2).sum()) for k in theta)
    assert abs(L - expected_L) < 1e-9

    # d/dθ (lam/2 * F * (θ - θ0)^2) = lam * F * (θ - θ0)
    for k in theta:
        expected = lam * F[k] * (theta[k] - theta0[k])
        assert np.allclose(grads[k], expected)


def test_ewc_penalty_ignores_extra_params():
    theta0 = {"a": np.zeros(3)}
    theta = {"a": np.ones(3), "b": np.ones(3)}  # b has no anchor
    F = {"a": np.ones(3)}
    L, grads = ewc_penalty(theta, theta0, F, 1.0)
    assert "b" not in grads
    assert set(grads.keys()) == {"a"}


def test_merge_grads_adds_into_place():
    lm = {"a": np.array([1.0, 2.0])}
    ewc = {"a": np.array([10.0, 20.0])}
    merge_grads_(lm, ewc)
    assert np.allclose(lm["a"], [11.0, 22.0])


def test_ewc_zero_lambda_is_noop():
    theta0 = {"a": np.zeros(3)}
    theta = {"a": np.ones(3) * 5}
    F = {"a": np.ones(3)}
    L, grads = ewc_penalty(theta, theta0, F, lam=0.0)
    assert L == 0.0
    assert np.allclose(grads["a"], 0)
