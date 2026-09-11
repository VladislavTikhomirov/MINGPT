import numpy as np

from gpt.config import GPTConfig
from gpt.nn.attention import mha_backward, mha_forward
from gpt.nn.embedding import (
    pos_embed_backward,
    pos_embed_forward,
    token_embed_backward,
    token_embed_forward,
)
from gpt.nn.ffn import ffn_backward, ffn_forward
from gpt.nn.gpt import gpt_backward, gpt_forward
from gpt.nn.init import init_params
from gpt.nn.layernorm import layernorm_backward, layernorm_forward
from gpt.nn.linear import linear_backward, linear_forward
from gpt.nn.ops import cross_entropy, cross_entropy_backward, gelu, gelu_backward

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


def test_gelu_grad():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(6)
    ana = gelu_backward(np.ones_like(x), x)
    num = numgrad(lambda x_: gelu(x_).sum(), x)
    assert np.max(np.abs(ana - num)) < TOL


def test_cross_entropy_grad():
    rng = np.random.default_rng(0)
    logits = rng.standard_normal((5, 8))
    targets = rng.integers(0, 8, size=(5,))
    ana = cross_entropy_backward(logits, targets)
    num = numgrad(lambda L: cross_entropy(L, targets), logits)
    assert np.max(np.abs(ana - num)) < TOL


def test_linear_grad():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 3, 5))
    W = rng.standard_normal((5, 7))
    b = rng.standard_normal(7)
    out, cache = linear_forward(x, W, b)
    dout = rng.standard_normal(out.shape)
    dx, dW, db = linear_backward(dout, cache)
    assert np.max(np.abs(dx - numgrad(lambda x_: (linear_forward(x_, W, b)[0] * dout).sum(), x))) < TOL
    assert np.max(np.abs(dW - numgrad(lambda W_: (linear_forward(x, W_, b)[0] * dout).sum(), W))) < TOL
    assert np.max(np.abs(db - numgrad(lambda b_: (linear_forward(x, W, b_)[0] * dout).sum(), b))) < TOL


def test_layernorm_grad():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 4, 6))
    g = rng.standard_normal(6)
    be = rng.standard_normal(6)
    out, cache = layernorm_forward(x, g, be)
    dout = rng.standard_normal(out.shape)
    dx, dg, dbe = layernorm_backward(dout, cache)
    assert np.max(np.abs(dx - numgrad(lambda x_: (layernorm_forward(x_, g, be)[0] * dout).sum(), x))) < TOL
    assert np.max(np.abs(dg - numgrad(lambda g_: (layernorm_forward(x, g_, be)[0] * dout).sum(), g))) < TOL
    assert np.max(np.abs(dbe - numgrad(lambda b_: (layernorm_forward(x, g, b_)[0] * dout).sum(), be))) < TOL


def test_token_embed_grad():
    rng = np.random.default_rng(0)
    V, D = 9, 5
    Wte = rng.standard_normal((V, D))
    ids = rng.integers(0, V, size=(2, 4))
    out, cache = token_embed_forward(ids, Wte)
    dout = rng.standard_normal(out.shape)
    dWte = token_embed_backward(dout, cache, V)
    num = numgrad(lambda W_: (token_embed_forward(ids, W_)[0] * dout).sum(), Wte)
    assert np.max(np.abs(dWte - num)) < TOL


def test_pos_embed_grad():
    rng = np.random.default_rng(0)
    ctx, D = 6, 4
    Wpe = rng.standard_normal((ctx, D))
    T = 5
    _, cache = pos_embed_forward(T, Wpe)
    dout_batched = rng.standard_normal((3, T, D))
    dWpe = pos_embed_backward(dout_batched, cache, ctx)
    num = numgrad(lambda W_: (pos_embed_forward(T, W_)[0][None] * dout_batched).sum(), Wpe)
    assert np.max(np.abs(dWpe - num)) < TOL


def test_mha_grad():
    rng = np.random.default_rng(0)
    B, T, D, H = 2, 4, 8, 2
    x = rng.standard_normal((B, T, D))
    Wq = rng.standard_normal((D, 3 * D)) * 0.1
    bq = rng.standard_normal(3 * D) * 0.1
    Wo = rng.standard_normal((D, D)) * 0.1
    bo = rng.standard_normal(D) * 0.1
    out, cache = mha_forward(x, Wq, bq, Wo, bo, H)
    dout = rng.standard_normal(out.shape)
    dx, dWq, dbq, dWo, dbo = mha_backward(dout, cache)
    f = lambda v: (mha_forward(*v, H)[0] * dout).sum()
    for name, ana, orig, slot in [
        ("dx", dx, x, 0),
        ("dWq", dWq, Wq, 1),
        ("dbq", dbq, bq, 2),
        ("dWo", dWo, Wo, 3),
        ("dbo", dbo, bo, 4),
    ]:
        args = [x, Wq, bq, Wo, bo]
        def g(a, slot=slot, args=args):
            args = list(args)
            args[slot] = a
            return (mha_forward(*args, H)[0] * dout).sum()
        num = numgrad(g, orig)
        assert np.max(np.abs(ana - num)) < TOL, f"{name} fails"


def test_ffn_grad():
    rng = np.random.default_rng(0)
    D = 6
    x = rng.standard_normal((2, 3, D))
    Wf = rng.standard_normal((D, 4 * D)) * 0.1
    bf = rng.standard_normal(4 * D) * 0.1
    Wp = rng.standard_normal((4 * D, D)) * 0.1
    bp = rng.standard_normal(D) * 0.1
    out, cache = ffn_forward(x, Wf, bf, Wp, bp)
    dout = rng.standard_normal(out.shape)
    dx, dWf, dbf, dWp, dbp = ffn_backward(dout, cache)
    args = [x, Wf, bf, Wp, bp]
    for slot, ana, orig in [(0, dx, x), (1, dWf, Wf), (2, dbf, bf), (3, dWp, Wp), (4, dbp, bp)]:
        def g(a, slot=slot):
            aa = list(args); aa[slot] = a
            return (ffn_forward(*aa)[0] * dout).sum()
        num = numgrad(g, orig)
        assert np.max(np.abs(ana - num)) < TOL


def test_gpt_end_to_end_grad():
    cfg = GPTConfig(vocab_size=11, ctx=5, n_layer=2, n_head=2, d_model=8)
    p = {k: v.astype(np.float64) for k, v in init_params(cfg, seed=0).items()}
    rng = np.random.default_rng(1)
    ids = rng.integers(0, cfg.vocab_size, size=(2, cfg.ctx))
    targets = rng.integers(0, cfg.vocab_size, size=(2, cfg.ctx))
    _, _, cache = gpt_forward(ids, p, cfg, targets)
    grads = gpt_backward(cache, p, cfg)

    def loss_fn():
        _, l, _ = gpt_forward(ids, p, cfg, targets)
        return l

    # Spot-check every kind of parameter; skip the largest ones for speed.
    checks = ["head.W", "head.b", "ln_f.gamma", "ln_f.beta",
              "blocks.0.ln1.gamma", "blocks.0.attn.qkv.b", "blocks.0.attn.proj.W",
              "blocks.1.ffn.fc.b", "blocks.1.ffn.proj.W",
              "wpe", "wte"]
    for name in checks:
        x = p[name]
        num = numgrad(lambda _x: loss_fn(), x)  # loss_fn uses p directly
        err = np.max(np.abs(num - grads[name]))
        assert err < 1e-5, f"{name}: err={err}"


def test_adamw_minimises_quadratic():
    from gpt.optim.adamw import AdamW
    target = np.array([1.0, -2.0, 0.5])
    params = {"x.W": np.zeros(3)}
    opt = AdamW(params, lr=0.05, weight_decay=0.0)
    for _ in range(3000):
        x = params["x.W"]
        opt.step(params, {"x.W": 2 * (x - target)})
    assert np.max(np.abs(params["x.W"] - target)) < 5e-3
