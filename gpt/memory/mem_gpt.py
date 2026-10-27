"""Memory-augmented GPT: dual-pathway blocks + external graph context.

Forward accepts an optional (B, K, D) graph context that every block cross-attends
to. If K == 0, the slow pathway is a no-op (zeros) and the model behaves exactly
like the base `gpt_forward`.

Params dict extends the base params with per-block slow-pathway entries:
    blocks.i.ln_slow.{gamma, beta}
    blocks.i.cross.q.{W, b}
    blocks.i.cross.kv.{W, b}
    blocks.i.cross.o.{W, b}    <-- zero-initialised (adapter idiom)
"""
import numpy as np

from gpt.config import GPTConfig
from gpt.nn.dual_block import dual_block_backward, dual_block_forward
from gpt.nn.embedding import (
    pos_embed_backward,
    pos_embed_forward,
    token_embed_backward,
    token_embed_forward,
)
from gpt.nn.layernorm import layernorm_backward, layernorm_forward
from gpt.nn.linear import linear_backward, linear_forward
from gpt.nn.ops import cross_entropy, cross_entropy_backward


def init_slow_params(config: GPTConfig, seed: int = 0, inner_mult: int = 1) -> dict:
    """Just the new slow-pathway params. Merge with base params to get the full dict.

    inner_mult scales the cross-attention inner dimension (D_inner = inner_mult * d_model).
    Setting inner_mult > 1 makes the adapter wider without touching the base model.
    """
    rng = np.random.default_rng(seed)
    d = config.d_model
    d_inner = inner_mult * d
    assert d_inner % config.n_head == 0, (
        f"d_inner={d_inner} not divisible by n_head={config.n_head}"
    )
    p: dict[str, np.ndarray] = {}
    for i in range(config.n_layer):
        pre = f"blocks.{i}."
        p[pre + "ln_slow.gamma"] = np.ones((d,), dtype=np.float32)
        p[pre + "ln_slow.beta"] = np.zeros((d,), dtype=np.float32)
        p[pre + "cross.q.W"] = rng.normal(0.0, 0.02, size=(d, d_inner)).astype(np.float32)
        p[pre + "cross.q.b"] = np.zeros((d_inner,), dtype=np.float32)
        p[pre + "cross.kv.W"] = rng.normal(0.0, 0.02, size=(d, 2 * d_inner)).astype(np.float32)
        p[pre + "cross.kv.b"] = np.zeros((2 * d_inner,), dtype=np.float32)
        # Zero-init output projection so an empty graph => identity behaviour.
        p[pre + "cross.o.W"] = np.zeros((d_inner, d), dtype=np.float32)
        p[pre + "cross.o.b"] = np.zeros((d,), dtype=np.float32)
    return p


def mem_gpt_forward(ids, params, config: GPTConfig, graph_context, targets=None,
                    drop_p=0.0, rng=None):
    """Same signature as gpt_forward + `graph_context: (B, K, D) or (K, D) or None`.

    drop_p + rng are forwarded to every dual-pathway block for training-time
    dropout on the self-attn, cross-attn, and ffn residual outputs.
    """
    B, T = ids.shape
    assert T <= config.ctx

    if graph_context is None:
        graph_context = np.zeros((B, 0, config.d_model), dtype=np.float32)
    elif graph_context.ndim == 2:
        graph_context = np.broadcast_to(graph_context[None],
                                        (B, graph_context.shape[0], config.d_model)).copy()

    tok, tok_cache = token_embed_forward(ids, params["wte"])
    pos, pos_cache = pos_embed_forward(T, params["wpe"])
    x = tok + pos[None]

    block_caches = []
    dctxs: list[np.ndarray] = []  # will collect per-block grads on context during backward
    for i in range(config.n_layer):
        x, bcache = dual_block_forward(x, params, f"blocks.{i}.", config.n_head,
                                        graph_context, drop_p=drop_p, rng=rng)
        block_caches.append(bcache)

    x, lnf_cache = layernorm_forward(x, params["ln_f.gamma"], params["ln_f.beta"])
    logits, head_cache = linear_forward(x, params["head.W"], params["head.b"])  # (B, T, V)

    loss = None
    if targets is not None:
        loss = cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))

    cache = {
        "ids": ids,
        "targets": targets,
        "graph_context_shape": graph_context.shape,
        "tok_cache": tok_cache,
        "pos_cache": pos_cache,
        "block_caches": block_caches,
        "lnf_cache": lnf_cache,
        "head_cache": head_cache,
        "logits_shape": logits.shape,
    }
    return logits, loss, cache


def mem_gpt_backward(cache, params, config: GPTConfig):
    grads: dict[str, np.ndarray] = {}
    B, T, V = cache["logits_shape"]
    targets = cache["targets"]
    assert targets is not None, "mem_gpt_backward requires forward called with targets"

    # dlogits via CE
    x_pre_head, W_head = cache["head_cache"]
    logits = x_pre_head @ W_head + params["head.b"]
    dlogits = cross_entropy_backward(logits.reshape(-1, V), targets.reshape(-1)).reshape(B, T, V)

    dx, dW_head, db_head = linear_backward(dlogits, cache["head_cache"])
    grads["head.W"] = dW_head
    grads["head.b"] = db_head

    dx, dg, db = layernorm_backward(dx, cache["lnf_cache"])
    grads["ln_f.gamma"] = dg
    grads["ln_f.beta"] = db

    # Sum dcontext across all blocks (they share the same context).
    dcontext_total = np.zeros(cache["graph_context_shape"], dtype=np.float32)
    for i in reversed(range(config.n_layer)):
        dx, dctx = dual_block_backward(dx, cache["block_caches"][i], f"blocks.{i}.", grads)
        dcontext_total += dctx

    grads["wte"] = token_embed_backward(dx, cache["tok_cache"], config.vocab_size)
    grads["wpe"] = pos_embed_backward(dx, cache["pos_cache"], config.ctx)

    return grads, dcontext_total
