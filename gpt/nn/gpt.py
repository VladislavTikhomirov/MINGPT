import numpy as np

from gpt.config import GPTConfig
from gpt.nn.block import block_backward, block_forward
from gpt.nn.embedding import (
    pos_embed_backward,
    pos_embed_forward,
    token_embed_backward,
    token_embed_forward,
)
from gpt.nn.layernorm import layernorm_backward, layernorm_forward
from gpt.nn.linear import linear_backward, linear_forward
from gpt.nn.ops import cross_entropy, cross_entropy_backward


def gpt_forward(ids, params, config: GPTConfig, targets=None, drop_p=0.0, rng=None):
    """ids: (B, T) int. If targets provided, also returns loss.
       Returns (logits, loss_or_None, cache).

       drop_p + rng: dropout is applied during training only. Pass rng=None
       (default) or drop_p=0 for a deterministic eval/inference pass.
    """
    B, T = ids.shape
    assert T <= config.ctx, f"sequence length {T} > ctx {config.ctx}"

    tok, tok_cache = token_embed_forward(ids, params["wte"])  # (B, T, D)
    pos, pos_cache = pos_embed_forward(T, params["wpe"])  # (T, D)
    x = tok + pos[None]  # (B, T, D)

    block_caches = []
    for i in range(config.n_layer):
        x, bcache = block_forward(x, params, f"blocks.{i}.", config.n_head,
                                  drop_p=drop_p, rng=rng)
        block_caches.append(bcache)

    x, lnf_cache = layernorm_forward(x, params["ln_f.gamma"], params["ln_f.beta"])
    logits, head_cache = linear_forward(x, params["head.W"], params["head.b"])  # (B, T, V)

    loss = None
    if targets is not None:
        logits_flat = logits.reshape(-1, logits.shape[-1])
        targets_flat = targets.reshape(-1)
        loss = cross_entropy(logits_flat, targets_flat)

    cache = {
        "ids": ids,
        "targets": targets,
        "tok_cache": tok_cache,
        "pos_cache": pos_cache,
        "block_caches": block_caches,
        "lnf_cache": lnf_cache,
        "head_cache": head_cache,
        "logits_shape": logits.shape,
    }
    return logits, loss, cache


def gpt_backward(cache, params, config: GPTConfig):
    """Backprop from the loss stored in cache. Returns grads dict (mirrors params)."""
    grads: dict[str, np.ndarray] = {}

    B, T, V = cache["logits_shape"]
    targets = cache["targets"]
    assert targets is not None, "gpt_backward requires forward called with targets"

    # logits gradient from cross-entropy
    logits_flat = None  # we don't need it — CE backward only needs (logits, targets),
    # but we already threw the logits away. Recompute via head cache: linear cache holds x pre-head.
    # Simpler: recompute logits by running head linear forward again from lnf output.
    # To avoid recomputation, we re-derive dlogits directly: softmax(logits) - onehot / N.
    # We need logits back for softmax. Retrieve from head_cache: linear cache is (x, W), so:
    x_pre_head, W_head = cache["head_cache"]
    logits = x_pre_head @ W_head + params["head.b"]  # (B, T, V)
    logits_flat = logits.reshape(-1, V)
    dlogits_flat = cross_entropy_backward(logits_flat, targets.reshape(-1))
    dlogits = dlogits_flat.reshape(B, T, V)

    # head linear
    dx, dW_head, db_head = linear_backward(dlogits, cache["head_cache"])
    grads["head.W"] = dW_head
    grads["head.b"] = db_head

    # final LayerNorm
    dx, dgamma, dbeta = layernorm_backward(dx, cache["lnf_cache"])
    grads["ln_f.gamma"] = dgamma
    grads["ln_f.beta"] = dbeta

    # blocks (reverse order)
    for i in reversed(range(config.n_layer)):
        dx = block_backward(dx, cache["block_caches"][i], f"blocks.{i}.", grads)

    # tok + pos embeddings (both received the same upstream dx since x = tok + pos)
    grads["wte"] = token_embed_backward(dx, cache["tok_cache"], config.vocab_size)
    grads["wpe"] = pos_embed_backward(dx, cache["pos_cache"], config.ctx)

    return grads
