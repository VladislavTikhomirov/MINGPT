"""Vocab-surgery + checkpoint loading utilities for the memory-augmented model.

For our PersonaChat build we reserved the `<MEM>` id at BPE-training time, so
the base checkpoint already has the right vocab_size and no surgery is
strictly required. `load_and_prepare` still runs a small sanity check and, if
the `<MEM>` row/column is suspiciously close to zero (untouched during
training), re-initialises it as the mean of the surrounding rows — which
gives it a sensible starting representation instead of raw random noise.
"""
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from gpt.config import GPTConfig
from gpt.tokenizer.bpe import BPETokenizer


def load_base_checkpoint(ckpt_path: str | Path,
                         tokenizer: BPETokenizer,
                         config_path: str | Path | None = None,
                         ) -> tuple[dict, GPTConfig]:
    """Load an .npz checkpoint. If a config.json is available alongside, use it;
    otherwise infer the shape from the params.
    """
    ckpt_path = Path(ckpt_path)
    params = {k: v for k, v in np.load(ckpt_path).items()}

    if config_path is None:
        default = ckpt_path.parent / "config.json"
        config_path = default if default.exists() else None
    if config_path is not None:
        cfg = GPTConfig(**json.loads(Path(config_path).read_text()))
    else:
        cfg = _infer_config(params)

    _sanity_check(params, cfg, tokenizer)
    _reinit_mem_row_if_dead(params, tokenizer)
    return params, cfg


def _infer_config(params) -> GPTConfig:
    n_layer = 0
    while f"blocks.{n_layer}.ln1.gamma" in params:
        n_layer += 1
    d_model = params["ln_f.gamma"].shape[0]
    vocab = params["wte"].shape[0]
    ctx = params["wpe"].shape[0]
    for h in [8, 6, 4, 2, 1]:
        if d_model % h == 0:
            n_head = h
            break
    return GPTConfig(vocab_size=vocab, ctx=ctx, n_layer=n_layer, d_model=d_model, n_head=n_head)


def _sanity_check(params, cfg: GPTConfig, tokenizer: BPETokenizer):
    assert params["wte"].shape[0] == cfg.vocab_size, (
        f"wte rows {params['wte'].shape[0]} != cfg.vocab_size {cfg.vocab_size}"
    )
    assert cfg.vocab_size == tokenizer.vocab_size, (
        f"cfg.vocab_size {cfg.vocab_size} != tokenizer.vocab_size {tokenizer.vocab_size}. "
        "Did you forget to train the base model with the memory tokenizer?"
    )
    assert params["head.W"].shape[1] == cfg.vocab_size


def _reinit_mem_row_if_dead(params, tokenizer: BPETokenizer,
                             dead_threshold: float = 1e-3):
    mem_id = tokenizer.special_to_id.get("<MEM>")
    if mem_id is None:
        return
    wte_row = params["wte"][mem_id]
    if float(np.linalg.norm(wte_row)) < dead_threshold:
        # Never trained; give it a sensible init = mean of the other rows + noise
        mean = params["wte"].mean(axis=0)
        params["wte"][mem_id] = mean + np.random.default_rng(0).normal(0, 0.02, size=mean.shape).astype(params["wte"].dtype)
        head_col = params["head.W"][:, mem_id]
        if float(np.linalg.norm(head_col)) < dead_threshold:
            head_mean = params["head.W"].mean(axis=1)
            params["head.W"][:, mem_id] = head_mean
            params["head.b"][mem_id] = float(params["head.b"].mean())


def save_config(cfg: GPTConfig, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(asdict(cfg), indent=2))
