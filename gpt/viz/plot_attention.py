"""Extract per-(layer, head) attention patterns and render a heatmap grid.

Usage: python -m gpt.viz.plot_attention <checkpoint.npz> <run_dir> [prompt]
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gpt.config import GPTConfig
from gpt.nn.gpt import gpt_forward
from gpt.tokenizer.bpe import BPETokenizer


def _config_from_run_dir(run_dir: Path, params) -> GPTConfig:
    cfg_path = run_dir / "config.json"
    if cfg_path.exists():
        import json
        d = json.loads(cfg_path.read_text())
        return GPTConfig(**d)
    # Fallback: infer from params, guess n_head.
    n_layer = 0
    while f"blocks.{n_layer}.ln1.gamma" in params:
        n_layer += 1
    d_model = params["ln_f.gamma"].shape[0]
    for h in [8, 6, 4, 2, 1]:
        if d_model % h == 0:
            n_head = h
            break
    return GPTConfig(vocab_size=params["wte"].shape[0], ctx=params["wpe"].shape[0],
                     n_layer=n_layer, d_model=d_model, n_head=n_head)


def main():
    if len(sys.argv) < 3:
        print(__doc__); sys.exit(1)
    ckpt_path = Path(sys.argv[1])
    run_dir = Path(sys.argv[2])
    prompt = sys.argv[3] if len(sys.argv) > 3 else "\nROMEO: "

    params = {k: v for k, v in np.load(ckpt_path).items()}
    cfg = _config_from_run_dir(run_dir, params)

    tok = BPETokenizer.load("data/bpe")

    ids = tok.encode(prompt)[-cfg.ctx:]
    if not ids:
        ids = [0]
    x = np.asarray(ids, dtype=np.int64)[None]
    _, _, cache = gpt_forward(x, params, cfg)
    n_layer = cfg.n_layer

    # attn tensor lives inside each block cache: block cache = (ln1, attn_cache, ln2, ffn)
    # attn_cache = (cache_qkv, q, k, v, attn, ctx_merged, cache_out, n_head, scale, B,T,D,head_dim)
    attns = []
    for bcache in cache["block_caches"]:
        attn_cache = bcache[1]
        attn = attn_cache[4]  # (B, H, T, T)
        attns.append(attn[0])  # (H, T, T)

    n_head = cfg.n_head
    fig, axes = plt.subplots(n_layer, n_head, figsize=(1.6 * n_head, 1.6 * n_layer), squeeze=False)
    for L in range(n_layer):
        for H in range(n_head):
            ax = axes[L][H]
            # Mask the upper triangle (causal) with NaN for visibility
            T = attns[L][H].shape[0]
            mat = attns[L][H].copy()
            mask = np.triu(np.ones((T, T), dtype=bool), k=1)
            mat[mask] = np.nan
            im = ax.imshow(mat, cmap="magma", vmin=0.0, vmax=None, aspect="auto",
                           interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if H == 0:
                ax.set_ylabel(f"L{L}", fontsize=8)
            if L == 0:
                ax.set_title(f"h{H}", fontsize=8)
    fig.suptitle(f"attention — prompt: {prompt!r}", fontsize=10)
    fig.tight_layout()
    out = run_dir / f"attention_{ckpt_path.stem}.png"
    fig.savefig(out, dpi=140)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
