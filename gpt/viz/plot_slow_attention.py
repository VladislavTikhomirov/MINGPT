"""Cross-attention heatmap grid: per-(layer, head) attention weights on the
retrieved graph nodes.

For a given prompt, retrieves K nodes, runs a forward pass, and reads
`cross_attn`'s cached attention tensor `attn` (shape (B, H, T, K)) from each
block's cache. Draws one heatmap per (layer, head), with the retrieved node
names on the y-axis (columns of the attention matrix) and time along the x-axis.
"""
import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import matplotlib.pyplot as plt
import numpy as np

from gpt.config import GPTConfig
from gpt.memory.graph import KnowledgeGraph
from gpt.memory.mem_gpt import mem_gpt_forward
from gpt.memory.retrieval import retrieve
from gpt.tokenizer.bpe import BPETokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", help=".npz memory checkpoint")
    ap.add_argument("--config", default=None)
    ap.add_argument("--tokenizer", default="data/personachat_bpe")
    ap.add_argument("--graph", default=None, help="graph stem (defaults to ckpt-dir/graph_init)")
    ap.add_argument("--prompt", default="<|persona|>\ni love pizza. <MEM>\n<|dialogue|>\n<|u|> what do you like?\n<|b|>")
    ap.add_argument("--k-context", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ckpt = Path(args.checkpoint)
    cfg = GPTConfig(**json.loads(Path(args.config or ckpt.parent / "config.json").read_text()))
    params = {k: v for k, v in np.load(ckpt).items()}
    tokenizer = BPETokenizer.load(args.tokenizer)
    g_stem = Path(args.graph) if args.graph else ckpt.parent / "graph_init"
    graph = KnowledgeGraph.load(g_stem)

    ids = tokenizer.encode(args.prompt)[-cfg.ctx:]
    if not ids:
        ids = [0]
    x = np.asarray(ids, dtype=np.int64)[None]

    selected, context = retrieve(ids, tokenizer, graph, top_k=args.k_context)
    print(f"retrieved {len(selected)} nodes: {[graph.name_by_id[i] for i in selected]}")
    if len(selected) == 0:
        print("no nodes retrieved — nothing to draw")
        sys.exit(0)

    _, _, cache = mem_gpt_forward(x, params, cfg, graph_context=context)

    # cross_attn cache tuple structure: (tag, cache_q, cache_kv, q_h, k_h, v_h, attn, ...)
    # dual_block cache: (ln1_cache, attn_cache_self, lns_cache, cross_cache, ln2_cache, ffn_cache)
    n_layer = cfg.n_layer
    n_head = cfg.n_head
    all_attn = []
    for bc in cache["block_caches"]:
        cross_cache = bc[3]
        assert cross_cache[0] == "full", "cross-attn cache is empty; retrieval returned nothing"
        attn = cross_cache[6]  # (B, H, T, K)
        all_attn.append(attn[0])  # (H, T, K)

    node_names = [graph.name_by_id[i] for i in selected]
    T = all_attn[0].shape[1]
    fig, axes = plt.subplots(n_layer, n_head, figsize=(1.4 * n_head, 1.6 * n_layer), squeeze=False)
    for L in range(n_layer):
        for H in range(n_head):
            ax = axes[L][H]
            mat = all_attn[L][H]  # (T, K)
            im = ax.imshow(mat.T, aspect="auto", cmap="magma", interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if H == 0:
                ax.set_ylabel(f"L{L}", fontsize=8)
            if L == 0:
                ax.set_title(f"h{H}", fontsize=8)
    fig.suptitle(f"slow-pathway (cross) attention — {len(selected)} nodes: {', '.join(node_names[:6])}"
                 + ("..." if len(node_names) > 6 else ""), fontsize=10)
    fig.tight_layout()
    out = Path(args.out) if args.out else ckpt.parent / f"slow_attention_{ckpt.stem}.png"
    fig.savefig(out, dpi=140)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
