"""Visualise the state of a KnowledgeGraph as a 2-D scatter of node embeddings.

Uses a cheap 2-D projection (PCA to 2 components in pure numpy — no sklearn).
Draws nodes as points labelled with their names, and edges as thin lines.

Usage:
  python -m gpt.viz.plot_graph <graph-stem> [--out plot.png] [--max-labels 40]
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gpt.memory.graph import KnowledgeGraph


def _pca_2d(E: np.ndarray) -> np.ndarray:
    Ec = E - E.mean(axis=0, keepdims=True)
    # SVD-based PCA: keep the 2 leading right singular vectors
    _, _, Vt = np.linalg.svd(Ec, full_matrices=False)
    return Ec @ Vt[:2].T  # (n, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("graph_stem", help="path stem (no extension) of a saved KnowledgeGraph")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-labels", type=int, default=50,
                    help="max node names to draw as text (keeps the plot readable)")
    args = ap.parse_args()

    g = KnowledgeGraph.load(args.graph_stem)
    print(f"loaded {g.n_nodes:,} nodes, {int(g.adj.sum() // 2):,} edges")
    if g.n_nodes < 2:
        print("graph too small to plot")
        sys.exit(0)

    E = g.E[:g.n_nodes]
    xy = _pca_2d(E)

    fig, ax = plt.subplots(figsize=(11, 8))
    # edges
    for i in range(g.n_nodes):
        for j in range(i + 1, g.n_nodes):
            if g.adj[i, j]:
                ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]],
                        color="gray", alpha=0.25, linewidth=0.5, zorder=1)
    # nodes
    degrees = g.adj[:g.n_nodes, :g.n_nodes].sum(axis=1)
    ax.scatter(xy[:, 0], xy[:, 1], c=degrees, cmap="viridis", s=25 + degrees * 4,
               edgecolor="black", linewidth=0.4, alpha=0.9, zorder=2)
    # labels — most-connected first
    order = np.argsort(-degrees)[: args.max_labels]
    for i in order:
        ax.text(xy[i, 0], xy[i, 1] + 0.02, g.name_by_id[i], fontsize=7, ha="center",
                color="black", alpha=0.85, zorder=3)
    ax.set_title(f"Graph: {g.n_nodes:,} nodes, {int(g.adj.sum()//2):,} edges  (PCA 2-D projection)")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.grid(alpha=0.2)
    out = Path(args.out) if args.out else Path(args.graph_stem + "_graph.png")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
