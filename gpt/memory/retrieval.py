"""Hybrid retrieval: symbolic entity shortlist + embedding re-rank.

Given the current token sequence, we
  1. Decode the last N tokens back to text.
  2. Extract entity-name spans via `entity.extract_mentions` against the
     graph's known names.
  3. Look those names up in the graph to get anchor node ids.
  4. Expand 1-hop through `graph.adj` to get a candidate set.
  5. If |candidates| > top_k, re-rank by dot-product against the mean
     anchor-embedding and keep the top_k.

No trainable retrieval params in this MVP — the shortlist step is not
differentiable anyway (it's an integer lookup + top-k), and the rerank uses
raw graph embeddings for scoring. Add a learned `W_ret` later if desired.
"""
import numpy as np

from gpt.memory.entity import extract_mentions
from gpt.memory.graph import KnowledgeGraph


def retrieve(token_ids: list[int], tokenizer, graph: KnowledgeGraph,
             window_tokens: int = 64, top_k: int = 8, k_hops: int = 1
             ) -> tuple[list[int], np.ndarray]:
    """Return (selected_ids, embeddings) where embeddings has shape (K, d_model)."""
    if graph.n_nodes == 0:
        return [], np.zeros((0, graph.d_model), dtype=np.float32)

    window = token_ids[-window_tokens:]
    text = tokenizer.decode(window)
    known = list(graph.id_by_name.keys())
    mentions = extract_mentions(text, known)
    if not mentions:
        return [], np.zeros((0, graph.d_model), dtype=np.float32)

    anchor_ids = []
    seen: set[int] = set()
    for name, _, _ in mentions:
        nid = graph.id_of(name)
        if nid is not None and nid not in seen:
            anchor_ids.append(nid)
            seen.add(nid)

    if not anchor_ids:
        return [], np.zeros((0, graph.d_model), dtype=np.float32)

    candidate_ids = graph.expand(anchor_ids, k_hops=k_hops)
    if not candidate_ids:
        return [], np.zeros((0, graph.d_model), dtype=np.float32)

    if len(candidate_ids) <= top_k:
        selected = candidate_ids
    else:
        # embedding rerank: score = dot(anchor_mean, E[c]) for each candidate
        anchor_mean = graph.E[anchor_ids].mean(axis=0)   # (d_model,)
        cand_arr = np.asarray(candidate_ids)
        scores = graph.E[cand_arr] @ anchor_mean         # (n_cand,)
        top_idx = np.argpartition(-scores, top_k)[:top_k]
        selected = cand_arr[top_idx].tolist()

    embeddings = graph.E[selected].astype(np.float32)
    return selected, embeddings
