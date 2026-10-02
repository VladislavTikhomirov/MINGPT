"""KnowledgeGraph: preallocated node table + dense adjacency + name lookup.

Design notes:
- Dense (max_nodes, max_nodes) adjacency is wasteful in the limit but at
  max_nodes=2048 it's 4 MB of bool — trivial.
- Node embeddings live in `E: (max_nodes, d_model) float32`, occupying
  contiguous rows [0, n_nodes). Preallocating means AdamW state stays a
  fixed shape.
- Names are canonicalised via `_norm` (lowercase, whitespace-collapsed) so
  "Pizza" and "pizza" map to the same node.
"""
import json
import re
from pathlib import Path

import numpy as np

_NORM_RE = re.compile(r"\s+")


def _norm(name: str) -> str:
    return _NORM_RE.sub(" ", name.strip().lower())


class KnowledgeGraph:
    def __init__(self, max_nodes: int, d_model: int):
        self.max_nodes = int(max_nodes)
        self.d_model = int(d_model)
        self.E = np.zeros((max_nodes, d_model), dtype=np.float32)
        self.adj = np.zeros((max_nodes, max_nodes), dtype=bool)
        self.id_by_name: dict[str, int] = {}
        self.name_by_id: dict[int, str] = {}
        self.n_nodes = 0

    def has(self, name: str) -> bool:
        return _norm(name) in self.id_by_name

    def id_of(self, name: str) -> int | None:
        return self.id_by_name.get(_norm(name))

    def add_node(self, name: str, embedding: np.ndarray) -> int:
        """Insert a new node; return its id. If name already exists, return existing id."""
        key = _norm(name)
        if key in self.id_by_name:
            return self.id_by_name[key]
        if self.n_nodes >= self.max_nodes:
            raise RuntimeError(f"KnowledgeGraph full ({self.max_nodes} nodes)")
        nid = self.n_nodes
        self.E[nid] = embedding.astype(np.float32)
        self.id_by_name[key] = nid
        self.name_by_id[nid] = name  # keep original casing for display
        self.n_nodes += 1
        return nid

    def add_edge(self, a: int, b: int):
        if a == b:
            return
        assert 0 <= a < self.n_nodes and 0 <= b < self.n_nodes
        self.adj[a, b] = True
        self.adj[b, a] = True

    def neighbours(self, node_id: int) -> list[int]:
        return np.flatnonzero(self.adj[node_id, :self.n_nodes]).tolist()

    def expand(self, anchor_ids: list[int], k_hops: int = 1) -> list[int]:
        """BFS from `anchor_ids` up to `k_hops` steps. Returns candidate node ids."""
        if not anchor_ids:
            return []
        frontier = set(int(i) for i in anchor_ids)
        seen = set(frontier)
        for _ in range(k_hops):
            new_frontier: set[int] = set()
            for node in frontier:
                for nb in self.neighbours(node):
                    if nb not in seen:
                        new_frontier.add(nb)
                        seen.add(nb)
            frontier = new_frontier
            if not frontier:
                break
        return sorted(seen)

    def live_embeddings(self) -> np.ndarray:
        """Return the used-portion embedding view: shape (n_nodes, d_model)."""
        return self.E[:self.n_nodes]

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path.with_suffix(".npz"),
                 E=self.E, adj=self.adj, n_nodes=np.int32(self.n_nodes))
        meta = {"max_nodes": self.max_nodes, "d_model": self.d_model,
                "id_by_name": self.id_by_name, "name_by_id": {str(k): v for k, v in self.name_by_id.items()}}
        path.with_suffix(".json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, path: str | Path) -> "KnowledgeGraph":
        path = Path(path)
        arr = np.load(path.with_suffix(".npz"))
        meta = json.loads(path.with_suffix(".json").read_text())
        g = cls(meta["max_nodes"], meta["d_model"])
        g.E[:] = arr["E"]
        g.adj[:] = arr["adj"]
        g.n_nodes = int(arr["n_nodes"])
        g.id_by_name = dict(meta["id_by_name"])
        g.name_by_id = {int(k): v for k, v in meta["name_by_id"].items()}
        return g
