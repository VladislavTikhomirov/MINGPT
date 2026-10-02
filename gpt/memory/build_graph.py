"""Build an initial KnowledgeGraph offline from PersonaChat persona blocks.

Each unique persona fact becomes a node; node embedding = mean of the token
embeddings for the fact's name. Co-occurring facts (same persona block) are
edged together.
"""
import re
from pathlib import Path

import numpy as np

from gpt.memory.entity import extract_persona_facts
from gpt.memory.graph import KnowledgeGraph
from gpt.tokenizer.bpe import BPETokenizer


def build_from_personachat(txt_path: str | Path, tokenizer: BPETokenizer,
                            wte: np.ndarray, max_nodes: int = 4096
                            ) -> KnowledgeGraph:
    """Scan the corpus, add every persona-fact object as a node, wire up
    intra-block co-occurrence edges."""
    text = Path(txt_path).read_text(encoding="utf-8")
    d_model = wte.shape[1]
    g = KnowledgeGraph(max_nodes=max_nodes, d_model=d_model)

    dialogues = text.strip().split("\n\n")
    for dlg in dialogues:
        # persona block is the text between <|persona|> and <|dialogue|>
        parts = re.split(r"<\|dialogue\|>", dlg, maxsplit=1)
        if not parts:
            continue
        persona_block = parts[0].replace("<|persona|>", "").strip()
        if not persona_block:
            continue
        facts = extract_persona_facts(persona_block)
        node_ids: list[int] = []
        for name, _, _ in facts:
            if g.has(name):
                node_ids.append(g.id_of(name))
                continue
            # Init embedding = mean of token embeddings for this name's tokens
            tok_ids = tokenizer.encode(name)
            if not tok_ids:
                continue
            emb = wte[tok_ids].mean(axis=0).astype(np.float32)
            if g.n_nodes >= max_nodes:
                break
            nid = g.add_node(name, emb)
            node_ids.append(nid)
        # co-occurrence edges within this persona
        for i in range(len(node_ids)):
            for j in range(i + 1, len(node_ids)):
                g.add_edge(node_ids[i], node_ids[j])
    return g
