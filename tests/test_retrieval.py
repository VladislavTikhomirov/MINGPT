import numpy as np

from gpt.memory.graph import KnowledgeGraph
from gpt.memory.retrieval import retrieve


class MockTokenizer:
    """Simple char-tokenizer for tests — one byte per token."""
    def __init__(self):
        self.id_by_name = {}
        self.n = 0

    def decode(self, ids):
        return bytes(ids).decode("utf-8", errors="replace")


def test_retrieve_empty_graph():
    tok = MockTokenizer()
    g = KnowledgeGraph(max_nodes=8, d_model=4)
    ids, emb = retrieve([104, 105], tok, g)
    assert ids == []
    assert emb.shape == (0, 4)


def test_retrieve_finds_mentioned_entities():
    tok = MockTokenizer()
    g = KnowledgeGraph(max_nodes=8, d_model=4)
    g.add_node("pizza", np.array([1, 0, 0, 0], dtype=np.float32))
    g.add_node("blue", np.array([0, 1, 0, 0], dtype=np.float32))
    g.add_node("dog", np.array([0, 0, 1, 0], dtype=np.float32))

    # Encode "I love pizza and blue" as ASCII bytes
    text = "I love pizza and blue"
    ids = list(text.encode("utf-8"))
    selected, emb = retrieve(ids, tok, g, top_k=8)
    # both pizza and blue should be selected; dog should not
    selected_names = {g.name_by_id[i] for i in selected}
    assert "pizza" in selected_names
    assert "blue" in selected_names
    assert "dog" not in selected_names
    assert emb.shape[1] == 4


def test_retrieve_topk_ranks_by_similarity():
    tok = MockTokenizer()
    g = KnowledgeGraph(max_nodes=8, d_model=4)
    # anchor
    anchor_e = np.array([1, 0, 0, 0], dtype=np.float32)
    g.add_node("pizza", anchor_e)
    # neighbours with varying similarity to anchor
    close = np.array([0.9, 0.1, 0, 0], dtype=np.float32)
    mid = np.array([0.5, 0.5, 0, 0], dtype=np.float32)
    far = np.array([0, 1, 0, 0], dtype=np.float32)
    g.add_node("cheese", close)
    g.add_node("bread", mid)
    g.add_node("chair", far)
    # connect all three as neighbours of pizza
    g.add_edge(0, 1); g.add_edge(0, 2); g.add_edge(0, 3)

    text = "I love pizza"
    ids = list(text.encode("utf-8"))
    # top_k=2 out of 4 candidates (pizza + 3 neighbours) -> anchor + closest
    selected, emb = retrieve(ids, tok, g, top_k=2)
    assert len(selected) == 2
    # pizza and cheese (highest score) should be there; chair (lowest) should not
    names = {g.name_by_id[i] for i in selected}
    assert "chair" not in names
