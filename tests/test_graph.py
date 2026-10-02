import numpy as np

from gpt.memory.entity import extract_mentions, extract_persona_facts
from gpt.memory.graph import KnowledgeGraph


def test_graph_add_and_lookup():
    g = KnowledgeGraph(max_nodes=8, d_model=4)
    rng = np.random.default_rng(0)
    a = g.add_node("Pizza", rng.standard_normal(4))
    b = g.add_node("Blue", rng.standard_normal(4))
    assert a == 0 and b == 1
    assert g.n_nodes == 2
    # case-insensitive lookup
    assert g.id_of("pizza") == a
    assert g.id_of("PIZZA") == a
    assert g.id_of("unknown") is None
    # re-adding same name returns existing id
    a2 = g.add_node("pizza", rng.standard_normal(4))
    assert a2 == a
    assert g.n_nodes == 2


def test_graph_edges_and_expand():
    g = KnowledgeGraph(max_nodes=8, d_model=4)
    e = np.zeros(4, dtype=np.float32)
    for name in ["a", "b", "c", "d", "e"]:
        g.add_node(name, e)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(3, 4)
    assert set(g.neighbours(0)) == {1}
    assert set(g.neighbours(1)) == {0, 2}
    # 1-hop from 0 -> {0, 1}
    assert set(g.expand([0], k_hops=1)) == {0, 1}
    # 2-hop from 0 -> {0, 1, 2}
    assert set(g.expand([0], k_hops=2)) == {0, 1, 2}
    # disjoint component doesn't get pulled in
    assert 3 not in g.expand([0], k_hops=5)


def test_graph_save_load(tmp_path):
    g = KnowledgeGraph(max_nodes=8, d_model=4)
    rng = np.random.default_rng(1)
    g.add_node("Alice", rng.standard_normal(4))
    g.add_node("Bob", rng.standard_normal(4))
    g.add_edge(0, 1)
    p = tmp_path / "g"
    g.save(p)
    g2 = KnowledgeGraph.load(p)
    assert g2.n_nodes == g.n_nodes
    assert g2.id_of("alice") == 0
    assert g2.id_of("bob") == 1
    assert g2.neighbours(0) == [1]
    assert np.allclose(g2.E[:2], g.E[:2])


def test_extract_persona_facts_finds_objects():
    text = "I love pizza.\nMy brother is a firefighter.\nMy favorite color is blue.\nI have four sisters.\n"
    facts = extract_persona_facts(text)
    names = {name for name, _, _ in facts}
    assert "pizza" in names
    assert "brother" in names
    assert "firefighter" in names
    assert "favorite color" in names or "color" in names
    assert "blue" in names
    assert "four sisters" in names or "sisters" in names


def test_extract_mentions_matches_case_insensitively():
    known = ["pizza", "blue", "brother"]
    text = "I love PIZZA at my Brother's house. Blue is nice."
    hits = extract_mentions(text, known)
    matched = {name for name, _, _ in hits}
    assert matched == {"pizza", "brother", "blue"}
