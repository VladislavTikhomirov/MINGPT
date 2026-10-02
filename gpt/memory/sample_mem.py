"""Memory-aware generation.

Wraps the base sampler with two changes:
  1. On every forward, retrieve a K-node context from the graph via
     `retrieval.retrieve` and feed it into `mem_gpt_forward`.
  2. When the model *emits* the <MEM> token id, look back at the recent
     tokens, extract the rightmost entity name, and either add it to the
     graph (with embedding = mean(wte[name-tokens])) or link it via a
     co-occurrence edge to the previous most-recent entity in this
     generation.
"""
import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np

from gpt.config import GPTConfig
from gpt.memory.entity import extract_mentions, extract_persona_facts
from gpt.memory.graph import KnowledgeGraph
from gpt.memory.mem_gpt import mem_gpt_forward
from gpt.memory.retrieval import retrieve
from gpt.nn.ops import softmax
from gpt.tokenizer.bpe import BPETokenizer

WRITE_LOOKBACK = 32  # tokens


def _sample(logit, temperature: float, top_k: int | None, rng):
    logit = logit / max(temperature, 1e-8)
    if top_k is not None and top_k < logit.shape[0]:
        kth = np.partition(logit, -top_k)[-top_k]
        logit = np.where(logit < kth, -np.inf, logit)
    probs = softmax(logit)
    return int(rng.choice(len(probs), p=probs))


def _write_on_mem(ids: list[int], tokenizer: BPETokenizer, graph: KnowledgeGraph,
                  wte: np.ndarray, last_entity_id: int | None) -> int | None:
    """Extract entity from the recent window, add-or-link. Returns the id of
    the freshly-registered entity (or the id of the pre-existing match)."""
    window = ids[-WRITE_LOOKBACK:]
    text = tokenizer.decode(window)
    # Prefer persona-style extraction first; fall back to any known name mention.
    facts = extract_persona_facts(text)
    if not facts:
        return last_entity_id  # nothing to write

    # Take the rightmost extracted name
    name, _, _ = facts[-1]
    if graph.has(name):
        nid = graph.id_of(name)
    else:
        tok_ids = tokenizer.encode(name)
        if not tok_ids:
            return last_entity_id
        emb = wte[tok_ids].mean(axis=0).astype(np.float32)
        try:
            nid = graph.add_node(name, emb)
        except RuntimeError:
            # graph full; give up on this write
            return last_entity_id

    if last_entity_id is not None and last_entity_id != nid:
        graph.add_edge(last_entity_id, nid)
    return nid


def generate_with_memory(params, cfg: GPTConfig, tokenizer: BPETokenizer,
                          graph: KnowledgeGraph, prompt: str, n_new: int,
                          temperature: float = 0.9, top_k: int = 40,
                          k_context: int = 8, rng: np.random.Generator | None = None,
                          verbose: bool = False):
    if rng is None:
        rng = np.random.default_rng()
    mem_id = tokenizer.special_to_id.get("<MEM>")
    end_id = tokenizer.special_to_id.get("<|end|>")

    ids = tokenizer.encode(prompt) if prompt else [0]
    last_entity_id: int | None = None
    writes: list[tuple[int, str]] = []  # (step, name)

    for step in range(n_new):
        ctx_ids = ids[-cfg.ctx:]
        # Retrieve graph context using the recent tokens
        _, context = retrieve(ctx_ids, tokenizer, graph, top_k=k_context)
        x = np.asarray(ctx_ids, dtype=np.int64)[None]
        logits, _, _ = mem_gpt_forward(x, params, cfg,
                                        graph_context=context if len(context) > 0 else None)
        next_id = _sample(logits[0, -1], temperature, top_k, rng)
        ids.append(next_id)

        if next_id == mem_id:
            last_entity_id = _write_on_mem(ids, tokenizer, graph, params["wte"], last_entity_id)
            if verbose and last_entity_id is not None:
                writes.append((step, graph.name_by_id[last_entity_id]))

        if end_id is not None and next_id == end_id:
            break

    return ids, writes


def _main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", help=".npz checkpoint from train_mem")
    ap.add_argument("--config", default=None,
                    help="config.json path (defaults to <ckpt-dir>/config.json)")
    ap.add_argument("--graph", default=None,
                    help="graph_XXXXXX file stem (defaults to graph_init in the ckpt dir)")
    ap.add_argument("--tokenizer", default="data/personachat_bpe")
    ap.add_argument("--prompt", default="<|persona|>\ni love pizza. <MEM>\ni have a dog named rex. <MEM>\n<|dialogue|>\n<|u|> hello, what do you like?\n<|b|>")
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--k-context", type=int, default=8)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    ckpt = Path(args.checkpoint)
    cfg_path = Path(args.config) if args.config else ckpt.parent / "config.json"
    cfg = GPTConfig(**json.loads(cfg_path.read_text()))

    params = {k: v for k, v in np.load(ckpt).items()}
    tokenizer = BPETokenizer.load(args.tokenizer)

    if args.graph is None:
        graph_stem = ckpt.parent / "graph_init"
    else:
        graph_stem = Path(args.graph)
    graph = KnowledgeGraph.load(graph_stem)
    print(f"loaded graph: {graph.n_nodes:,} nodes")

    rng = np.random.default_rng(args.seed) if args.seed is not None else np.random.default_rng()
    ids, writes = generate_with_memory(params, cfg, tokenizer, graph,
                                        args.prompt, args.tokens,
                                        temperature=args.temperature, top_k=args.top_k,
                                        k_context=args.k_context, rng=rng, verbose=True)
    print("=" * 60)
    print(tokenizer.decode(ids))
    print("=" * 60)
    print(f"\ngraph writes during generation: {len(writes)}")
    for step, name in writes:
        print(f"  step {step}: '{name}'")


if __name__ == "__main__":
    _main()
