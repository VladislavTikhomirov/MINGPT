"""Persona-consistency evaluation.

For each held-out dialogue:
  1. Populate the graph from the persona block (or use a pre-built graph).
  2. Feed the first user turn(s) to the memory model; sample a bot reply.
  3. Score consistency = lexical overlap between the reply and the persona
     facts. Compare to a baseline model (same weights, empty graph).

The absolute numbers are noisy (small model, weak reply generator), but the
*difference* memory-vs-baseline gives a first signal that the graph pathway
influences generation.
"""
import argparse
import json
import re
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np

from gpt.config import GPTConfig
from gpt.memory.build_graph import build_from_personachat
from gpt.memory.graph import KnowledgeGraph
from gpt.memory.mem_gpt import mem_gpt_forward
from gpt.memory.retrieval import retrieve
from gpt.nn.ops import softmax
from gpt.tokenizer.bpe import BPETokenizer

WORD_RE = re.compile(r"[a-z']+")
STOPWORDS = {"i", "a", "an", "the", "my", "me", "you", "your", "is", "am", "are",
             "was", "were", "to", "of", "and", "or", "in", "on", "for", "with"}


def _tokens(text: str) -> set[str]:
    return {w for w in WORD_RE.findall(text.lower()) if w not in STOPWORDS and len(w) > 2}


def _generate(params, cfg, tokenizer, graph, prompt, n_new, temperature, top_k,
              k_context, rng, use_memory: bool):
    ids = tokenizer.encode(prompt)
    end_id = tokenizer.special_to_id.get("<|end|>")
    for _ in range(n_new):
        ctx_ids = ids[-cfg.ctx:]
        if use_memory and graph.n_nodes > 0:
            _, context = retrieve(ctx_ids, tokenizer, graph, top_k=k_context)
            ctx_arg = context if len(context) > 0 else None
        else:
            ctx_arg = None
        x = np.asarray(ctx_ids, dtype=np.int64)[None]
        logits, _, _ = mem_gpt_forward(x, params, cfg, graph_context=ctx_arg)
        logit = logits[0, -1] / max(temperature, 1e-8)
        if top_k is not None and top_k < logit.shape[0]:
            kth = np.partition(logit, -top_k)[-top_k]
            logit = np.where(logit < kth, -np.inf, logit)
        probs = softmax(logit)
        nxt = int(rng.choice(len(probs), p=probs))
        ids.append(nxt)
        if end_id is not None and nxt == end_id:
            break
    return ids


def _parse_val_dialogues(val_path: Path, max_dialogues: int):
    text = val_path.read_text(encoding="utf-8")
    dialogues = []
    for dlg in text.strip().split("\n\n"):
        if "<|dialogue|>" not in dlg:
            continue
        persona_block, dialogue_block = dlg.split("<|dialogue|>", 1)
        persona_lines = [l.strip() for l in persona_block.replace("<|persona|>", "").splitlines() if l.strip()]
        turns = re.findall(r"<\|u\|>\s*(.*?)\s*<\|b\|>", dialogue_block, flags=re.DOTALL)
        if not persona_lines or not turns:
            continue
        dialogues.append({"persona": persona_lines, "first_user": turns[0]})
        if len(dialogues) >= max_dialogues:
            break
    return dialogues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--config", default=None)
    ap.add_argument("--tokenizer", default="data/personachat_bpe")
    ap.add_argument("--graph", default=None,
                    help="graph stem. If omitted, we build a graph from --persona-corpus")
    ap.add_argument("--persona-corpus", default="data/personachat.txt")
    ap.add_argument("--val-file", default="data/personachat.val.txt")
    ap.add_argument("--n-dialogues", type=int, default=20)
    ap.add_argument("--tokens", type=int, default=50)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--k-context", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    ckpt = Path(args.checkpoint)
    cfg = GPTConfig(**json.loads(Path(args.config or ckpt.parent / "config.json").read_text()))
    params = {k: v for k, v in np.load(ckpt).items()}
    tokenizer = BPETokenizer.load(args.tokenizer)

    if args.graph:
        graph = KnowledgeGraph.load(args.graph)
    else:
        graph = build_from_personachat(args.persona_corpus, tokenizer, params["wte"])
    print(f"graph: {graph.n_nodes:,} nodes")

    dialogues = _parse_val_dialogues(Path(args.val_file), args.n_dialogues)
    print(f"eval dialogues: {len(dialogues)}")

    rng = np.random.default_rng(args.seed)
    mem_hits, base_hits = [], []
    for i, d in enumerate(dialogues):
        persona_tokens = set().union(*[_tokens(p) for p in d["persona"]])
        prompt = ("<|persona|>\n" + "\n".join(f"{p} <MEM>" for p in d["persona"]) +
                  f"\n<|dialogue|>\n<|u|> {d['first_user']}\n<|b|>")

        rng_mem = np.random.default_rng(args.seed + i * 2)
        rng_base = np.random.default_rng(args.seed + i * 2 + 1)

        ids_mem = _generate(params, cfg, tokenizer, graph, prompt, args.tokens,
                             args.temperature, args.top_k, args.k_context, rng_mem, use_memory=True)
        ids_base = _generate(params, cfg, tokenizer, graph, prompt, args.tokens,
                              args.temperature, args.top_k, args.k_context, rng_base, use_memory=False)
        reply_mem = tokenizer.decode(ids_mem[len(tokenizer.encode(prompt)):])
        reply_base = tokenizer.decode(ids_base[len(tokenizer.encode(prompt)):])

        mem_hits.append(len(persona_tokens & _tokens(reply_mem)))
        base_hits.append(len(persona_tokens & _tokens(reply_base)))

        if i < 5:
            print(f"\n--- {i} ---")
            print("persona:", "; ".join(d["persona"]))
            print("first_user:", d["first_user"])
            print(f"mem reply:  {reply_mem[:200]}  (overlap={mem_hits[-1]})")
            print(f"base reply: {reply_base[:200]}  (overlap={base_hits[-1]})")

    mem_mean = float(np.mean(mem_hits))
    base_mean = float(np.mean(base_hits))
    print("\n" + "=" * 40)
    print(f"mem  mean overlap: {mem_mean:.2f}")
    print(f"base mean overlap: {base_mean:.2f}")
    print(f"lift: {mem_mean - base_mean:+.2f} tokens per reply")


if __name__ == "__main__":
    main()
