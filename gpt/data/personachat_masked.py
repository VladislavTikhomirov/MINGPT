"""Preprocess PersonaChat into 'persona-masked' training examples.

For each dialogue we emit a JSONL record with:
  - input_ids: BPE-encoded token stream of *just the dialogue turns*.
    The `<|persona|>...<|dialogue|>` block is stripped from the input entirely.
  - persona_facts: list[str] of the extracted persona facts for this dialogue.

This is the corpus that trains the model to actually USE the graph pathway:
the persona is not visible via self-attention, so the only way to predict
persona-conditioned tokens correctly is to cross-attend to the graph.
"""
import argparse
import json
import re
from pathlib import Path

from gpt.memory.entity import extract_persona_facts
from gpt.tokenizer.bpe import BPETokenizer

_DIALOGUE_SPLIT = re.compile(r"<\|dialogue\|>")


def parse_and_mask(text: str, tokenizer: BPETokenizer, min_tokens: int = 32,
                    max_tokens: int = 256, min_facts: int = 1) -> list[dict]:
    records = []
    for dlg in text.strip().split("\n\n"):
        parts = _DIALOGUE_SPLIT.split(dlg, maxsplit=1)
        if len(parts) != 2:
            continue
        persona_block, dialogue_block = parts
        # extract persona-fact strings
        facts_seen: list[str] = []
        seen_norm: set[str] = set()
        for line in persona_block.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("<|"):
                continue
            for name, _, _ in extract_persona_facts(stripped):
                key = name.lower().strip()
                if key not in seen_norm:
                    seen_norm.add(key)
                    facts_seen.append(name)
        if len(facts_seen) < min_facts:
            continue

        # tokenise just the dialogue text (keep the <|dialogue|> marker at the start)
        dialogue_text = "<|dialogue|>" + dialogue_block
        input_ids = tokenizer.encode(dialogue_text)
        if len(input_ids) < min_tokens:
            continue
        if len(input_ids) > max_tokens:
            input_ids = input_ids[:max_tokens]

        records.append({"input_ids": input_ids, "persona_facts": facts_seen})
    return records


def build(train_txt: Path, val_txt: Path, tokenizer_dir: Path, out_dir: Path,
          min_tokens: int, max_tokens: int, min_facts: int):
    tokenizer = BPETokenizer.load(tokenizer_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, src in [("train", train_txt), ("val", val_txt)]:
        text = src.read_text(encoding="utf-8")
        records = parse_and_mask(text, tokenizer,
                                 min_tokens=min_tokens, max_tokens=max_tokens,
                                 min_facts=min_facts)
        target = out_dir / f"{split}.jsonl"
        with target.open("w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        avg_tok = sum(len(r["input_ids"]) for r in records) / max(1, len(records))
        avg_fac = sum(len(r["persona_facts"]) for r in records) / max(1, len(records))
        print(f"[{split}] {len(records):,} dialogues -> {target}  "
              f"(avg {avg_tok:.0f} tokens, {avg_fac:.1f} facts)")


def _main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-txt", default="data/personachat.txt")
    ap.add_argument("--val-txt", default="data/personachat.val.txt")
    ap.add_argument("--tokenizer-dir", default="data/personachat_bpe")
    ap.add_argument("--out-dir", default="data/personachat_masked")
    ap.add_argument("--min-tokens", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--min-facts", type=int, default=1)
    args = ap.parse_args()
    build(Path(args.train_txt), Path(args.val_txt), Path(args.tokenizer_dir),
          Path(args.out_dir), args.min_tokens, args.max_tokens, args.min_facts)


if __name__ == "__main__":
    _main()
