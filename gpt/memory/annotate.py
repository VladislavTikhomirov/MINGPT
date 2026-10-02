"""Insert <MEM> markers into PersonaChat text so the model learns when to
emit them at inference.

Rules (per dialogue):
  * In the `<|persona|>` block, append ` <MEM>` to the end of every persona
    line. Each persona line is a fact worth remembering.
  * In the `<|dialogue|>` block, after every casefold occurrence of any
    persona-fact object/attribute, insert ` <MEM>`.

The result is written back as a plain-text file with the same structure,
which the existing BPE tokenizer will encode (the special <MEM> token id sits
in-place because it was reserved during tokenizer training).
"""
import re
from pathlib import Path

from gpt.memory.entity import extract_mentions, extract_persona_facts

MEM = "<MEM>"

_DIALOGUE_SPLIT = re.compile(r"<\|dialogue\|>")


def _annotate_persona_block(persona_block: str) -> tuple[str, list[str]]:
    """Append <MEM> after each persona line; return (new_block, fact_names)."""
    lines = persona_block.splitlines()
    facts_seen: set[str] = set()
    out_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("<|"):
            out_lines.append(line)
            continue
        for name, _, _ in extract_persona_facts(stripped):
            facts_seen.add(name)
        out_lines.append(line.rstrip() + f" {MEM}")
    return "\n".join(out_lines), sorted(facts_seen)


def _annotate_dialogue_block(dialogue_block: str, known_names: list[str]) -> str:
    """Insert <MEM> after each mention. We rebuild the string char-by-char
    so char offsets stay coherent even after we've inserted markers."""
    if not known_names:
        return dialogue_block
    mentions = extract_mentions(dialogue_block, known_names)
    if not mentions:
        return dialogue_block
    out = []
    last = 0
    inserted_ends: set[int] = set()  # avoid double-inserting at the same end char
    for _, _, end in sorted(mentions, key=lambda t: t[2]):
        if end in inserted_ends:
            continue
        inserted_ends.add(end)
        out.append(dialogue_block[last:end])
        out.append(f" {MEM}")
        last = end
    out.append(dialogue_block[last:])
    return "".join(out)


def annotate_document(text: str) -> str:
    """Annotate an entire PersonaChat text (many blank-line-separated dialogues)."""
    dialogues = text.strip().split("\n\n")
    out: list[str] = []
    for dlg in dialogues:
        parts = _DIALOGUE_SPLIT.split(dlg, maxsplit=1)
        if len(parts) != 2:
            out.append(dlg)
            continue
        persona_block, dialogue_block = parts
        new_persona, facts = _annotate_persona_block(persona_block)
        new_dialogue = _annotate_dialogue_block("<|dialogue|>" + dialogue_block, facts)
        out.append(new_persona + "\n" + new_dialogue)
    return "\n\n".join(out)


def annotate_file(in_path: str | Path, out_path: str | Path) -> None:
    in_path = Path(in_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = in_path.read_text(encoding="utf-8")
    annotated = annotate_document(text)
    out_path.write_text(annotated, encoding="utf-8")
    n_mem = annotated.count(MEM)
    print(f"annotated {in_path} -> {out_path} ({n_mem:,} <MEM> tokens inserted)")


def _main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", default="data/personachat.txt")
    ap.add_argument("--out", default="data/personachat_mem.txt")
    ap.add_argument("--val-in", default="data/personachat.val.txt")
    ap.add_argument("--val-out", default="data/personachat_mem.val.txt")
    args = ap.parse_args()
    annotate_file(args.in_path, args.out)
    annotate_file(args.val_in, args.val_out)


if __name__ == "__main__":
    _main()
