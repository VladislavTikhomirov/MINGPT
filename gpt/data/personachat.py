"""Download + parse PersonaChat into a flat text corpus with structural markers.

Output format (per dialogue, blank line between dialogues):

    <|persona|>
    I love pizza.
    My favourite colour is blue.
    <|dialogue|>
    <|u|> hi, what do you like to do?
    <|b|> i love pizza night.
    <|u|> awesome, what colour is your kitchen?
    <|b|> blue, always blue.
    <|end|>

We use `train_self_original.txt` (one persona attached to the bot only, no
paraphrase) — the simplest slice of the dataset for our purposes.
"""
import re
import sys
import tarfile
import urllib.request
from pathlib import Path

PERSONACHAT_URL = "http://parl.ai/downloads/personachat/personachat.tgz"
CACHE_TGZ = Path.home() / ".cache" / "gptasstral" / "personachat.tgz"
SPLIT_FILES = {
    "train": "personachat/train_self_original.txt",
    "val": "personachat/valid_self_original.txt",
}
LINE_RE = re.compile(r"^(\d+)\s+(.*)$")


def _download(dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 200_000_000:
        return
    print(f"downloading PersonaChat (~215 MB) -> {dest} ...")
    urllib.request.urlretrieve(PERSONACHAT_URL, dest)
    print(f"downloaded {dest.stat().st_size:,} bytes")


def _extract_split(tgz_path: Path, member: str) -> str:
    with tarfile.open(tgz_path, "r:gz") as tf:
        f = tf.extractfile(member)
        assert f is not None, f"member {member} not in {tgz_path}"
        return f.read().decode("utf-8")


def parse_split(raw_text: str, max_dialogues: int | None = None):
    """Yield (persona: list[str], dialogue: list[(user, bot)]) tuples."""
    persona: list[str] = []
    dialogue: list[tuple[str, str]] = []
    count = 0
    for line in raw_text.splitlines():
        m = LINE_RE.match(line)
        if not m:
            continue
        n = int(m.group(1))
        rest = m.group(2)
        # New dialogue starts when the counter resets to 1
        if n == 1 and (persona or dialogue):
            yield persona, dialogue
            count += 1
            if max_dialogues is not None and count >= max_dialogues:
                return
            persona, dialogue = [], []
        if rest.startswith("your persona:"):
            persona.append(rest[len("your persona:"):].strip())
        else:
            # dialogue turn — user \t bot \t\t <candidates>
            parts = rest.split("\t")
            if len(parts) >= 2:
                dialogue.append((parts[0].strip(), parts[1].strip()))
    if persona or dialogue:
        yield persona, dialogue


def format_dialogue(persona: list[str], dialogue: list[tuple[str, str]]) -> str:
    out = ["<|persona|>"]
    for p in persona:
        p = p.rstrip(".") + "."  # ensure single trailing period
        out.append(p)
    out.append("<|dialogue|>")
    for user, bot in dialogue:
        out.append(f"<|u|> {user}")
        out.append(f"<|b|> {bot}")
    out.append("<|end|>")
    return "\n".join(out)


def build(out_path: Path, max_dialogues_per_split: dict[str, int] | None = None):
    """Fetch PersonaChat, parse, and write a plain-text corpus to `out_path`.

    If max_dialogues_per_split is provided, cap each split (train/val) at that many.
    Also writes a sibling `<out>.val.txt` for the validation split.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _download(CACHE_TGZ)

    for split, member in SPLIT_FILES.items():
        raw = _extract_split(CACHE_TGZ, member)
        cap = None if max_dialogues_per_split is None else max_dialogues_per_split.get(split)
        dialogues = list(parse_split(raw, max_dialogues=cap))

        target = out_path if split == "train" else out_path.with_suffix(f".{split}.txt")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w") as f:
            for persona, dlg in dialogues:
                if not persona or not dlg:
                    continue
                f.write(format_dialogue(persona, dlg))
                f.write("\n\n")
        print(f"[{split}] {len(dialogues):,} dialogues -> {target} ({target.stat().st_size:,} bytes)")


def _main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/personachat.txt")
    ap.add_argument("--train-cap", type=int, default=2000,
                    help="max train dialogues; ~2000 is ~1MB, plenty for a from-scratch demo")
    ap.add_argument("--val-cap", type=int, default=200)
    args = ap.parse_args()
    build(Path(args.out), {"train": args.train_cap, "val": args.val_cap})


if __name__ == "__main__":
    _main()
