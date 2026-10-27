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


def permute_persona(persona: list[str], rng) -> list[str]:
    """Return a shuffled copy of the persona lines (for data augmentation)."""
    idx = list(range(len(persona)))
    rng.shuffle(idx)
    return [persona[i] for i in idx]


def build(out_path: Path, max_dialogues_per_split: dict[str, int] | None = None,
          persona_augment: int = 1, seed: int = 0):
    """Fetch PersonaChat, parse, and write a plain-text corpus to `out_path`.

    persona_augment >= 1 emits that many copies of each dialogue, each with a
    different random persona-line permutation (the original ordering is always
    emitted first; additional copies are shuffled). This is a cheap, loader-free
    way to multiply effective training examples.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _download(CACHE_TGZ)

    for split, member in SPLIT_FILES.items():
        raw = _extract_split(CACHE_TGZ, member)
        cap = None if max_dialogues_per_split is None else max_dialogues_per_split.get(split)
        dialogues = list(parse_split(raw, max_dialogues=cap))

        target = out_path if split == "train" else out_path.with_suffix(f".{split}.txt")
        target.parent.mkdir(parents=True, exist_ok=True)
        # Only augment the train split; keep val canonical for a stable eval signal.
        n_copies = persona_augment if split == "train" else 1
        n_written = 0
        with target.open("w") as f:
            for persona, dlg in dialogues:
                if not persona or not dlg:
                    continue
                for copy_i in range(n_copies):
                    p = persona if copy_i == 0 else permute_persona(persona, rng)
                    f.write(format_dialogue(p, dlg))
                    f.write("\n\n")
                    n_written += 1
        print(f"[{split}] {len(dialogues):,} source dialogues -> {n_written:,} written "
              f"({target}, {target.stat().st_size:,} bytes)")


def _main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/personachat.txt")
    ap.add_argument("--train-cap", type=int, default=100_000,
                    help="max train dialogues (full dataset is ~65k; this ceiling just means 'all').")
    ap.add_argument("--val-cap", type=int, default=100_000)
    ap.add_argument("--persona-augment", type=int, default=1,
                    help="emit N persona-permuted copies of each train dialogue (default 1=none).")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    build(Path(args.out), {"train": args.train_cap, "val": args.val_cap},
          persona_augment=args.persona_augment, seed=args.seed)


if __name__ == "__main__":
    _main()
