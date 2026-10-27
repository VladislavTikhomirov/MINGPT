"""Download + prep a TinyStories slice for base-model pre-pretraining.

TinyStories is ~500 MB uncompressed; we take only the first N million tokens
by default (configurable). The vocabulary is deliberately tiny / child-level
which overlaps nicely with PersonaChat's conversational register, so a base
model pretrained here fine-tunes cleanly onto PersonaChat.
"""
import argparse
import urllib.request
from pathlib import Path

import numpy as np

from gpt.tokenizer.bpe import BPETokenizer

# HuggingFace hosts plain-text mirrors of TinyStories; this one has no auth.
TINY_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt"
VAL_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt"
CACHE_DIR = Path.home() / ".cache" / "gptasstral"


def _download(url: str, dest: Path, max_bytes: int | None = None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"[cache] {dest} ({dest.stat().st_size:,} bytes)")
        return
    print(f"downloading {url} -> {dest}")
    if max_bytes is None:
        urllib.request.urlretrieve(url, dest)
    else:
        # streamed, truncated download so we don't blow disk on the full ~2GB
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req) as r, dest.open("wb") as f:
            remaining = max_bytes
            while remaining > 0:
                chunk = r.read(min(1 << 16, remaining))
                if not chunk:
                    break
                f.write(chunk)
                remaining -= len(chunk)
    print(f"wrote {dest.stat().st_size:,} bytes")


def prep(tokenizer_dir: Path, out_stem: Path, train_bytes: int = 100_000_000,
         val_bytes: int = 5_000_000):
    """Download, tokenise, save .train.npy / .val.npy aligned with the given tokenizer.

    Defaults: ~100 MB of train text (~25-30M tokens after BPE) and ~5 MB val.
    """
    train_txt = CACHE_DIR / "tinystories_train.txt"
    val_txt = CACHE_DIR / "tinystories_val.txt"
    _download(TINY_URL, train_txt, max_bytes=train_bytes)
    _download(VAL_URL, val_txt, max_bytes=val_bytes)

    tokenizer = BPETokenizer.load(tokenizer_dir)
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)

    for label, src in [("train", train_txt), ("val", val_txt)]:
        text = src.read_text(encoding="utf-8", errors="ignore")
        # Last partial story may be truncated — drop everything after the final <|endoftext|>
        marker = "<|endoftext|>"
        if marker in text:
            text = text[: text.rfind(marker) + len(marker)]
        print(f"[{label}] encoding {len(text):,} chars ...")
        ids = np.asarray(tokenizer.encode(text), dtype=np.int32)
        np.save(out_stem.with_suffix(f".{label}.npy"), ids)
        print(f"[{label}] {len(ids):,} tokens -> {out_stem.with_suffix(f'.{label}.npy')}")


def _main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer-dir", default="data/personachat_bpe")
    ap.add_argument("--out-stem", default="data/tinystories")
    ap.add_argument("--train-bytes", type=int, default=100_000_000)
    ap.add_argument("--val-bytes", type=int, default=5_000_000)
    args = ap.parse_args()
    prep(Path(args.tokenizer_dir), Path(args.out_stem),
         train_bytes=args.train_bytes, val_bytes=args.val_bytes)


if __name__ == "__main__":
    _main()
