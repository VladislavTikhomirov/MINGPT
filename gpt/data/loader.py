"""Tokenize a corpus once, cache as int32 .npy, sample random windows."""
from pathlib import Path

import numpy as np

from gpt.tokenizer.bpe import BPETokenizer


def prepare(corpus_path: str | Path, tokenizer: BPETokenizer,
            out_path: str | Path, val_split: float = 0.05):
    """Tokenize corpus and save train/val int32 arrays next to `out_path`."""
    corpus_path = Path(corpus_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = corpus_path.read_text(encoding="utf-8")
    ids = np.asarray(tokenizer.encode(text), dtype=np.int32)
    n_val = int(len(ids) * val_split)
    train = ids[:-n_val] if n_val > 0 else ids
    val = ids[-n_val:] if n_val > 0 else ids[:0]
    np.save(out_path.with_suffix(".train.npy"), train)
    np.save(out_path.with_suffix(".val.npy"), val)
    print(f"tokens: train={len(train)}, val={len(val)}")
    return train, val


def prepare_split(train_path: str | Path, val_path: str | Path,
                  tokenizer: BPETokenizer, out_path: str | Path):
    """Tokenize an already-split corpus (separate train + val files)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    train_text = Path(train_path).read_text(encoding="utf-8")
    val_text = Path(val_path).read_text(encoding="utf-8")
    train = np.asarray(tokenizer.encode(train_text), dtype=np.int32)
    val = np.asarray(tokenizer.encode(val_text), dtype=np.int32)
    np.save(out_path.with_suffix(".train.npy"), train)
    np.save(out_path.with_suffix(".val.npy"), val)
    print(f"tokens: train={len(train):,}, val={len(val):,}")
    return train, val


class BatchLoader:
    def __init__(self, arr_path_stem: str | Path, ctx: int, batch_size: int, seed: int = 0):
        stem = Path(arr_path_stem)
        self.train = np.load(stem.with_suffix(".train.npy"))
        self.val = np.load(stem.with_suffix(".val.npy"))
        self.ctx = ctx
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)

    def get_batch(self, split: str):
        data = self.train if split == "train" else self.val
        assert len(data) > self.ctx + 1, f"{split} data too small for ctx={self.ctx}"
        starts = self.rng.integers(0, len(data) - self.ctx - 1, size=self.batch_size)
        x = np.stack([data[s : s + self.ctx] for s in starts]).astype(np.int64)
        y = np.stack([data[s + 1 : s + 1 + self.ctx] for s in starts]).astype(np.int64)
        return x, y
