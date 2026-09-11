"""Byte-level BPE, from scratch. No external libraries beyond Python stdlib."""
import json
import re
from collections import Counter
from pathlib import Path

# Split into runs of whitespace and non-whitespace so merges never cross word boundaries.
_PRETOK = re.compile(r"\s+|\S+")


def _pretokenize(text: str) -> list[bytes]:
    return [tok.encode("utf-8") for tok in _PRETOK.findall(text)]


def _get_pair_counts(word_counts: dict) -> Counter:
    pair_counts: Counter = Counter()
    for word, cnt in word_counts.items():
        for i in range(len(word) - 1):
            pair_counts[(word[i], word[i + 1])] += cnt
    return pair_counts


def _merge_word(word: tuple, pair: tuple, new_id: int) -> tuple:
    """Left-to-right replace all occurrences of `pair` in `word` with `new_id`."""
    out = []
    i = 0
    a, b = pair
    n = len(word)
    while i < n:
        if i < n - 1 and word[i] == a and word[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


def train(text: str, vocab_size: int) -> tuple[dict[int, bytes], list[tuple[int, int]]]:
    """Learn BPE merges until vocab reaches `vocab_size` (must be >= 256)."""
    assert vocab_size >= 256
    words = _pretokenize(text)
    word_counts: Counter = Counter(tuple(w) for w in words)

    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    merges: list[tuple[int, int]] = []
    next_id = 256

    while next_id < vocab_size:
        pair_counts = _get_pair_counts(word_counts)
        if not pair_counts:
            break
        best_pair, best_count = max(pair_counts.items(), key=lambda kv: kv[1])
        if best_count < 2:
            break
        new_word_counts: dict[tuple, int] = {}
        for w, cnt in word_counts.items():
            new_w = _merge_word(w, best_pair, next_id)
            new_word_counts[new_w] = new_word_counts.get(new_w, 0) + cnt
        word_counts = new_word_counts
        vocab[next_id] = vocab[best_pair[0]] + vocab[best_pair[1]]
        merges.append(best_pair)
        next_id += 1
    return vocab, merges


class BPETokenizer:
    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[int, int]]):
        self.vocab = vocab
        self.merges = merges
        self.merge_rank = {pair: i for i, pair in enumerate(merges)}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for word_bytes in _pretokenize(text):
            seq = list(word_bytes)
            while len(seq) >= 2:
                best_i = -1
                best_rank = len(self.merges)
                for i in range(len(seq) - 1):
                    r = self.merge_rank.get((seq[i], seq[i + 1]))
                    if r is not None and r < best_rank:
                        best_rank = r
                        best_i = i
                if best_i < 0:
                    break
                seq = seq[:best_i] + [256 + best_rank] + seq[best_i + 2:]
            ids.extend(seq)
        return ids

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, dir_: str | Path):
        dir_ = Path(dir_)
        dir_.mkdir(parents=True, exist_ok=True)
        # vocab as {id: base64-ish latin-1 string}; keep raw-bytes safe by hex-encoding
        vocab_out = {str(i): b.hex() for i, b in self.vocab.items()}
        (dir_ / "vocab.json").write_text(json.dumps(vocab_out))
        with (dir_ / "merges.txt").open("w") as f:
            for a, b in self.merges:
                f.write(f"{a} {b}\n")

    @classmethod
    def load(cls, dir_: str | Path) -> "BPETokenizer":
        dir_ = Path(dir_)
        vocab_raw = json.loads((dir_ / "vocab.json").read_text())
        vocab = {int(k): bytes.fromhex(v) for k, v in vocab_raw.items()}
        merges: list[tuple[int, int]] = []
        for line in (dir_ / "merges.txt").read_text().splitlines():
            a, b = line.split()
            merges.append((int(a), int(b)))
        return cls(vocab, merges)
