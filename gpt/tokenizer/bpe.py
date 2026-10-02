"""Byte-level BPE, from scratch. No external libraries beyond Python stdlib.

Supports *reserved special tokens* that are never split or merged. Special
tokens get ids at the top of the vocab range:

    ids 0..255                           -> raw bytes
    ids 256..(256 + n_merges - 1)        -> BPE merges
    ids (vocab_size - n_specials)..(vocab_size - 1)  -> special tokens

At encode time, text is first sliced on special-token boundaries; each
non-special segment is then BPE-encoded normally.
"""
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


def _make_special_re(special_tokens: list[str] | None) -> re.Pattern | None:
    if not special_tokens:
        return None
    # Longest first so <|persona|> wins over <|
    escaped = sorted(map(re.escape, special_tokens), key=len, reverse=True)
    return re.compile("|".join(escaped))


def train(text: str, vocab_size: int,
          special_tokens: list[str] | None = None
          ) -> tuple[dict[int, bytes], list[tuple[int, int]]]:
    """Learn BPE merges until vocab reaches `vocab_size` (>= 256).

    `special_tokens`, if given, are excised from the training corpus before BPE
    training so they never participate in a merge. Their ids are assigned at the
    *end* of the vocab range by the tokenizer; this function only returns the
    (vocab, merges) for the BPE part.
    """
    assert vocab_size >= 256
    n_special = len(special_tokens) if special_tokens else 0
    bpe_vocab_size = vocab_size - n_special
    assert bpe_vocab_size >= 256, "vocab_size too small for the number of special tokens"

    special_re = _make_special_re(special_tokens)
    if special_re is None:
        segments = [text]
    else:
        segments = special_re.split(text)

    words: list[bytes] = []
    for seg in segments:
        words.extend(_pretokenize(seg))
    word_counts: Counter = Counter(tuple(w) for w in words)

    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    merges: list[tuple[int, int]] = []
    next_id = 256

    while next_id < bpe_vocab_size:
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
    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[int, int]],
                 special_tokens: list[str] | None = None):
        self.vocab = dict(vocab)
        self.merges = merges
        self.merge_rank = {pair: i for i, pair in enumerate(merges)}

        # Assign special ids at the top of the range.
        specials = list(special_tokens or [])
        base_size = len(vocab)  # = 256 + n_merges
        self.special_to_id: dict[str, int] = {}
        self.id_to_special: dict[int, str] = {}
        for i, tok in enumerate(specials):
            new_id = base_size + i
            self.special_to_id[tok] = new_id
            self.id_to_special[new_id] = tok
            # Store the raw utf-8 bytes so decode can round-trip via bytes-join too.
            self.vocab[new_id] = tok.encode("utf-8")
        self.special_re = _make_special_re(specials)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def _encode_bpe(self, text: str) -> list[int]:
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

    def encode(self, text: str) -> list[int]:
        if self.special_re is None:
            return self._encode_bpe(text)
        out: list[int] = []
        pos = 0
        for m in self.special_re.finditer(text):
            if m.start() > pos:
                out.extend(self._encode_bpe(text[pos:m.start()]))
            out.append(self.special_to_id[m.group(0)])
            pos = m.end()
        if pos < len(text):
            out.extend(self._encode_bpe(text[pos:]))
        return out

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, dir_: str | Path):
        dir_ = Path(dir_)
        dir_.mkdir(parents=True, exist_ok=True)
        # Only save the BPE part of vocab (0..base_size-1); specials are reconstructed
        # from special_tokens.json.
        n_special = len(self.special_to_id)
        base_size = len(self.vocab) - n_special
        vocab_out = {str(i): self.vocab[i].hex() for i in range(base_size)}
        (dir_ / "vocab.json").write_text(json.dumps(vocab_out))
        with (dir_ / "merges.txt").open("w") as f:
            for a, b in self.merges:
                f.write(f"{a} {b}\n")
        # Preserve special-token order (id order).
        specials = [self.id_to_special[base_size + i] for i in range(n_special)]
        (dir_ / "special_tokens.json").write_text(json.dumps(specials))

    @classmethod
    def load(cls, dir_: str | Path) -> "BPETokenizer":
        dir_ = Path(dir_)
        vocab_raw = json.loads((dir_ / "vocab.json").read_text())
        vocab = {int(k): bytes.fromhex(v) for k, v in vocab_raw.items()}
        merges: list[tuple[int, int]] = []
        for line in (dir_ / "merges.txt").read_text().splitlines():
            a, b = line.split()
            merges.append((int(a), int(b)))
        specials_path = dir_ / "special_tokens.json"
        specials = json.loads(specials_path.read_text()) if specials_path.exists() else []
        return cls(vocab, merges, special_tokens=specials)
