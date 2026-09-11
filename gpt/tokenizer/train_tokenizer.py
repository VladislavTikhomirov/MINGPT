"""CLI: train a BPE tokenizer on a text file.

Usage: python -m gpt.tokenizer.train_tokenizer <corpus.txt> <out_dir> [vocab_size]
"""
import sys
from pathlib import Path

from gpt.tokenizer.bpe import BPETokenizer, train


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    corpus_path = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    vocab_size = int(sys.argv[3]) if len(sys.argv) > 3 else 1024

    text = corpus_path.read_text(encoding="utf-8")
    print(f"corpus: {corpus_path} ({len(text)} chars)")
    print(f"training BPE to vocab_size={vocab_size} ...")
    vocab, merges = train(text, vocab_size)
    tok = BPETokenizer(vocab, merges)
    tok.save(out_dir)
    print(f"saved {len(vocab)} tokens, {len(merges)} merges to {out_dir}")

    sample = text[:200]
    ids = tok.encode(sample)
    print(f"sample: {sample!r}")
    print(f"encoded ({len(ids)} tokens): {ids[:40]} ...")
    round_trip = tok.decode(ids)
    print(f"round-trip ok: {round_trip == sample}")


if __name__ == "__main__":
    main()
