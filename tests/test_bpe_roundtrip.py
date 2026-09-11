from gpt.tokenizer.bpe import BPETokenizer, train


def test_roundtrip_ascii():
    text = (
        "To be, or not to be, that is the question:\n"
        "Whether 'tis nobler in the mind to suffer\n"
        "The slings and arrows of outrageous fortune,\n"
    ) * 4
    vocab, merges = train(text, vocab_size=400)
    tok = BPETokenizer(vocab, merges)
    for probe in [
        "To be, or not to be",
        "the mind to suffer",
        "",
        "\n\n",
        "unseen but ascii-only phrase",
    ]:
        assert tok.decode(tok.encode(probe)) == probe


def test_roundtrip_unicode():
    text = "café résumé naïve façade" * 20
    vocab, merges = train(text, vocab_size=350)
    tok = BPETokenizer(vocab, merges)
    for probe in ["café", "résumé naïve", "façade"]:
        assert tok.decode(tok.encode(probe)) == probe


def test_vocab_growth():
    text = ("the quick brown fox jumps over the lazy dog. " * 50 +
            "the mind to suffer the slings and arrows " * 50)
    vocab, merges = train(text, vocab_size=350)
    # Should merge at least some pairs, up to the target vocab size.
    assert 260 < len(vocab) <= 350
    assert len(merges) == len(vocab) - 256

    # BPE terminates early if the corpus runs out of pairs.
    small = "abcabcabc " * 20
    v2, _ = train(small, vocab_size=500)
    assert len(v2) < 500


def test_save_load(tmp_path):
    text = "hello world " * 50
    vocab, merges = train(text, 300)
    tok = BPETokenizer(vocab, merges)
    tok.save(tmp_path)
    loaded = BPETokenizer.load(tmp_path)
    ids_a = tok.encode("hello there world")
    ids_b = loaded.encode("hello there world")
    assert ids_a == ids_b
    assert loaded.decode(ids_b) == "hello there world"
