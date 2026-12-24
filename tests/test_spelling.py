import collections

from data_pipeline.spelling import Speller


def _speller():
    counts = collections.Counter({"ꯍꯥꯏ": 500, "ꯉꯝꯍꯜꯂꯤ": 300, "ꯑꯗꯣꯝꯒꯤ": 200, "ꯑꯩꯈꯣꯏ": 400, "ꯃꯍꯥꯛꯅ": 900,
                                  "ꯀꯔꯤ": 800, "ꯑꯃ": 900, "ꯂꯩꯃꯥꯏ": 50, "ꯂꯩꯃꯥꯌ": 1,
                                  "ꯃꯈꯣꯏꯒꯤ": 3441, "ꯃꯈꯣꯌꯒꯤ": 39, "ꯑꯍꯥꯟꯕ": 400, "ꯑꯍꯥꯅꯕ": 30,
                                  "ꯅꯥꯔꯥꯌꯟ": 38, "ꯅꯥꯔꯥꯌꯅ": 5})
    return Speller(counts)


def test_fixes_full_consonants_and_yang():
    sp = _speller()
    assert sp.fix_word("ꯍꯥꯌ") == "ꯍꯥꯏ"          # ꯌ for ꯏ
    assert sp.fix_word("ꯉꯃꯍꯜꯂꯤ") == "ꯉꯝꯍꯜꯂꯤ"    # ꯃ for ꯝ before a consonant
    assert sp.fix_word("ꯑꯗꯣꯃꯒꯤ") == "ꯑꯗꯣꯝꯒꯤ"
    assert sp.fix_word("ꯑꯩꯈꯣꯌ") == "ꯑꯩꯈꯣꯏ"
    assert sp.fix_word("ꯂꯩꯃꯥꯌ") == "ꯂꯩꯃꯥꯏ"       # seen once: still rare
    assert sp.fix_word("ꯃꯈꯣꯌꯒꯤ") == "ꯃꯈꯣꯏꯒꯤ"    # in clean text too, but 88 times rarer
    assert sp.fix_word("ꯑꯩꯈꯣꯌꯅꯥ") == "ꯑꯩꯈꯣꯏꯅꯥ"   # by its stem: clean text has ꯑꯩꯈꯣꯏ, not ꯑꯩꯈꯣꯏꯅꯥ
    assert sp.fix_word("ꯅꯥꯔꯥꯌꯅ") is None           # a loanword: clean text writes ꯅꯥꯔꯥꯌꯟ


def test_leaves_correct_words_alone():
    sp = _speller()
    for w in ("ꯃꯍꯥꯛꯅ", "ꯀꯔꯤ", "ꯑꯃ", "ꯍꯥꯏ", "ꯑꯅꯧꯕ"):   # common, or no common word to turn into
        assert sp.fix_word(w) is None
    assert sp.fix_word("ꯀꯔꯤ") is None                 # ꯀ before a vowel sign is never final
    assert sp.fix_word("ꯑꯍꯥꯅꯕ") is None               # only 13 times rarer: left alone


def test_fix_text_and_errors():
    sp = _speller()
    text, n = sp.fix_text("ꯑꯩꯈꯣꯌ ꯍꯥꯌ ꯍꯥꯌꯔꯤ, ꯃꯍꯥꯛꯅ ꯉꯃꯍꯜꯂꯤ꯫ Hello")
    assert text == "ꯑꯩꯈꯣꯏ ꯍꯥꯏ ꯍꯥꯌꯔꯤ, ꯃꯍꯥꯛꯅ ꯉꯝꯍꯜꯂꯤ꯫ Hello" and n == 3
    words, errs = sp.errors(["ꯑꯩꯈꯣꯌ ꯃꯍꯥꯛꯅ", "ꯀꯔꯤ"])
    assert words == 3 and errs == [("ꯑꯩꯈꯣꯌ", "ꯑꯩꯈꯣꯏ")]


class _Tok:
    """A stand-in for tokenizers.Tokenizer that splits text greedily into the longest vocabulary entries."""
    def __init__(self, vocab):
        self.vocab = vocab

    def get_vocab_size(self):
        return len(self.vocab)

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids)

    def encode_batch(self, texts, add_special_tokens=False):
        out = []
        for t in texts:
            ids, offsets, i = [], [], 0
            while i < len(t):
                piece = max((v for v in self.vocab if t.startswith(v, i)), key=len)
                ids.append(self.vocab.index(piece))
                offsets.append((i, i + len(piece)))
                i += len(piece)
            out.append(type("Encoding", (), {"ids": ids, "offsets": offsets})())
        return out


def test_misspelt_tokens():
    import collections
    from data_pipeline.spelling import misspelt_tokens
    sp = _speller()
    letters = sorted(set("".join(sp.counts)) | {" "})
    vocab = letters + [" ꯍꯥꯏ", " ꯍꯥꯌ", " ꯃꯈꯣꯌꯒꯤ", " ꯃꯈꯣꯏꯒꯤ", " ꯉꯃꯍ", " ꯉꯝꯍ", "ꯜꯂꯤ", "Hello"]
    found = [s for _, s in misspelt_tokens(_Tok(vocab), sp)]
    assert found == [" ꯍꯥꯌ", " ꯃꯈꯣꯌꯒꯤ"]       # misspelt words; single letters such as ꯌ stay allowed
    noisy = collections.Counter({"ꯉꯃꯍꯜꯂꯤ": 30, "ꯃꯍꯥꯛꯅ": 50})
    found = [s for _, s in misspelt_tokens(_Tok(vocab), sp, noisy)]
    assert found == [" ꯍꯥꯌ", " ꯃꯈꯣꯌꯒꯤ", " ꯉꯃꯍ"]   # a piece only misspelt words use; 'ꯜꯂꯤ' is in ꯉꯝꯍꯜꯂꯤ too


def test_nung_rule():
    """With nung, a final ng is ꯪ after a bare letter and ꯡ after a vowel sign, also when a swap makes it."""
    from data_pipeline.spelling import nung
    assert nung("ꯈꯡꯕ") == "ꯈꯪꯕ" and nung("ꯑꯏꯡ") == "ꯑꯏꯪ" and nung("ꯃꯤꯪ") == "ꯃꯤꯡ"
    for w in ("ꯈꯪꯕ", "ꯅꯪꯒꯤ", "ꯃꯤꯡ", "ꯌꯨꯡ", "ꯑꯧꯔꯡ꯭ꯒꯖꯦꯕ", "ꯃꯥꯎꯡ", "ꯎꯪꯕ"):   # right, a cluster, or after ꯎ
        assert nung(w) == w
    counts = collections.Counter({"ꯈꯪꯅꯩ": 965, "ꯈꯡꯅꯩ": 189})
    assert Speller(counts).fix_word("ꯈꯉꯅꯩ") == "ꯈꯡꯅꯩ"              # off by default: as before
    assert Speller(counts).fix_word("ꯈꯡꯅꯩ") is None
    sp = Speller(counts, nung=True)
    assert sp.fix_word("ꯈꯉꯅꯩ") == "ꯈꯪꯅꯩ" and sp.fix_word("ꯈꯡꯅꯩ") == "ꯈꯪꯅꯩ" and sp.fix_word("ꯈꯪꯅꯩ") is None
    sp.keep(["ꯈꯡꯅꯩ"])                                               # a native speaker's spelling stays
    assert sp.fix_word("ꯈꯡꯅꯩ") is None and sp.fix_text("ꯑꯩꯅ ꯈꯡꯅꯩ꯫") == ("ꯑꯩꯅ ꯈꯡꯅꯩ꯫", 0)


def test_second_speller_catches_slips_the_first_counts_as_clean():
    """Counted as clean text, the chats protect a slip they repeat; a second speller that counts BPCC alone
    catches it, and finishes a word the first fixed only in part. A native speaker's word stays in both."""
    bpcc = collections.Counter({"ꯄꯨꯜ": 51, "ꯐꯨꯠꯕꯣꯜꯒꯤ": 55, "ꯑꯩꯈꯣꯏ": 400})
    chats = bpcc + collections.Counter({"ꯄꯨꯂ": 22, "ꯄꯨꯜ": 37, "ꯐꯨꯇꯕꯣꯜꯒꯤ": 26, "ꯐꯨꯠꯕꯣꯜꯒꯤ": 26})
    assert Speller(chats).fix_word("ꯄꯨꯂ") is None                     # 88 is not 20 times 22
    sp = Speller(chats, then=Speller(bpcc))
    assert sp.fix_word("ꯄꯨꯂ") == "ꯄꯨꯜ" and sp.fix_word("ꯄꯨꯜ") is None
    assert Speller(chats).fix_word("ꯐꯨꯇꯕꯣꯂꯒꯤ") == "ꯐꯨꯇꯕꯣꯜꯒꯤ"          # one of two letters
    assert sp.fix_word("ꯐꯨꯇꯕꯣꯂꯒꯤ") == "ꯐꯨꯠꯕꯣꯜꯒꯤ"                      # the second speller does the other
    sp.keep(["ꯄꯨꯂ"])
    assert sp.fix_word("ꯄꯨꯂ") is None and sp.then.fix_word("ꯄꯨꯂ") is None
