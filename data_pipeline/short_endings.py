"""Write the word endings -ꯗꯥ, -ꯕꯥ, -ꯒꯥ of transliterated text the way professional Mayek does (-ꯗ, -ꯕ, -ꯒ),
word by word, with the transliterator's own rule for its other choices.

The transliterator (mayek/translit.py) lets its BPCC lexicon drop a word-final ꯥ only after consonants that
have a lonsum letter (so -ꯅꯥ becomes -ꯅ where BPCC writes -ꯅ), and keeps the Bengali spelling's ꯥ after ꯗ, ꯕ
and ꯒ. Here the same rule is applied to those three: the short form wins if BPCC has it more than twice as
often as the long form (and at least 3 times), or, for a word BPCC lacks, if the character 6-gram model
trained on BPCC words prefers it by more than 1.0 nats (the margin the corpus build uses). It works on the
Mayek text, so the corpus does not have to be transliterated again from the Bengali sources.

Whether to do this is the native speaker's call (sheets/manipuri_spelling_check.xlsx, W01-W16): web text
written in Mayek uses both forms about equally (results/final_aa.json).

  python -m data_pipeline.short_endings IN.parquet OUT.parquet   # rewrites the text column
Used by training/pretokenize.py --translit-short-endings."""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mayek import script as S  # noqa: E402
from mayek.charlm import CharNgramLM  # noqa: E402

MM = os.environ.get("MM_DATA", "/home/user/mm_data")
_L = "\uABC0-\uABEA\uABEC\uABED\uAAE0-\uAAEF\uAAF2-\uAAF6"   # the letters of S.MAYEK_WORD_RE (not ꯫)
LONG = re.compile(f"(?<![{_L}])[{_L}]+[ꯗꯕꯒ]ꯥ(?![{_L}])")
MARGIN = 1.0


def bpcc_lexicon(path: str | None = None) -> Counter:
    """Mayek word counts of BPCC's human translations: the corpus build's transliteration lexicon."""
    path = path or os.path.join(MM, "parallel", "bpcc_train.jsonl")
    lex = Counter()
    with open(path, encoding="utf-8") as f:
        for line in f:
            lex.update(S.mayek_words(S.normalize(json.loads(line)["mni"])))
    return lex


class Shortener:
    def __init__(self, lex: Counter, lm: CharNgramLM | None = None):
        self.lex, self.lm = lex, lm
        self.cache: dict[str, str] = {}
        self.stats = Counter()

    def word(self, w: str) -> str:
        if w not in self.cache:
            short, n_long, n_short = w[:-1], self.lex.get(w, 0), self.lex.get(w[:-1], 0)
            if n_short > 2 * n_long and n_short >= 3:
                self.cache[w] = short
            elif n_long == 0 and n_short == 0 and self.lm is not None \
                    and self.lm.logprob(short) - self.lm.logprob(w) > MARGIN:
                self.cache[w] = short
            else:
                self.cache[w] = w
        out = self.cache[w]
        self.stats["shortened" if out != w else "kept"] += 1
        return out

    def __call__(self, text: str) -> str:
        return LONG.sub(lambda m: self.word(m.group(0)), text)


def load(path: str | None = None) -> Shortener:
    lex = bpcc_lexicon(path)
    return Shortener(lex, CharNgramLM(6).fit(lex))


if __name__ == "__main__":
    import pandas as pd

    sh = load()
    df = pd.read_parquet(sys.argv[1])
    df["text"] = [sh(t) for t in df.text]
    df.to_parquet(sys.argv[2])
    print(dict(sh.stats))
