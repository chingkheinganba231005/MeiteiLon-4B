"""Fix one kind of Meetei Mayek misspelling: a full consonant where a lonsum (final) letter belongs,
or ꯌ where ꯏ belongs. ꯉꯃꯍꯜꯂꯤ for ꯉꯝꯍꯜꯂꯤ, ꯑꯗꯣꯃꯒꯤ for ꯑꯗꯣꯝꯒꯤ, ꯑꯩꯈꯣꯌ for ꯑꯩꯈꯣꯏ: the word sounds almost right,
because a bare consonant is read with a short "a", but it is wrong.

With `nung`, a final ng is also written by the NUNG/NGOU LONSUM rule: ꯪ after a bare letter (ꯈꯪꯕ, ꯅꯪ, ꯑꯏꯪ),
ꯡ after a vowel sign (ꯃꯤꯡ, ꯌꯨꯡ). Native Mayek follows it in 19,273 of 19,423 and 212,906 of 213,056 cases
(docs/PLAN_REVIEW_2B.md), BPCC in 99.5% of its words; IndicTrans2 breaks it in common verbs (ꯈꯡꯅꯩ for ꯈꯪꯅꯩ,
ꯐꯡꯈꯤ for ꯐꯪꯈꯤ). It is off by default, so the benchmarks' error counts stay as they were.

A word is corrected when swapping some of those letters gives a word that is common in clean text
and at least 20 times as common as the word itself. The ratio matters: clean text has a few of
these misspellings too (BPCC writes ꯃꯈꯣꯌꯒꯤ 39 times and ꯃꯈꯣꯏꯒꯤ 3,441 times), and correct rare words,
which have no common look-alike, are left alone. ꯌ after ꯥ or ꯣ is also judged by its stem, since some
sources spell the suffixes differently (ꯃꯈꯣꯌꯅꯥ, where clean text writes ꯃꯈꯣꯏꯅ): see `Speller._yang`.

The model's vocabulary has whole-word tokens for many of these misspellings (ꯃꯈꯣꯌꯒꯤ as well as
ꯃꯈꯣꯏꯒꯤ), and pieces that only misspelt words are built from (' ꯉꯃꯍ' + 'ꯜꯂꯤ'). `misspelt_tokens` lists
those that correctly spelt words do not use, so an app can block them with a logit bias.

  python -m data_pipeline.spelling FILE.jsonl --field answer     # errors per 1,000 words, with examples
  python -m data_pipeline.spelling --tokens tokenizer.json --chat data_pipeline/chat/chat_mni.jsonl.gz \
      --noisy $MM_DATA/sft/sft_v3_nollama.jsonl --field completion \
      --out tokenizer/misspelt_tokens.json                       # token ids to block when generating
"""
from __future__ import annotations

import argparse
import collections
import gzip
import itertools
import json
import os
import re

FULL2LON = {"ꯀ": "ꯛ", "ꯂ": "ꯜ", "ꯃ": "ꯝ", "ꯄ": "ꯞ", "ꯅ": "ꯟ", "ꯇ": "ꯠ", "ꯉ": "ꯡ", "ꯌ": "ꯏ"}
_AFTER = set("ꯣꯤꯥꯦꯧꯨꯩꯪ꯭")   # vowel signs and the apun: a letter followed by one of these is not final
WORD = re.compile(r"[\uABC0-\uABEA\uABED]+")


def _open(path):
    return gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")


def clean_counts(bpcc: str, chat_mni: str | None = None) -> collections.Counter:
    """Word counts from clean Mayek: the BPCC human translations, plus the IndicTrans2 conversations if given."""
    c = collections.Counter()
    with _open(bpcc) as f:
        for line in f:
            c.update(WORD.findall(json.loads(line)["mni"]))
    if chat_mni and os.path.exists(chat_mni):
        with _open(chat_mni) as f:
            for line in f:
                for m in json.loads(line).get("mni", []):
                    c.update(WORD.findall(m["content"]))
    return c


_ONSET = set("ꯀꯁꯂꯃꯄꯅꯆꯇꯈꯉꯊꯋꯍꯎꯏꯐꯑꯒꯓꯕꯖꯗꯘꯙꯚ")   # full consonants that start a syllable (not ꯔ or ꯌ)
_SIGNS = set("ꯣꯤꯥꯦꯧꯨꯩ")                 # vowel signs
# What a bare letter is not: a lonsum letter, the nung, the apun, a sign, or ꯎ, after which BPCC writes
# ꯡ 31 times and ꯪ 28 (after ꯏ it writes ꯪ 15,417 times and ꯡ 68, after ꯑ ꯪ 164 times and ꯡ 33).
_NOT_BARE = set("ꯛꯜꯝꯞꯟꯠꯡꯢꯪ꯭ꯎ") | _SIGNS


def nung(w: str) -> str:
    """w with each final ng written by the NUNG/NGOU LONSUM rule: ꯪ after a bare letter, ꯡ after a vowel
    sign. An ng before the apun (a cluster) or after ꯎ is left as it is."""
    out = list(w)
    for i in range(1, len(w)):
        if i + 1 < len(w) and w[i + 1] == "꯭":
            continue
        if w[i] == "ꯡ" and w[i - 1] not in _NOT_BARE:
            out[i] = "ꯪ"
        elif w[i] == "ꯪ" and w[i - 1] in _SIGNS:
            out[i] = "ꯡ"
    return "".join(out)


class Speller:
    def __init__(self, counts: collections.Counter, ratio: int = 20, common: int = 20, max_swaps: int = 3,
                 nung: bool = False, then: Speller | None = None):
        """`then`: a second speller that looks at each word as this one leaves it. Counting the IndicTrans2
        chats as clean text finds right spellings that only the chats use, but a slip the chats repeat then
        protects itself (ꯄꯨꯂ for ꯄꯨꯜ: 0 against 51 in BPCC, 22 against 88 with the chats); a second speller
        that counts BPCC alone catches those."""
        self.counts, self.ratio, self.common, self.max_swaps, self.nung = counts, ratio, common, max_swaps, nung
        self.then = then
        self._cache: dict[str, str | None] = {}
        # Stems ending in ꯥꯏ/ꯣꯏ or in a bare ꯥꯌ/ꯣꯌ (no vowel sign after the ꯌ), counted over all words.
        self._stems = collections.Counter()
        for w, k in counts.items():
            for i in range(1, len(w)):
                if w[i - 1] in "ꯥꯣ" and (w[i] == "ꯏ" or (w[i] == "ꯌ" and (i == len(w) - 1 or w[i + 1] not in _AFTER))):
                    self._stems[w[:i + 1]] += k

    def _yang(self, w: str) -> str:
        """ꯌ for ꯏ after ꯥ or ꯣ, at the end of a word or before the next syllable (ꯍꯥꯌꯅꯥ for ꯍꯥꯏꯅꯥ), where
        clean text writes the stem with ꯏ at least `ratio` times as often. This catches words whose suffix is
        spelt another way than in clean text (ꯃꯈꯣꯌꯅꯥ: clean text writes ꯃꯈꯣꯏꯅ), and it leaves loanwords
        whose ꯌ starts a syllable alone (ꯅꯥꯔꯥꯌꯅ, ꯄꯟꯆꯥꯌꯇꯤ: clean text has ꯅꯥꯔꯥꯌꯟ, ꯄꯟꯆꯥꯌꯠ)."""
        out = list(w)
        for i in range(1, len(w)):
            if w[i] == "ꯌ" and w[i - 1] in "ꯥꯣ" and (i == len(w) - 1 or w[i + 1] in _ONSET):
                if self._stems[w[:i] + "ꯏ"] >= max(self.common, self.ratio * self._stems[w[:i] + "ꯌ"]):
                    out[i] = "ꯏ"
        return "".join(out)

    def fix_word(self, w: str) -> str | None:
        """The corrected word, or None when w is not this kind of misspelling."""
        if w in self._cache:
            return self._cache[w]
        y = nung(self._yang(w)) if self.nung else self._yang(w)
        best, floor = None, max(self.common, self.ratio * self.counts[y])
        pos = [i for i, ch in enumerate(y) if ch in FULL2LON and (i == len(y) - 1 or y[i + 1] not in _AFTER)]
        for k in range(1, min(self.max_swaps, len(pos)) + 1):
            for swap in itertools.combinations(pos, k):
                v = "".join(FULL2LON[ch] if i in swap else ch for i, ch in enumerate(y))
                v = nung(v) if self.nung else v     # ꯉ after a bare letter ends as ꯪ, not ꯡ (ꯈꯉꯅꯩ: ꯈꯪꯅꯩ)
                if self.counts[v] >= floor and (best is None or self.counts[v] > self.counts[best]):
                    best = v
            if best:
                break
        best = best or (y if y != w else None)
        if self.then:
            best = self.then.fix_word(best or w) or best
        self._cache[w] = best
        return best

    def keep(self, words) -> None:
        """Never change these words (the native speaker's own spellings)."""
        words = list(words)
        for w in words:
            self._cache[w] = None
        if self.then:
            self.then.keep(words)

    def fix_text(self, text: str) -> tuple[str, int]:
        n = 0

        def sub(m):
            nonlocal n
            v = self.fix_word(m.group())
            if v:
                n += 1
                return v
            return m.group()
        return WORD.sub(sub, text), n

    def errors(self, texts) -> tuple[int, list[tuple[str, str]]]:
        """(Mayek words, [(misspelt, fixed), ...]) over the texts."""
        n, errs = 0, []
        for t in texts:
            for w in WORD.findall(t):
                n += 1
                v = self.fix_word(w)
                if v:
                    errs.append((w, v))
        return n, errs


def default_speller() -> Speller | None:
    """A speller from $MM_DATA/parallel/bpcc_train.jsonl, or None if that file is not there."""
    path = os.path.join(os.environ.get("MM_DATA", ""), "parallel", "bpcc_train.jsonl")
    return Speller(clean_counts(path)) if os.path.exists(path) else None


MAYEK_TOKEN = re.compile(r"^ ?[\uABC0-\uABEA\uABED]+$")


def _token_uses(tok, counts: collections.Counter, words: list[str]) -> collections.Counter:
    """How often each token id is used when the words are written in running text (after a space)."""
    uses = collections.Counter()
    for i in range(0, len(words), 4096):
        chunk = words[i:i + 4096]
        for w, enc in zip(chunk, tok.encode_batch([" " + w for w in chunk], add_special_tokens=False)):
            for t in enc.ids:
                uses[t] += counts[w]
    return uses


def misspelt_tokens(tok, speller: Speller, noisy: collections.Counter | None = None, min_count: int = 2,
                    max_correct_uses: int = 2, min_noisy_uses: int = 20) -> list[tuple[int, str]]:
    """(id, text) of vocabulary tokens to block. tok is a `tokenizers.Tokenizer`. A Mayek token is listed when
    correctly spelt words (those seen at least min_count times in the speller's clean text and left alone
    by it) use it at most max_correct_uses times in all, and either it spells a misspelt word by itself or,
    given noisy word counts from text full of these misspellings, it holds the wrong letter of misspelt
    words there at least min_noisy_uses times (pieces such as ' ꯉꯃꯍ' or 'ꯂꯁꯤꯡ' that only build misspelt
    words; a piece elsewhere in such a word, like the ending of ꯃꯈꯣꯌꯅꯥ, is not counted)."""
    correct = _token_uses(tok, speller.counts,
                          [w for w, k in speller.counts.items() if k >= min_count and not speller.fix_word(w)])
    bad = collections.Counter()   # uses of a token by misspelt noisy words, where it holds a wrong letter
    words = [w for w in (noisy or {}) if speller.fix_word(w)]
    for i in range(0, len(words), 4096):
        chunk = words[i:i + 4096]
        for w, enc in zip(chunk, tok.encode_batch([" " + w for w in chunk], add_special_tokens=False)):
            wrong = [j + 1 for j, (a, b) in enumerate(zip(w, speller.fix_word(w))) if a != b]   # +1: the space
            for t, (start, end) in zip(enc.ids, enc.offsets):
                if any(start <= j < end for j in wrong):
                    bad[t] += noisy[w]
    out = []
    for t in range(tok.get_vocab_size()):
        s = tok.decode([t])
        if MAYEK_TOKEN.match(s) and correct[t] <= max_correct_uses and (
                speller.fix_word(s.strip()) or bad[t] >= min_noisy_uses):
            out.append((t, s))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", help="JSONL files")
    ap.add_argument("--field", default="answer")
    ap.add_argument("--tokens", help="tokenizer.json of the model: write the token ids to block (--out)")
    ap.add_argument("--chat", help="also count words in the IndicTrans2 conversations (chat_mni.jsonl.gz)")
    ap.add_argument("--noisy", help="JSONL with many of these misspellings (the v3 SFT file): with --tokens, also "
                                    "list word pieces that only its misspelt words use (Mayek words of --field)")
    ap.add_argument("--out", help="JSON file for --tokens")
    a = ap.parse_args()
    sp = default_speller()
    if sp is None:
        raise SystemExit("needs $MM_DATA/parallel/bpcc_train.jsonl")
    if a.tokens:
        from tokenizers import Tokenizer
        if a.chat:
            sp = Speller(clean_counts(os.path.join(os.environ["MM_DATA"], "parallel", "bpcc_train.jsonl"), a.chat))
        noisy = None
        if a.noisy:
            noisy = collections.Counter()
            with _open(a.noisy) as f:
                for line in f:
                    noisy.update(WORD.findall(json.loads(line).get(a.field, "")))
        found = misspelt_tokens(Tokenizer.from_file(a.tokens), sp, noisy)
        about = ("Vocabulary tokens that spell a misspelt Meetei Mayek word (a full consonant for a lonsum letter, "
                 "or ꯌ for ꯏ) and that correctly spelt words do not use. Block them with a logit bias when "
                 "generating: data_pipeline/spelling.py.")
        with open(a.out, "w", encoding="utf-8") as f:
            f.write("{\n" + ",\n".join(f" {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}" for k, v in
                                       (("about", about), ("token_ids", [t for t, _ in found]),
                                        ("tokens", [s for _, s in found]))) + "\n}\n")
        print(f"{len(found)} tokens -> {a.out}")
    for path in a.files:
        with _open(path) as f:
            texts = [json.loads(line).get(a.field, "") for line in f]
        n, errs = sp.errors(texts)
        print(f"{path}: {n} words, {1000 * len(errs) / max(n, 1):.1f} misspelt per 1,000;",
              collections.Counter(errs).most_common(8))


if __name__ == "__main__":
    main()
