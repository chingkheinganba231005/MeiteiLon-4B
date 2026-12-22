"""The many ways one question is typed in Meetei Mayek, for training and testing the chat model.

Manipuri speakers ask the same thing in forms that differ only slightly: ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯩ ꯀꯧꯒꯦ? and
ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ? both ask "what is your name?". A model that saw only one form answers the
others badly. variants() rewrites a question with rules for these alternations, then optionally adds the
typing slips people make on a phone. Only questions are rewritten: answers stay as written, so the model
learns to understand every form and still answer in correct spelling.

Alternations (REWRITES), each applied to whole words, as a native speaker confirmed them:
  formality    ꯅꯍꯥꯛ ↔ ꯅꯪ with the case ending re-voiced (ꯅꯍꯥꯛꯀꯤ ↔ ꯅꯪꯒꯤ, ꯅꯍꯥꯛꯄꯨ ↔ ꯅꯪꯕꯨ, ꯅꯍꯥꯛꯅ ↔ ꯅꯪꯅ)
  wh-ending    the formal ...ꯕꯅꯣ and the rare, formal ...ꯕꯒꯦ ↔ the everyday ...ꯒꯦ (ꯂꯩꯔꯤꯕꯅꯣ ↔ ꯂꯩꯔꯤꯒꯦ,
               ꯀꯧꯕꯒꯦ → ꯀꯧꯒꯦ; ꯕꯒꯦ is never produced); ꯀꯔꯝꯕꯅꯣ ↔ ꯀꯔꯝꯕ only (ꯀꯔꯝꯕꯒꯦ is not Manipuri)
  what         ꯀꯔꯤ ↔ ꯀꯩ before ꯀꯧ- (ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ ↔ ꯃꯤꯡ ꯀꯩ ꯀꯧꯒꯦ), ꯀꯔꯤꯅꯣ ↔ ꯀꯩꯅꯣ (ꯀꯔꯤꯒꯦ is not Manipuri)
  ꯑꯁꯤ          the determiner after a bare noun may go (ꯐ꯭ꯔꯥꯟꯁꯀꯤ ꯀꯣꯅꯨꯡ ꯑꯁꯤ ꯀꯔꯤꯅꯣ? → ꯐ꯭ꯔꯥꯟꯁꯀꯤ ꯀꯣꯅꯨꯡ ꯀꯔꯤꯅꯣ?);
               ꯑꯁꯤ meaning "this" stays (ꯑꯁꯤ ꯀꯩꯅꯣ?)
  long -ꯥ      case endings with and without the long vowel (ꯅꯍꯥꯛꯅꯥ ↔ ꯅꯍꯥꯛꯅ, ꯌꯨꯃꯗꯥ ↔ ꯌꯨꯃꯗ): both are in use
  end mark     ? or ꯫ or nothing
Not a rule: ꯅꯪꯒꯤ is "your", while ꯅꯪꯅꯤ is "you" with the suffix -ꯅꯤ, so the two are never swapped
(ꯅꯪꯅꯤ ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ? is wrong; the native speaker writes ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ?).
Typing slips (TYPOS): a full consonant for a word-final lonsum letter (ꯃꯤꯡ → ꯃꯤꯉ), ꯌ for ꯏ after
ꯥ/ꯣ (ꯍꯥꯏ → ꯍꯥꯌ), ꯡ for ꯪ (ꯅꯪ → ꯅꯡ).

`python -m data_pipeline.paraphrase --review` prints examples.
"""
from __future__ import annotations

import argparse
import json
import random
import re

PUNCT = "?!꯫.,\"'"
# suffix-initial consonants are voiceless after ꯛ (ꯅꯍꯥꯛ) and voiced after ꯪ (ꯅꯪ)
_VOICE = str.maketrans("ꯀꯄꯇ", "ꯒꯕꯗ")
_DEVOICE = str.maketrans("ꯒꯕꯗ", "ꯀꯄꯇ")
CASES = ("", "ꯅ", "ꯅꯥ", "ꯀꯤ", "ꯄꯨ", "ꯇ", "ꯇꯥ", "ꯁꯨ", "ꯉꯣꯟꯗ", "ꯉꯣꯟꯗꯥ", "ꯀꯤꯗꯃꯛ", "ꯅꯤ", "ꯇꯤ", "ꯁꯤ")
FORMAL = {"ꯅꯍꯥꯛ" + c: "ꯅꯪ" + c[:1].translate(_VOICE) + c[1:] for c in CASES}
INFORMAL = {v: k for k, v in FORMAL.items()}
LONSUM_FULL = {"ꯛ": "ꯀ", "ꯜ": "ꯂ", "ꯝ": "ꯃ", "ꯞ": "ꯄ", "ꯟ": "ꯅ", "ꯠ": "ꯇ", "ꯡ": "ꯉ"}
_LONG = re.compile(r"(ꯅ|ꯗ|ꯇ)ꯥ$")       # -ꯅꯥ -ꯗꯥ -ꯇꯥ
_SHORT_CASE = re.compile(r"(?<=[\uABC0-\uABEA])(ꯅ|ꯗ|ꯇ)$")


def _split(word: str) -> tuple[str, str]:
    core = word.rstrip(PUNCT)
    return core, word[len(core):]


def _formality(words, i, rng, lex):
    core, p = _split(words[i])
    if core in FORMAL:
        return FORMAL[core] + p
    if core in INFORMAL:
        return INFORMAL[core] + p
    return None


WH = ("ꯀꯔꯤ", "ꯀꯩ", "ꯀꯅꯥ", "ꯀꯗꯥꯏ", "ꯀꯔꯝ", "ꯀꯌꯥ", "ꯀꯗꯧ", "ꯀꯗꯣꯝ")


def _has_wh(words) -> bool:
    return any(w.startswith(WH) for w in words)


def _wh(words, i, rng, lex):
    core, p = _split(words[i])
    if core == "ꯀꯔꯝꯕꯅꯣ":
        return "ꯀꯔꯝꯕ" + p
    if core == "ꯀꯔꯝꯕ" and i == len(words) - 1:
        return "ꯀꯔꯝꯕꯅꯣ" + p
    if core.startswith("ꯀꯔꯝ") or not _has_wh(words):
        return None
    if core.endswith(("ꯕꯅꯣ", "ꯕꯒꯦ")) and len(core) > 4:
        return core[:-3] + "ꯒꯦ" + p
    if core.endswith("ꯒꯦ") and not core.endswith(("ꯕꯒꯦ", "ꯒꯗꯒꯦ")) and len(core) > 3:
        return core[:-2] + "ꯕꯅꯣ" + p
    return None


def _what(words, i, rng, lex):
    core, p = _split(words[i])
    if core == "ꯀꯔꯤꯅꯣ":
        return "ꯀꯩꯅꯣ" + p
    if core == "ꯀꯩꯅꯣ":
        return "ꯀꯔꯤꯅꯣ" + p
    if i + 1 < len(words) and words[i + 1].startswith("ꯀꯧ"):
        if core == "ꯀꯔꯤ":
            return "ꯀꯩ" + p
        if core == "ꯀꯩ":
            return "ꯀꯔꯤ" + p
    return None


_CASE_END = ("ꯅ", "ꯅꯥ", "ꯗ", "ꯗꯥ", "ꯇ", "ꯇꯥ", "ꯒꯤ", "ꯀꯤ", "ꯕꯨ", "ꯄꯨ", "ꯁꯨ")
_PRONOUNS = ("ꯑꯩ", "ꯅꯪ", "ꯅꯍꯥꯛ", "ꯃꯍꯥꯛ", "ꯃꯈꯣꯏ", "ꯑꯩꯈꯣꯏ", "ꯅꯈꯣꯏ", "ꯃꯁꯤ", "ꯃꯗꯨ")


def _asi(words, i, rng, lex):
    """Drop the determiner ꯑꯁꯤ after a bare noun; returns "" (the word is removed)."""
    core, p = _split(words[i])
    if core != "ꯑꯁꯤ" or p or i == 0 or i == len(words) - 1:
        return None
    prev = words[i - 1]
    if prev != prev.rstrip(PUNCT) or prev.endswith(_CASE_END) or prev.startswith(_PRONOUNS):
        return None
    return ""


def _long(words, i, rng, lex):
    core, p = _split(words[i])
    if len(core) < 3 or core in FORMAL or core in INFORMAL:
        return None
    new = core[:-1] if _LONG.search(core) else core + "ꯥ" if _SHORT_CASE.search(core) else None
    if new and lex is not None and lex.get(new, 0) >= 5 and lex.get(core, 0) >= 1:
        return new + p
    return None


REWRITES = [_formality, _wh, _what, _asi, _long]


def _typo(words, i, rng, lex):
    core, p = _split(words[i])
    if not core:
        return None
    if core[-1] in LONSUM_FULL:
        return core[:-1] + LONSUM_FULL[core[-1]] + p
    m = [j for j in range(1, len(core)) if core[j] == "ꯏ" and core[j - 1] in "ꯥꯣ"]
    if m:
        j = rng.choice(m)
        return core[:j] + "ꯌ" + core[j + 1:] + p
    if "ꯪ" in core:
        return core.replace("ꯪ", "ꯡ", 1) + p
    return None


TYPOS = [_typo]


def _apply(words, rules, rng, k, lex=None):
    """Apply up to k rule edits at random positions where a rule changes the word."""
    words = list(words)
    spots = [(i, r) for i in range(len(words)) for r in rules]
    rng.shuffle(spots)
    done = 0
    for i, r in spots:
        if done >= k:
            break
        if i >= len(words) or not words[i]:
            continue
        new = r(words, i, rng, lex)
        if new is not None and new != words[i]:
            words[i] = new
            done += 1
    return [w for w in words if w], done


def _end_mark(text: str, rng) -> str:
    core = text.rstrip(" ?꯫!")
    return core + rng.choice(["?", "?", "", "꯫"]) if text.rstrip().endswith("?") else text


def variants(question: str, rng: random.Random, n: int = 3, typo_rate: float = 0.3, tries: int = 12,
             lex: dict | None = None, min_rewrites: int = 0, rewrite: bool = True) -> list[str]:
    """Up to n distinct rewrites of a Mayek question (never the question itself). lex: word counts from real
    text; without it the long/short -ꯥ rewrite is off. min_rewrites: words a variant must change by rule
    (0 lets a variant differ only in a typing slip or the end mark). rewrite=False gives typing slips only."""
    if "\n" in question or len(question) > 300:
        return []
    out = []
    for _ in range(tries):
        words = question.split()
        if rewrite:
            words, done = _apply(words, REWRITES, rng, rng.randint(1, 3), lex)
            if done < min_rewrites:
                continue
        if not rewrite or rng.random() < typo_rate:
            words, slips = _apply(words, TYPOS, rng, rng.randint(1, 2))
            if not rewrite and not slips:
                continue
        v = _end_mark(" ".join(words), rng)
        key = lambda t: t.rstrip(" ?꯫!")
        if v != question and key(v) not in {key(o) for o in out} and (min_rewrites == 0 or key(v) != key(question)):
            out.append(v)
        if len(out) >= n:
            break
    return out


def lexicon(path: str | None = None) -> dict:
    """Word counts of the human-translated BPCC text (default $MM_DATA/parallel/bpcc_train.jsonl)."""
    import os
    from collections import Counter
    c = Counter()
    path = path or os.path.join(os.environ.get("MM_DATA", ""), "parallel", "bpcc_train.jsonl")
    for line in open(path, encoding="utf-8"):
        c.update(w.strip(PUNCT) for w in json.loads(line)["mni"].split())
    return c


# ways to ask MayekQA questions written by a native speaker (keyed by item id)
NATIVE = {"behaviour-001": ["ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯩ ꯀꯧꯒꯦ?", "ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ?"]}


def bench_items(items: list[dict], lex: dict, seed: int = 0) -> list[dict]:
    """MayekQA-para: for each question, up to two rule rewrites (no slips), one copy with typing slips only,
    and any native forms. Each row keeps the gold answer and names the question it varies ("of")."""
    rng = random.Random(seed)
    out = []
    for x in items:
        forms = [("rewrite", v) for v in variants(x["q_mni"], rng, 2, typo_rate=0, lex=lex, min_rewrites=1, tries=30)]
        forms += [("slip", v) for v in variants(x["q_mni"], rng, 1, rewrite=False, tries=30)]
        forms += [("native", v) for v in NATIVE.get(x["id"], [])]
        for k, (kind, q) in enumerate(forms):
            out.append({**x, "id": f"{x['id']}-v{k}", "of": x["id"], "kind": kind, "q_mni": q})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--review", action="store_true", help="print rewrites of the MayekQA questions for review")
    ap.add_argument("--bench", default=None, help="write MayekQA-para to this file")
    ap.add_argument("--items", default="bench/mayekqa.jsonl")
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()
    rng = random.Random(0)
    lex = lexicon()
    items = [json.loads(line) for line in open(a.items, encoding="utf-8")]
    if a.bench:
        rows = bench_items(items, lex)
        with open(a.bench, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(len(rows), "rows from", len({r["of"] for r in rows}), "questions")
    if a.review:
        for x in items:
            print(x["q_mni"], "|", x["q_en"])
            for v in variants(x["q_mni"], rng, a.n, lex=lex):
                print("   ", v)


if __name__ == "__main__":
    main()
