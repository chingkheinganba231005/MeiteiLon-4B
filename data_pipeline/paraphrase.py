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

The web spelling (web_spelling, build_chat --web-spelling): much of what people write on the web, the
Manipuri Wikipedia included, spells words another way than the standard the chat data follows. A consonant
that closes a syllable inside a word gets its full letter (ꯅꯉꯒꯤ for ꯅꯪꯒꯤ, "your": 96 times there against
25; ꯉꯃꯒꯅꯤ for ꯉꯝꯒꯅꯤ: 314 against 61), though hardly ever at the end of a word (ꯃꯤꯡ 721 times, ꯃꯤꯉ
never); and the same text writes the long endings (ꯃꯇꯃꯗꯥ 1,282 times, ꯃꯇꯃꯗ 5) and ꯌ for ꯏ (ꯍꯥꯌꯕꯥ 557,
ꯍꯥꯏꯕꯥ 10). How a word is written depends on the word (ꯀꯔꯃꯅꯥ 3 times against ꯀꯔꯝꯅꯥ 372), so each word
goes to the form the Wikipedia writes it in most often among those with one or more of the three, if that
comes at least 5 times (counts of whole words): data_pipeline/chat/web_spellings.json, made by `--web-lexicon`.

`python -m data_pipeline.paraphrase --review` prints examples.
`python -m data_pipeline.paraphrase --web-lexicon mniwiki_pages.jsonl` makes web_spellings.json from the
Manipuri Wikipedia's pages (one JSON object with a "text" per line), and `--web-bench bench/mayekqa_web.jsonl`
writes MayekQA's questions in the web spelling, those it changes.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
from pathlib import Path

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


def swap_register(text: str) -> str | None:
    """The text with each "you" (ꯅꯍꯥꯛ or ꯅꯪ, with its case ending) in the other register: ꯅꯪꯒꯤ for ꯅꯍꯥꯛꯀꯤ and
    back. None if the text has neither."""
    changed = False

    def sub(m):
        nonlocal changed
        core, p = _split(m.group(0))
        w = FORMAL.get(core) or INFORMAL.get(core)
        changed |= bool(w)
        return w + p if w else m.group(0)

    out = re.sub(r"\S+", sub, text)
    return out if changed else None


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

FULL_LETTER = dict(LONSUM_FULL, **{"ꯪ": "ꯉ"})
WEB_SPELLINGS = Path(__file__).resolve().parent / "chat" / "web_spellings.json"
_MAYEK_WORD = re.compile(r"[\uabc0-\uabea\uabec\uabed]+")    # letters and signs, not ꯫ or digits


def full_inside(word: str) -> str:
    """The word with each lonsum letter and ꯪ before its last letter written as the full letter."""
    return "".join(FULL_LETTER.get(ch, ch) for ch in word[:-1]) + word[-1:]


_LONGABLE = re.compile(r"(?<=[\uabc0-\uabdf\uabe1-\uabea])(ꯅ|ꯗ|ꯇ|ꯕ|ꯄ|ꯒ|ꯀ)$")    # an ending that can take ꯥ


def web_forms(word: str) -> set[str]:
    """The word with the full letters inside it, the long ending, ꯌ for ꯏ after ꯥ/ꯣ, or more than one."""
    out = set()
    for full in (False, True):
        for y in (False, True):
            w = full_inside(word) if full else word
            w = re.sub(r"(?<=[ꯥꯣ])ꯏ", "ꯌ", w) if y else w
            out |= {w, w + "ꯥ"} if _LONGABLE.search(w) else {w}
    return out - {word}


def web_lexicon(pages: str, min_count: int = 5) -> dict[str, list]:
    """word -> [its web form, count of the word with and without a long ending, count of the web form]: the
    commonest of web_forms(word) in the pages, for the words where it comes at least min_count times."""
    c = collections.Counter()
    for line in open(pages, encoding="utf-8"):
        c.update(_MAYEK_WORD.findall(json.loads(line)["text"]))
    out = {}
    for w in sorted(c):
        n = c[w] + (c[w + "ꯥ"] if _LONGABLE.search(w) else 0)
        f = max(sorted(web_forms(w)), key=c.__getitem__, default=None)
        if f and n >= min_count and c[f] >= min_count:
            out[w] = [f, n, c[f]]
    return out


def load_web_spellings(path=WEB_SPELLINGS) -> dict[str, str]:
    return {w: v[0] for w, v in json.load(open(path, encoding="utf-8")).items()}


def web_spelling(text: str, lex: dict[str, str]) -> str:
    """The text as many people write it on the web: each word of lex in its full-letter form."""
    return _MAYEK_WORD.sub(lambda m: lex.get(m.group(0), m.group(0)), text)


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


def web_bench_items(items: list[dict], lex: dict[str, str]) -> list[dict]:
    """MayekQA-web: each question in the web spelling, if that changes it, with the gold answer."""
    return [{**x, "id": f"{x['id']}-web", "of": x["id"], "kind": "web", "q_mni": q}
            for x in items if (q := web_spelling(x["q_mni"], lex)) != x["q_mni"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--review", action="store_true", help="print rewrites of the MayekQA questions for review")
    ap.add_argument("--bench", default=None, help="write MayekQA-para to this file")
    ap.add_argument("--web-lexicon", default=None, help="make web_spellings.json from these Wikipedia pages")
    ap.add_argument("--web-bench", default=None, help="write MayekQA-web to this file")
    ap.add_argument("--items", default="bench/mayekqa.jsonl")
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()
    items = [json.loads(line) for line in open(a.items, encoding="utf-8")]
    if a.web_lexicon:
        web = web_lexicon(a.web_lexicon)
        with open(WEB_SPELLINGS, "w", encoding="utf-8") as f:     # one word to a line
            f.write("{\n" + ",\n".join(f"{json.dumps(w, ensure_ascii=False)}: {json.dumps(v, ensure_ascii=False)}"
                                       for w, v in web.items()) + "\n}\n")
        print(len(web), "words ->", WEB_SPELLINGS)
    if a.web_bench:
        rows = web_bench_items(items, load_web_spellings())
        with open(a.web_bench, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(len(rows), "of", len(items), "questions change ->", a.web_bench)
    if not (a.bench or a.review):
        return
    rng = random.Random(0)
    lex = lexicon()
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
