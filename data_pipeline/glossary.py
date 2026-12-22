"""An English-to-Mayek glossary mined from BPCC's sentence pairs.

The pilots showed that the model loses answers it already has in English because it cannot write the word
in Mayek, even words BPCC writes the same way in every sentence (Paris as ꯄꯦꯔꯤꯁ in all 119). This finds,
for each English word seen in enough sentences, the Mayek word that comes with it: the Mayek stem whose
sentences overlap most with the English word's sentences (Dice coefficient), counting every word that
starts with the stem, so ꯄꯦꯔꯤꯁꯇ and ꯄꯦꯔꯤꯁꯀꯤ count for ꯄꯦꯔꯤꯁ. A stem must occur on its own, or be what is
left of two different words after their case endings are cut, so that every entry is a word as written.
Words with an apostrophe (Shah's) are skipped. Each entry keeps the English word's most common spelling.
  python -m data_pipeline.glossary $MM_DATA/parallel/bpcc_train.jsonl OUT.jsonl
"""
from __future__ import annotations

import bisect
import collections
import json
import re
import sys

EN_WORD = re.compile(r"[^\W\d_]+(?:['-][^\W\d_]+)*")
MNI_WORD = re.compile(r"[\uabc0-\uabea\uabec\uabed]+")
# Case endings and the plural, longest first: ꯄꯦꯔꯤꯁꯇ -> ꯄꯦꯔꯤꯁ.
SUFFIXES = sorted(["ꯁꯤꯡꯒꯤ", "ꯁꯤꯡꯅ", "ꯁꯤꯡꯗ", "ꯁꯤꯡ", "ꯗꯒꯤ", "ꯇꯒꯤ", "ꯒꯤ", "ꯀꯤ", "ꯗꯥ", "ꯇꯥ", "ꯗ", "ꯇ", "ꯅꯥ", "ꯅ",
                   "ꯅꯤ", "ꯁꯨ", "ꯗꯤ", "ꯒꯥ", "ꯒ", "ꯀꯥ", "ꯀ"], key=len, reverse=True)
STOP = set("""the a an and or but if of to in on at by for with from as is are was were be been being this that these
those it its he she they them his her their we our you your i me my not no so than then there here which who whom
whose what when where why how all any some each every other such only also very can could will would shall should
may might must do does did done has have had having one two three into over under about after before between
during through up down out off again further once more most own same few many much both either neither nor just
now well even still yet too upon within without against among around along across behind beyond near per via""".split())


def strip(w: str) -> list[str]:
    return [w[:-len(x)] for x in SUFFIXES if w.endswith(x) and len(w) > len(x)]


def mine(pairs: list[dict], min_count: int = 5, min_dice: float = 0.5) -> list[dict]:
    en_sents = collections.defaultdict(set)    # lowercase English word -> sentence ids
    spelling = collections.defaultdict(collections.Counter)   # lowercase -> spellings as written
    mni_sents = collections.defaultdict(set)   # Mayek word -> sentence ids
    mni_sets = []
    for i, p in enumerate(pairs):
        for w in EN_WORD.findall(p["en"]):
            lw = w.lower()
            if lw not in STOP and "'" not in w:
                en_sents[lw].add(i)
                spelling[lw][w] += 1
        ws = set(MNI_WORD.findall(p["mni"]))
        mni_sets.append(ws)
        for w in ws:
            mni_sents[w].add(i)
    vocab = sorted(mni_sents)
    # stems that are what is left of at least two different words once a case ending is cut
    cut = collections.Counter(s for w in vocab for s in set(strip(w)))
    cache = {}

    def stem_sents(s):
        if s not in cache:
            j, out = bisect.bisect_left(vocab, s), set()
            while j < len(vocab) and vocab[j].startswith(s):
                out |= mni_sents[vocab[j]]
                j += 1
            cache[s] = out
        return cache[s]

    entries = []
    for e, E in en_sents.items():
        if len(E) < min_count or len(e) < 3:
            continue
        co = collections.Counter(w for i in E for w in mni_sets[i])
        cands = set()
        for w, c in co.most_common(30):
            if c < max(3, 0.3 * len(E)):
                break
            cands.add(w)
            cands.update(strip(w))
        best = None
        for s in cands:
            alone = len(mni_sents.get(s, ()))
            if alone < 2 and cut[s] < 2:
                continue
            S = stem_sents(s)
            both = len(E & S)
            dice = 2 * both / (len(E) + len(S))
            # equal overlap: a stem written on its own (ꯗꯔꯚꯪꯒ) before one only ever seen with an ending cut
            # off (ꯗꯔꯚꯪ), then the shorter
            key = (round(dice, 2), alone > 0, -len(s))
            if best is None or key > best[0]:
                best = (key, s, both, dice)
        if best and best[3] >= min_dice:
            entries.append({"en": spelling[e].most_common(1)[0][0], "mni": best[1], "dice": round(best[3], 3),
                            "en_sents": len(E), "both": best[2]})
    entries.sort(key=lambda x: -x["en_sents"])
    return entries


if __name__ == "__main__":
    pairs = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
    out = mine(pairs)
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(len(out), "entries ->", sys.argv[2])
