"""An English-to-Mayek glossary mined from BPCC's sentence pairs.

The pilots showed that the model loses answers it already has in English because it cannot write the word
in Mayek, even words BPCC writes the same way in every sentence (Paris as ꯄꯦꯔꯤꯁ in all 119). This finds,
for each English word seen in enough sentences, the Mayek word that comes with it: the Mayek stem whose
sentences overlap most with the English word's sentences (Dice coefficient), counting every word that
starts with the stem, so ꯄꯦꯔꯤꯁꯇ and ꯄꯦꯔꯤꯁꯀꯤ count for ꯄꯦꯔꯤꯁ. A stem must occur on its own, or be what is
left of two different words after their case endings are cut, so that every entry is a word as written.
Words with an apostrophe (Shah's) are skipped. Each entry keeps the English word's most common spelling.

With sound=True, names are also checked by how they sound. A name that BPCC always writes next to another
one can take its neighbour's spelling (Rica as ꯀꯣꯁꯇꯥ, Costa; Santos as ꯔꯣꯕꯤꯟꯍꯣ, Robinho), because the two
come with the same sentences. For a name (capitalized away from the start of a sentence), among the
candidates whose overlap is close to the best one's, the one that sounds most like the English word is taken
if it sounds like it at all (sounds_like() >= 0.6), and a case ending may be cut from it when that sounds
closer (ꯀꯚꯔꯗꯦꯜꯅ -> ꯀꯚꯔꯗꯦꯜ, Coverdale). Where two words that come together still share one Mayek word
(Lok, Sabha), only the one that sounds like it keeps it.
  python -m data_pipeline.glossary $MM_DATA/parallel/bpcc_train.jsonl OUT.jsonl [--sound]
"""
from __future__ import annotations

import bisect
import collections
import json
import random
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


# Spellings that sound the same, as consonants only: English first, then Mayek read aloud (mayek/romanize.py).
_EN_SOUND = [("tion", "sn"), ("sion", "sn"), ("ph", "p"), ("ck", "k"), ("ch", "9"), ("sh", "s"), ("th", "t"),
             ("dh", "d"), ("kh", "k"), ("gh", "g"), ("bh", "b"), ("jh", "j"), ("qu", "kw"), ("x", "ks"), ("q", "k"),
             ("f", "p"), ("v", "b"), ("z", "j"), ("w", "b"), ("y", "i")]
_MNI_SOUND = [("ph", "p"), ("ch", "c"), ("th", "t"), ("dh", "d"), ("kh", "k"), ("gh", "g"), ("bh", "b"), ("jh", "j"),
              ("w", "b"), ("y", "i")]


def _consonants(s: str, rules, english: bool) -> str:
    s = s.lower()
    for a, b in rules:
        s = s.replace(a, b)
    if english:   # soft c and g; "ch" waits as 9 so that it is not taken for a c
        s = re.sub(r"g(?=[ei])", "j", re.sub(r"c(?=[eiy])", "s", s)).replace("c", "k")
    s = re.sub(r"[^a-z]", "", re.sub(r"[aeiou]+", "", s.replace("9", "c")))
    return re.sub(r"(.)\1+", r"\1", s).replace("ng", "n")


def _edit(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def sounds_like(en: str, mni: str) -> float:
    """1 when the Mayek word's consonants are the English word's (Paris, ꯄꯦꯔꯤꯁ), 0 when none match."""
    from mayek.romanize import romanize
    a, b = _consonants(en, _EN_SOUND, True), _consonants(romanize(mni), _MNI_SOUND, False)
    return 1 - _edit(a, b) / max(len(a), len(b)) if a and b else 0.0


def mine(pairs: list[dict], min_count: int = 5, min_dice: float = 0.5, sound: bool = False,
         margin: float = 0.25) -> list[dict]:
    en_sents = collections.defaultdict(set)    # lowercase English word -> sentence ids
    spelling = collections.defaultdict(collections.Counter)   # lowercase -> spellings as written
    inner = collections.defaultdict(lambda: [0, 0])   # lowercase -> [capitalized, all] away from the start
    mni_sents = collections.defaultdict(set)   # Mayek word -> sentence ids
    mni_sets = []
    for i, p in enumerate(pairs):
        for k, w in enumerate(EN_WORD.findall(p["en"])):
            lw = w.lower()
            if lw not in STOP and "'" not in w:
                en_sents[lw].add(i)
                spelling[lw][w] += 1
                if k:
                    inner[lw][0] += w[0].isupper()
                    inner[lw][1] += 1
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
        for w, c in sorted(co.items(), key=lambda x: (-x[1], x[0]))[:30]:   # not most_common: its ties go by set order
            if c < max(3, 0.3 * len(E)):
                break
            cands.add(w)
            cands.update(strip(w))
        en = spelling[e].most_common(1)[0][0]
        name = sound and inner[e][1] >= 3 and inner[e][0] >= 0.9 * inner[e][1]
        best, scored = None, []
        for s in sorted(cands):   # a set's order changes from run to run, and the first of equals wins
            alone = len(mni_sents.get(s, ()))
            word = alone >= 2 or cut[s] >= 2
            if not word and not name:
                continue
            S = stem_sents(s)
            both = len(E & S)
            dice = 2 * both / (len(E) + len(S))
            scored.append((s, both, dice, word))
            if not word:
                continue
            # equal overlap: a stem written on its own (ꯗꯔꯚꯪꯒ) before one only ever seen with an ending cut
            # off (ꯗꯔꯚꯪ), then the shorter, then the one in more of the word's sentences (rāgams: ꯔꯥꯒꯝꯁꯤꯡ in 6
            # of 7, not ꯁꯛꯀꯗꯕꯅꯤ in 3, which has the same Dice)
            key = (round(dice, 2), alone > 0, -len(s), both)
            if best is None or key > best[0]:
                best = (key, s, both, dice)
        if best and name:
            near = [c for c in scored if c[2] >= max(min_dice, best[3] - margin)
                    and (c[3] or any(w.startswith(c[0]) and w[len(c[0]):] in SUFFIXES for w in co))]
            heard = max(near, key=lambda c: (round(sounds_like(en, c[0]), 2), c[2]), default=None)
            if heard and sounds_like(en, heard[0]) >= 0.6 and sounds_like(en, heard[0]) > sounds_like(en, best[1]):
                best = (None, heard[0], heard[1], heard[2])
        if best and best[3] >= min_dice:
            entries.append({"en": en, "mni": best[1], "dice": round(best[3], 3), "en_sents": len(E), "both": best[2]})
    if sound:
        entries = _one_owner(entries, en_sents)
    entries.sort(key=lambda x: -x["en_sents"])
    return entries


def _one_owner(entries: list[dict], en_sents: dict) -> list[dict]:
    """Words that come together (Lok Sabha) and still share a Mayek word: only the one that sounds like it keeps
    it. If it sounds like none of them, it is a translation, which a name does not have, so a common word keeps
    it (submitted, not NSP). Forms of one word (clinic, clinics) keep theirs."""
    by_mni = collections.defaultdict(list)
    for x in entries:
        by_mni[x["mni"]].append(x)
    drop = set()
    for group in by_mni.values():
        if len(group) < 2:
            continue
        heard = lambda x: round(sounds_like(x["en"], x["mni"]), 2)
        group = sorted(group, key=lambda x: (heard(x), x["dice"]), reverse=True)
        if heard(group[0]) < 0.6:
            group.sort(key=lambda x: (not x["en"][0].isupper(), x["dice"]), reverse=True)
        keep = group[0]
        k = keep["en"].lower()
        for x in group[1:]:
            o = x["en"].lower()
            if o.startswith(k[:max(3, len(k) - 2)]) or k.startswith(o[:max(3, len(o) - 2)]):
                continue
            A, B = en_sents[k], en_sents[o]
            if len(A & B) >= 0.5 * min(len(A), len(B)):
                drop.add(id(x))
    return [x for x in entries if id(x) not in drop]


_LONSUM_THEN_VOWEL = re.compile("[\uabdb-\uabe2][\uabe3-\uabea]")


def well_formed(mni: str) -> bool:
    """False for a word with a vowel sign on a lonsum (final) letter, which has no vowel: BPCC has a few
    (ꯃꯥꯜꯦꯝ for ꯃꯥꯂꯦꯝ, ꯗꯤꯐꯦꯟꯦꯁꯃꯦꯟ for defenseman). The apun after a lonsum letter is left alone: BPCC
    writes final clusters that way (ꯐꯤꯜ꯭ꯝ, film, 111 times)."""
    return not _LONSUM_THEN_VOWEL.search(mni)


DRILL_ASK = ["Write these words in Manipuri (Meetei Mayek):", "Give the Meetei Mayek for each of these words:",
             "How are these written in Meitei Mayek?", "Translate these words into Manipuri (Meetei Mayek), one per line:"]


def drill(entries: list[dict], dose: int, per_row: int = 8, seed: int = 0) -> list[tuple[str, str]]:
    """Every entry `dose` times, `per_row` to a question, in a new order each round: the English words
    numbered, and the answer only the Mayek, under the same numbers. This is how pilot arm J drilled them:
    arm I found six drills enough for a word to turn up in translations of new sentences, and its
    "word: Mayek" answers leaked into other answers. Returns (question, answer) pairs."""
    rng, out = random.Random(seed), []
    for rep in range(dose):
        order = entries[:]
        random.Random(seed + rep + 1).shuffle(order)
        for i in range(0, len(order), per_row):
            chunk = order[i:i + per_row]
            q = "\n".join(f"{n}. {x['en']}" for n, x in enumerate(chunk, 1))
            a = "\n".join(f"{n}. {x['mni']}" for n, x in enumerate(chunk, 1))
            out.append((f"{rng.choice(DRILL_ASK)}\n\n{q}", a))
    return out


if __name__ == "__main__":
    pairs = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
    out = mine(pairs, sound="--sound" in sys.argv)
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(len(out), "entries ->", sys.argv[2])
