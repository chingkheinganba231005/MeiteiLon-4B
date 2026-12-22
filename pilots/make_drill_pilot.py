"""Drill arm (J) of the pilot: train_A's 1,000 rows plus the whole glossary drilled as often as the dose
test (arm I) says it takes, every word eight times.

Arm I found that two drills do nothing, while six or sixteen make the model use the word when it translates a
sentence it has never seen. J asks whether that holds when all 3,500 words are drilled at once, whether it
reaches the answers to MayekQA's questions, and what it does to everything else.

Arms H and I wrote "Paris: ꯄꯦꯔꯤꯁ" in their answers, and I then wrote English words in some of its own answers
("map: ꯃꯦꯞ"). Here the words are numbered in the question and the answer gives only the Mayek, under the same
numbers.

Kept out, so that the tests can tell drilled words from the rest: glossary_test.json's 300 held words, the
104 words of the dose test that arm I saw 0 times, the answer words of glossary_split.json's held half of
MayekQA, every other MayekQA answer word, and the names test. The drilled half of MayekQA's answer words is
drilled, as in H, except Einstein, which the names test keeps out (in H too). Needs make_glossary_pilot.py and
make_dose_pilot.py to have run.
  python pilots/make_drill_pilot.py     # train_J.jsonl, drill_words.json
"""
import json
import random

from paths import MM_DATA, NAMES, OUT, REPO
from data_pipeline.glossary import EN_WORD, mine
from training.chat_format import IM_END, render_prompt

ASK = ["Write these words in Manipuri (Meetei Mayek):", "Give the Meetei Mayek for each of these words:",
       "How are these written in Meitei Mayek?", "Translate these words into Manipuri (Meetei Mayek), one per line:"]
PER_ROW = 8
DOSE = 8
key = lambda w: w.lower()

pairs = [json.loads(l) for l in open(MM_DATA / "parallel" / "bpcc_train.jsonl", encoding="utf-8")]
gloss = [x for x in mine(pairs) if x["dice"] >= 0.6 and x["en_sents"] >= 6]
by_en = {key(x["en"]): x for x in gloss}

S = json.load(open(NAMES, encoding="utf-8"))
names_en = {key(w) for x in S["test"] + S["test_translit"] for w in EN_WORD.findall(x["en"])}
names_mni = {w for x in S["test"] + S["test_translit"] for w in x["mni"].split()}

split = json.load(open(OUT / "glossary_split.json", encoding="utf-8"))
# Einstein is in the drilled half but also in the names test, so neither H nor J drills it
drilled_words = set(split["drilled_entries"]) - names_en
held_words = {w for ws in split["held"].values() for w in ws}
items = [json.loads(l) for l in open(REPO / "bench" / "mayekqa.jsonl", encoding="utf-8")]
other_qa = {key(w) for x in items for g in x.get("gold_en") or [] for w in EN_WORD.findall(g)} - drilled_words
held_mni = {by_en[w]["mni"] for w in held_words if w in by_en}

test = json.load(open(OUT / "glossary_test.json", encoding="utf-8"))
dose = json.load(open(OUT / "dose_test.json", encoding="utf-8"))
kept_out = {key(x["en"]) for x in test["held"]} | {key(x["en"]) for x in dose if x["dose"] == 0}

train = [x for x in gloss if key(x["en"]) not in names_en | other_qa | kept_out
         and x["mni"] not in names_mni | held_mni]
train_keys = {key(x["en"]) for x in train}
assert drilled_words <= train_keys, drilled_words - train_keys
assert not train_keys & (held_words | kept_out)

rng = random.Random(0)
rows = []
for rep in range(DOSE):
    order = train[:]
    random.Random(rep + 1).shuffle(order)
    for i in range(0, len(order), PER_ROW):
        chunk = order[i:i + PER_ROW]
        q = "\n".join(f"{n}. {x['en']}" for n, x in enumerate(chunk, 1))
        a = "\n".join(f"{n}. {x['mni']}" for n, x in enumerate(chunk, 1))
        rows.append({"prompt": render_prompt([{"role": "user", "content": f"{rng.choice(ASK)}\n\n{q}"}], think=False),
                     "completion": a + IM_END, "source": "glossary"})
n_drill = len(rows)
rows += [json.loads(l) for l in open(OUT / "train_A.jsonl", encoding="utf-8")]
rng.shuffle(rows)
with open(OUT / "train_J.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
json.dump({"dose": DOSE, "drilled": sorted(train_keys)}, open(OUT / "drill_words.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=0)

seen = {}
for r in rows:
    if r["source"] == "glossary":
        for line in r["prompt"].split("\n\n", 1)[1].split("<|im_end|>")[0].split("\n"):
            w = key(line.split(". ", 1)[1])
            seen[w] = seen.get(w, 0) + 1
assert set(seen) == train_keys and set(seen.values()) == {DOSE}, "every word drilled exactly DOSE times"
print(f"{len(train)} words drilled {DOSE} times ({len(drilled_words)} MayekQA answer words), {n_drill} drill rows "
      f"+ {len(rows) - n_drill} chat rows = {len(rows)} -> {OUT / 'train_J.jsonl'}")
