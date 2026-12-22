"""Glossary arm (H) of the pilot: train_A's 1,000 rows plus English-to-Mayek glossary rows mined from BPCC
(`data_pipeline/glossary.py`), eight words to a row, every word twice in different rows.

The pilots found that the model loses answers it already has in English because it cannot write the word
in Mayek, even when BPCC, which it trained on, writes the word the same way many times. H asks whether
drilling the words on their own makes the model write them in its answers.

To tell that apart from drilling the test, MayekQA's knowledge questions whose answer words are in the
glossary (number answers aside) are split at random into two halves: the words of the "drilled" half go
into the training rows, those of the "held" half are kept out. Names in the names test are kept out too. Also writes
glossary_test.json: 300 trained and 300 held-out glossary words, for pilots/eval_glossary.py.
  python pilots/make_glossary_pilot.py     # train_H.jsonl, glossary_split.json, glossary_test.json
"""
import json
import random
import re

from paths import MM_DATA, NAMES, OUT, REPO
from data_pipeline.glossary import EN_WORD, STOP, mine
from training.chat_format import IM_END, render_prompt

ASK = ["Write these words in Manipuri (Meetei Mayek):", "Give the Meetei Mayek for each of these words:",
       "How are these written in Meitei Mayek?", "Translate these words into Manipuri (Meetei Mayek), one per line:"]
PER_ROW = 8
KNOW = ("general", "manipur")

pairs = [json.loads(l) for l in open(MM_DATA / "parallel" / "bpcc_train.jsonl", encoding="utf-8")]
gloss = [x for x in mine(pairs) if x["dice"] >= 0.6 and x["en_sents"] >= 6]
key = lambda w: w.lower()

# names test: none of its words, either side
S = json.load(open(NAMES, encoding="utf-8"))
names_en = {key(w) for x in S["test"] + S["test_translit"] for w in EN_WORD.findall(x["en"])}
names_mni = {w for x in S["test"] + S["test_translit"] for w in x["mni"].split()}

# MayekQA: the knowledge questions whose answer words have glossary entries, split in two at random
items = [json.loads(l) for l in open(REPO / "bench" / "mayekqa.jsonl", encoding="utf-8")]
by_en = {key(x["en"]): x for x in gloss}
qa_words = {}
for x in items:
    # number answers are written in digits and nearly always right, so they are left out of the split
    if x["cat"] in KNOW and not any(re.search(r"\d", g) for g in x.get("gold_en") or []):
        ws = {key(w) for g in x.get("gold_en") or [] for w in EN_WORD.findall(g)} - STOP
        ws = {w for w in ws if w in by_en}
        if ws:
            qa_words[x["id"]] = sorted(ws)
rng = random.Random(0)
ids = sorted(qa_words)
rng.shuffle(ids)
drilled, held = sorted(ids[: len(ids) // 2]), sorted(ids[len(ids) // 2:])
held_words = {w for i in held for w in qa_words[i]}
drilled_words = {w for i in drilled for w in qa_words[i]} - held_words

# every other MayekQA answer word stays out as well, so that only the drilled half is drilled
other_qa = {key(w) for x in items for g in x.get("gold_en") or [] for w in EN_WORD.findall(g)} - drilled_words
held_mni = {by_en[w]["mni"] for w in held_words}
usable = [x for x in gloss if key(x["en"]) not in names_en | other_qa and x["mni"] not in names_mni | held_mni]
rng.shuffle(usable)
reliable = [x for x in usable if x["dice"] >= 0.7 and x["en_sents"] >= 10 and key(x["en"]) not in drilled_words]
test_held = reliable[:300]
held_keys = {key(x["en"]) for x in test_held}
train = [x for x in usable if key(x["en"]) not in held_keys]
test_trained = [x for x in train if key(x["en"]) not in drilled_words and x["dice"] >= 0.7 and x["en_sents"] >= 10][:300]

rows = []
for rep in range(2):
    order = train[:]
    random.Random(rep + 1).shuffle(order)
    for i in range(0, len(order), PER_ROW):
        chunk = order[i:i + PER_ROW]
        q = "\n".join(x["en"] for x in chunk)
        a = "\n".join(f"{x['en']}: {x['mni']}" for x in chunk)
        rows.append({"prompt": render_prompt([{"role": "user", "content": f"{rng.choice(ASK)}\n\n{q}"}], think=False),
                     "completion": a + IM_END, "source": "glossary"})
n_gloss = len(rows)
rows += [json.loads(l) for l in open(OUT / "train_A.jsonl", encoding="utf-8")]
rng.shuffle(rows)
with open(OUT / "train_H.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
json.dump({"drilled": {i: qa_words[i] for i in drilled}, "held": {i: qa_words[i] for i in held},
           "drilled_entries": {w: by_en[w]["mni"] for w in sorted(drilled_words)}},
          open(OUT / "glossary_split.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump({"trained": test_trained, "held": test_held}, open(OUT / "glossary_test.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(f"{len(gloss)} glossary words, {len(train)} trained ({len(drilled_words)} MayekQA answer words from "
      f"{len(drilled)} questions; {len(held)} questions held), {n_gloss} glossary rows, {len(rows)} rows "
      f"-> {OUT / 'train_H.jsonl'}")
assert not re.search(r"\b(" + "|".join(map(re.escape, sorted(held_words))) + r")\b",
                     "\n".join(r["completion"] for r in rows if r["source"] == "glossary"), re.I)
