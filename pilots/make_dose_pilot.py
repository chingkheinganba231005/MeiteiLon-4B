"""Dose test (arm I) of the pilot: how many times must the model see a glossary word before it writes it
right, alone and inside a sentence it has never seen?

Arm H drilled 3,631 glossary words twice each and moved the 300 trained test words from 9% right (arm A)
to 11%. Here the test words are the glossary words that BPCC's held-out sentences (bpcc_val.jsonl) use the
same way: the English word is in the sentence and the reference translation writes the glossary's Mayek
word (bare or with a case ending). They are split at random, balanced by how often BPCC has them, into
four groups seen 0, 2, 6 and 16 times, eight words to a row as in H. 300 of train_A's rows go in as well,
so the run still sees ordinary chat. Names-test words and MayekQA answer words stay out.

The group seen 0 times shows what the run does to words it does not drill. Each word is tested alone and
inside its held-out sentence (pilots/eval_dose.py).
  python pilots/make_dose_pilot.py     # train_I.jsonl, dose_test.json
"""
import json
import random

from paths import MM_DATA, NAMES, OUT, REPO
from data_pipeline.glossary import EN_WORD, MNI_WORD, SUFFIXES, mine
from training.chat_format import IM_END, render_prompt

ASK = ["Write these words in Manipuri (Meetei Mayek):", "Give the Meetei Mayek for each of these words:",
       "How are these written in Meitei Mayek?", "Translate these words into Manipuri (Meetei Mayek), one per line:"]
PER_ROW = 8
DOSES = (0, 2, 6, 16)
CHAT_ROWS = 300
MAX_WORDS = 30          # longest test sentence, in English words
key = lambda w: w.lower()


def has(text, mni):
    return any(w == mni or (w.startswith(mni) and w[len(mni):] in SUFFIXES) for w in MNI_WORD.findall(text))


pairs = [json.loads(l) for l in open(MM_DATA / "parallel" / "bpcc_train.jsonl", encoding="utf-8")]
gloss = {key(x["en"]): x for x in mine(pairs) if x["dice"] >= 0.6 and x["en_sents"] >= 6 and len(x["mni"]) >= 3}

S = json.load(open(NAMES, encoding="utf-8"))
names_en = {key(w) for x in S["test"] + S["test_translit"] for w in EN_WORD.findall(x["en"])}
items = [json.loads(l) for l in open(REPO / "bench" / "mayekqa.jsonl", encoding="utf-8")]
qa_en = {key(w) for x in items for g in x.get("gold_en") or [] for w in EN_WORD.findall(g)}

# for each usable word, the shortest held-out sentence whose reference writes it the glossary's way
val = [json.loads(l) for l in open(MM_DATA / "parallel" / "bpcc_val.jsonl", encoding="utf-8")]
val = [v for v in val if len(v["en"].split()) <= MAX_WORDS]
sent = {}
for v in sorted(val, key=lambda v: len(v["en"])):
    for w in {key(t) for t in EN_WORD.findall(v["en"])}:
        if w in gloss and w not in sent and w not in names_en | qa_en and has(v["mni"], gloss[w]["mni"]):
            sent[w] = v

# four groups balanced by BPCC frequency: sort by it, then deal each run of four at random
words = sorted(sent, key=lambda w: (gloss[w]["en_sents"], w))
rng = random.Random(0)
group = {}
for i in range(0, len(words), len(DOSES)):
    ds = list(DOSES)
    rng.shuffle(ds)
    for w, d in zip(words[i:i + len(DOSES)], ds):
        group[w] = d

# glossary rows: a word of dose d goes into d different rows
pool = [w for w in words for _ in range(group[w])]
rows = []
rng.shuffle(pool)
while pool:
    chunk, rest = [], []
    for w in pool:
        (rest if w in chunk or len(chunk) == PER_ROW else chunk).append(w)
    pool = rest
    q = "\n".join(gloss[w]["en"] for w in chunk)
    a = "\n".join(f"{gloss[w]['en']}: {gloss[w]['mni']}" for w in chunk)
    rows.append({"prompt": render_prompt([{"role": "user", "content": f"{rng.choice(ASK)}\n\n{q}"}], think=False),
                 "completion": a + IM_END, "source": "glossary"})
n_gloss = len(rows)
chat = [json.loads(l) for l in open(OUT / "train_A.jsonl", encoding="utf-8")]
rows += random.Random(1).sample(chat, CHAT_ROWS)
rng.shuffle(rows)
with open(OUT / "train_I.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

test = [{"en": gloss[w]["en"], "mni": gloss[w]["mni"], "dose": group[w], "en_sents": gloss[w]["en_sents"],
         "dice": gloss[w]["dice"], "sentence": sent[w]["en"], "reference": sent[w]["mni"]} for w in words]
json.dump(test, open(OUT / "dose_test.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
seen = {d: sum(1 for t in test if t["dose"] == d) for d in DOSES}
print(f"{len(test)} test words {seen}, {n_gloss} glossary rows + {CHAT_ROWS} chat rows = {len(rows)} -> "
      f"{OUT / 'train_I.jsonl'}")
text = "\n".join(r["completion"] for r in rows if r["source"] == "glossary")
for t in test:   # every word appears in exactly its dose's number of glossary rows
    assert sum(1 for line in text.split("\n") if line.split(": ")[0] == t["en"]) == t["dose"], t["en"]
