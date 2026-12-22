"""Sound-spelling arm (F) of the pilot: train_C (A + 1,600 name translation rows) plus 2,000 rows that write
Mayek in Latin letters by sound (mayek/romanize.py): 1,000 Manipuri Wikipedia titles and 1,000 short BPCC
phrases, none containing a test name or a MayekQA entity. F against C asks whether teaching the sound of
each letter helps the model read names it has not seen, on top of the name pairs themselves."""
import json, random

from paths import MM_DATA, NAMES, OUT
from mayek.romanize import romanize
from training.chat_format import IM_END, render_prompt

ASK = ["Write this in Latin letters, the way it sounds:", "How is this read? Write it in English letters:",
       "Spell this Meetei Mayek out in Latin letters:", "Write the sound of this in Roman letters:"]
S = json.load(open(NAMES, encoding="utf-8"))
avoid = {x["mni"] for k in ("test", "test_translit", "mayekqa_entities") for x in S[k]}
rng = random.Random(0)
titles = sorted({x["mni"] for x in S["train"] + S["train_translit"]} - avoid)
rng.shuffle(titles)
phrases = []
for line in open(MM_DATA / "parallel" / "bpcc_train.jsonl", encoding="utf-8"):
    w = json.loads(line)["mni"].split()
    if len(w) >= 2:
        k = rng.randint(2, min(6, len(w)))
        i = rng.randint(0, len(w) - k)
        p = " ".join(w[i:i + k]).strip(" ,;:")
        if not any(a in p for a in avoid) and all("\uabc0" <= c <= "\uabff" or c in " ," for c in p):
            phrases.append(p)
rng.shuffle(phrases)
src = titles[:1000] + list(dict.fromkeys(phrases))[:1000]
rows = [{"prompt": render_prompt([{"role": "user", "content": f"{rng.choice(ASK)}\n\n{t}"}], think=False),
         "completion": romanize(t) + IM_END, "source": "sound"} for t in src]
rows += [json.loads(l) for l in open(OUT / "train_C.jsonl", encoding="utf-8")]
rng.shuffle(rows)
with open(OUT / "train_F.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(titles), "titles,", len(phrases), "phrases;", len(rows), "rows ->", OUT / "train_F.jsonl")
