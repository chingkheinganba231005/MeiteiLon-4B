"""Names arm (C) of the pilot: train_A's 1,000 rows plus 1,600 one-name translation rows from Manipuri
Wikipedia title pairs (sound-alike spellings; MayekQA's entities and the names test left out), 800 each
way, each name used once, instructions drawn from the SFT mixture's wordings."""
import json, random

from paths import NAMES, OUT
from data_pipeline.build_chat import mt_instruction
from training.chat_format import IM_END, render_prompt

S = json.load(open(NAMES, encoding="utf-8"))
test = {x["en"].lower() for x in S["test"] + S["test_translit"]} | {x["mni"] for x in S["test"] + S["test_translit"]}
held = {x["en"].lower() for x in S["mayekqa_entities"]} | {x["mni"] for x in S["mayekqa_entities"]}
pairs = [x for x in S["train_translit"] if x["en"].lower() not in test | held and x["mni"] not in test | held]
rng = random.Random(0)
rng.shuffle(pairs)
rows = []
for i, x in enumerate(pairs[:1600]):
    task, src, tgt = ("mt_en2mni", x["en"], x["mni"]) if i < 800 else ("mt_mni2en", x["mni"], x["en"])
    rows.append({"prompt": render_prompt([{"role": "user", "content": f"{mt_instruction(task, rng)}\n\n{src}"}], think=False),
                 "completion": tgt + IM_END, "source": "names_" + task})
rows += [json.loads(l) for l in open(OUT / "train_A.jsonl", encoding="utf-8")]
rng.shuffle(rows)
with open(OUT / "train_C.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(pairs), "usable pairs;", len(rows), "rows ->", OUT / "train_C.jsonl")
