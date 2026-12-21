"""Reading arm (E) of the pilot: train_A's 1,000 rows plus 2,000 Meitei Mayek -> English rows from BPCC,
which v4 trained on already (1,000 everyday requests and questions, 1,000 other short sentences). Does one
more pass at reading lift how well v4 reads MayekQA's questions in its thinking?"""
import json, random

from paths import MM_DATA, OUT, REPO
from data_pipeline.build_chat import mt_instruction
from training.chat_format import IM_END, render_prompt

qa = [json.loads(l) for l in open(REPO / "bench" / "mayekqa.jsonl", encoding="utf-8")]
grams = lambda t, n=6: {tuple(t.split()[i:i + n]) for i in range(max(0, len(t.split()) - n + 1))}  # noqa: E731
held = set().union(*(grams(x["q_mni"]) | grams(x["q_en"].lower()) for x in qa))
pairs = [json.loads(l) for l in open(MM_DATA / "parallel" / "bpcc_train.jsonl", encoding="utf-8")]
ok = lambda p: 15 <= len(p["en"]) <= 150 and not (grams(p["mni"]) | grams(p["en"].lower())) & held  # noqa: E731
rng = random.Random(0)
daily = rng.sample([p for p in pairs if p["source"] == "bpcc_h_daily" and ok(p)], 1000)
other = rng.sample([p for p in pairs if p["source"] != "bpcc_h_daily" and ok(p)], 1000)
rows = [{"prompt": render_prompt([{"role": "user", "content": f"{mt_instruction('mt_mni2en', rng)}\n\n{p['mni']}"}], think=False),
         "completion": p["en"] + IM_END, "source": "read_" + p["source"]} for p in daily + other]
rows += [json.loads(l) for l in open(OUT / "train_A.jsonl", encoding="utf-8")]
rng.shuffle(rows)
with open(OUT / "train_E.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), "rows ->", OUT / "train_E.jsonl")
