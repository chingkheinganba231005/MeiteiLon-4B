"""Casual arm (L) of the pilot: train_K's 1,192 rows plus build_chat's --casual rows, made from v4's own seed
rows: the 54 Mayek small-talk questions with each of their answers twice more (95 pairs, 190 rows), and 112
two-turn chats in which small talk follows its context, 8 for each of the 14 follow-ups in CASUAL_FLOWS:
after a greeting, after "how are you?", or after a general-knowledge question and its answer.

v4 answers "ꯊꯥꯀ꯭ꯌꯨ꯫" (thank you), "ꯑꯣꯛꯏ꯫" (okay) and "ꯕꯥꯏ꯫" (bye) with "ꯍꯦꯂꯣ!" (hello!), though it trained on
each. L asks whether these rows teach the model to tell small talk apart, on forms and chats it has not seen
(pilots/eval_casual.py), and what they cost elsewhere; against K, which has everything else L has. None of
eval_casual.py's new forms is in train_L, nor any of its chats.
  python pilots/make_casual_pilot.py     # train_L.jsonl
"""
import json
import random

from paths import OUT, SFT_V4
from data_pipeline.build_chat import casual_rows, user_text
from eval_casual import items

N = 112

seed = []
for path in (SFT_V4, str(SFT_V4).replace(".jsonl", ".val.jsonl")):
    with open(path, encoding="utf-8") as f:
        seed += [r for r in map(json.loads, f) if r.get("id", "").startswith(("seed-smalltalk-", "seed-general-"))]
new = [{"prompt": r["prompt"], "completion": r["completion"], "source": "casual"}
       for r in casual_rows(seed, N, random.Random(4))]
rows = new + [json.loads(line) for line in open(OUT / "train_K.jsonl", encoding="utf-8")]

its, _ = items()
held = {x["q"] for x in its if x["group"].endswith("_new")}
asked = {t.split("<|im_end|>")[0] for r in rows for t in r["prompt"].split("<|im_start|>user\n")[1:]}
assert not held & asked, held & asked
firsts = {user_text(r["prompt"].split("<|im_start|>assistant", 1)[0]) for r in rows
          if r["prompt"].count("<|im_start|>user") > 1}
assert not {x["msgs"][0]["content"] for x in its if x["group"] == "chat_trained"} & firsts
assert all(user_text(r["prompt"]) in {x["q"] for x in its if x["group"] == "alone_trained"} for r in new)

random.Random(0).shuffle(rows)
with open(OUT / "train_L.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"{len(new)} casual rows ({sum(r['prompt'].count('<|im_start|>user') == 2 for r in new)} two-turn) "
      f"+ {len(rows) - len(new)} rows of train_K = {len(rows)} -> {OUT / 'train_L.jsonl'}")
