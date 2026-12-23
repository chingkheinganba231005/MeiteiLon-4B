"""Casual arms of the pilot, made from v4's own seed rows with build_chat's --casual rows:

L   train_K's 1,192 rows plus the 54 Mayek small-talk questions with each of their answers twice more (95
    pairs, 190 rows), and 112 two-turn chats in which small talk follows its context, 8 for each of the 14
    follow-ups in CASUAL_FLOWS: after a greeting, after "how are you?", or after a general-knowledge question
    and its answer.
N   train_M's 1,304 rows plus L's 302, and 56 chats that ask a your-name question and "how are you?" or
    "what are you doing?", 14 in each order.

v4 answers "ꯊꯥꯀ꯭ꯌꯨ꯫" (thank you), "ꯑꯣꯛꯏ꯫" (okay) and "ꯕꯥꯏ꯫" (bye) with "ꯍꯦꯂꯣ!" (hello!), though it trained on
each. L asks whether these rows teach the model to tell small talk apart, on forms and chats it has not seen
(pilots/eval_casual.py), and what they cost elsewhere; against K, which has everything else L has. L then
answered "ꯅꯍꯥꯛ ꯀꯔꯤꯅꯣ?" (what are you?) as "how are you?"; N adds the chats that ask both, on top of M's
told-name rows, as v5 would have them. None of eval_casual.py's new forms or chats is in either set, nor
any of eval_contrast.py's new questions or new-name chats.
  python pilots/make_casual_pilot.py [N|L]     # train_N.jsonl (the default) or train_L.jsonl
"""
import json
import random
import sys

from paths import OUT, SFT_V4
from data_pipeline.build_chat import CONTRAST, casual_rows, user_text
from eval_casual import items
import eval_contrast

N = 112
ARM = sys.argv[1] if len(sys.argv) > 1 else "N"
assert ARM in ("L", "N"), ARM
BASE = {"L": "K", "N": "M"}[ARM]

kinds = ("seed-smalltalk-", "seed-general-") + ((CONTRAST[0][1],) if ARM == "N" else ())
seed = []
for path in (SFT_V4, str(SFT_V4).replace(".jsonl", ".val.jsonl")):
    with open(path, encoding="utf-8") as f:
        seed += [r for r in map(json.loads, f) if r.get("id", "").startswith(kinds)]
new = [{"prompt": r["prompt"], "completion": r["completion"], "source": "casual"}
       for r in casual_rows(seed, N, random.Random(4), who=ARM == "N")]
rows = new + [json.loads(line) for line in open(OUT / f"train_{BASE}.jsonl", encoding="utf-8")]

its, _ = items()
cits, _ = eval_contrast.items()
held = {x["q"] for x in its if x["group"].endswith("_new")}
held |= {x["q"] for x in cits if x["group"].endswith("_new") and x["group"] != "told_new"}
held |= {x["msgs"][0]["content"] for x in cits if x["group"] in ("told_new", "after_name")}
asked = {t.split("<|im_end|>")[0] for r in rows for t in r["prompt"].split("<|im_start|>user\n")[1:]}
assert not held & asked, held & asked
firsts = {user_text(r["prompt"].split("<|im_start|>assistant", 1)[0]) for r in rows
          if r["prompt"].count("<|im_start|>user") > 1}
assert not {x["msgs"][0]["content"] for x in its if x["group"] == "chat_trained"} & firsts
trained = {x["q"] for x in its if x["group"] == "alone_trained"} | {x["q"] for x in cits if x["group"] == "yours_trained"}
assert all(user_text(r["prompt"]) in trained for r in new)

random.Random(0).shuffle(rows)
with open(OUT / f"train_{ARM}.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"{len(new)} casual rows ({sum(r['prompt'].count('<|im_start|>user') == 2 for r in new)} two-turn) "
      f"+ {len(rows) - len(new)} rows of train_{BASE} = {len(rows)} -> {OUT / f'train_{ARM}.jsonl'}")
