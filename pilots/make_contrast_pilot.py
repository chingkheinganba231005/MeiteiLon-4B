"""Contrast arms of the pilot, made from v4's own seed rows with build_chat's --contrast rows:

K   train_A's 1,000 rows plus the eight who-am-I and eight who-made-you questions with each of their answers
    twice more (96 rows), and 96 two-turn chats that ask two of the three "who" questions (the assistant's
    name, the user's, who made it), 16 in each order.
M   K's rows plus, for each of the 80 that end in a who-am-I question, the same question after the user has
    given a name (the first exchange of one of v4's Mayek name dialogs, in turn), answered with that name,
    and 32 chats that ask the assistant's name or who made it after one.

v4 answers "ꯑꯩ ꯀꯅꯥꯅꯣ?" (who am I?), "ꯑꯩꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?" (what is my name?) and "ꯅꯍꯥꯛꯄꯨ ꯀꯅꯥꯅ ꯁꯦꯝꯈꯤꯕꯅꯣ?" (who made
you?) with its own name. K asks whether these rows teach the difference without new text, on questions it has
not seen (pilots/eval_contrast.py), and what they cost elsewhere. K learned to say it does not know the user
even after the user had given a name; M adds the rows that show that case. None of eval_contrast.py's
questions or new-name chats is in either set except those v4 trained on.
  python pilots/make_contrast_pilot.py [M|K]     # train_M.jsonl (the default) or train_K.jsonl
"""
import json
import random
import re
import sys

from paths import OUT, SFT_V4
from data_pipeline.build_chat import CONTRAST, contrast_rows, user_text
from eval_contrast import items

N = 96
ARM = sys.argv[1] if len(sys.argv) > 1 else "M"
assert ARM in ("K", "M"), ARM

seed = []
for path in (SFT_V4, str(SFT_V4).replace(".jsonl", ".val.jsonl")):
    with open(path, encoding="utf-8") as f:
        seed += [r for r in map(json.loads, f) if r.get("id", "").startswith(tuple(p for _, p, _ in CONTRAST))
                 or re.fullmatch(r"seed-dialog-\d+-\w+-m", r.get("id", ""))]
new = [{"prompt": r["prompt"], "completion": r["completion"], "source": "contrast"}
       for r in contrast_rows(seed, N, random.Random(3), told=ARM == "M", places=False)]   # as K and M ran
rows = new + [json.loads(line) for line in open(OUT / "train_A.jsonl", encoding="utf-8")]

its, _ = items()
held = {x["q"] for x in its if x["group"].endswith("_new") and x["group"] != "told_new"}
held |= {x["msgs"][0]["content"] for x in its if x["group"] in ("told_new", "after_name")}   # there the name is new
asked = {t.split("<|im_end|>")[0] for r in rows for t in r["prompt"].split("<|im_start|>user\n")[1:]}
assert not held & asked, held & asked
assert all(user_text(r["prompt"]) in {x["q"] for x in its if x["group"].endswith("_trained")} for r in new)

random.Random(0).shuffle(rows)
with open(OUT / f"train_{ARM}.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"{len(new)} contrast rows ({sum(r['prompt'].count('<|im_start|>user') == 2 for r in new)} two-turn) "
      f"+ {len(rows) - len(new)} chat rows = {len(rows)} -> {OUT / f'train_{ARM}.jsonl'}")
