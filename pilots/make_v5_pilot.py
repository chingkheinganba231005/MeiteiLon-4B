"""Arm O: arm A's trained questions with v5's own seed rows in place of v4's.

Every arm before O took its seed rows from v4's training data, so none of them trained the questions v5's
seed adds, such as the informal ꯅꯪ ꯀꯅꯥꯅꯣ? and ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ? (chat_seed.NATIVE_Q), and every arm
answered those wrongly. Nor did they have v5's other seed changes: answers that open "No," with ꯅꯠꯇꯦ, the
spelling fixes (--fix-spelling) and the reworded questions (--reword). O trains train_A less its 28 v4 seed
rows, plus every chat_seed, seed_pivot, chat_contrast and chat_casual row of a v5 build: the seed as v5 has
it, with arms K-N's kinds of rows built from it. Does that seed teach the questions it adds, keep what K-N
found, and cost anything elsewhere? v5's rewordings come from the same lexicon as the tests' new forms, so
some of those are among O's training questions; the report keeps them apart from the rest.

  python -m data_pipeline.build_chat --base $MM_DATA/sft/sft_v3_nollama.jsonl --out $PILOT_OUT/sft_v5_O.jsonl \\
      --reword 0.5 --seed-think --pivot-frac 0.4 --contrast 96 --casual 112 --fix-spelling
  python pilots/make_v5_pilot.py [V5.jsonl]     # train_O.jsonl; V5.jsonl defaults to $PILOT_OUT/sft_v5_O.jsonl
"""
import collections
import json
import sys

from paths import OUT

SEED = ("chat_seed", "seed_pivot", "chat_contrast", "chat_casual")
src = sys.argv[1] if len(sys.argv) > 1 else OUT / "sft_v5_O.jsonl"
base = [json.loads(line) for line in open(OUT / "train_A.jsonl", encoding="utf-8")]
v5 = [json.loads(line) for line in open(src, encoding="utf-8")]
seed = [{k: r[k] for k in ("prompt", "completion", "source")} for r in v5 if r["source"] in SEED]
rows = [r for r in base if r["source"] != "chat_seed"] + seed
with open(OUT / "train_O.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"train_O: {len(rows)} rows", dict(collections.Counter(r["source"] for r in rows)))
