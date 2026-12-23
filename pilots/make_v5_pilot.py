"""Arms O and Q: arm A's trained questions with v5's own seed rows in place of v4's.

O   Every arm before O took its seed rows from v4's training data, so none of them trained the questions
    v5's seed adds, such as the informal ꯅꯪ ꯀꯅꯥꯅꯣ? and ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ? (chat_seed.NATIVE_Q), and every
    arm answered those wrongly. Nor did they have v5's other seed changes: answers that open "No," with ꯅꯠꯇꯦ,
    the spelling fixes (--fix-spelling) and the reworded questions (--reword). O trains train_A less its 28
    v4 seed rows, plus every chat_seed, seed_pivot, chat_contrast and chat_casual row of a v5 build: the seed
    as v5 has it, with arms K-N's kinds of rows built from it. Does that seed teach the questions it adds,
    keep what K-N found, and cost anything elsewhere? v5's rewordings come from the same lexicon as the
    tests' new forms, so some of those are among O's training questions; the report keeps them apart.
Q   O with one chat question in four retyped in the web spelling, where that changes it (446 of 3,081):
    the seed rows from a v5 build with --web-spelling 0.25, and the same pass here over A's chat_mni and
    wiki_qa rows. O, whose seed has no
    ꯅꯉ, read ꯅꯉꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ? (what is your name?) as "what is my name?", though the Manipuri Wikipedia
    writes ꯅꯉꯒꯤ more often than ꯅꯪꯒꯤ. Does Q read questions written that way, MayekQA's among them
    (bench/mayekqa_web.jsonl), and what does it cost?

  python -m data_pipeline.build_chat --base $MM_DATA/sft/sft_v3_nollama.jsonl --out $PILOT_OUT/sft_v5_O.jsonl \\
      --reword 0.5 --seed-think --pivot-frac 0.4 --contrast 96 --casual 112 --fix-spelling
  python pilots/make_v5_pilot.py O     # train_O.jsonl from $PILOT_OUT/sft_v5_O.jsonl
  python -m data_pipeline.build_chat ... (the same) --out $PILOT_OUT/sft_v5_Q.jsonl --web-spelling 0.25
  python pilots/make_v5_pilot.py Q     # train_Q.jsonl from $PILOT_OUT/sft_v5_Q.jsonl
"""
import collections
import json
import random
import sys

from paths import OUT
from data_pipeline.build_chat import web_questions
from data_pipeline.paraphrase import load_web_spellings

ARM = sys.argv[1] if len(sys.argv) > 1 else "O"
WEB = {"O": 0.0, "Q": 0.25}[ARM]
SEED = ("chat_seed", "seed_pivot", "chat_contrast", "chat_casual")


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


base = [r for r in load(OUT / "train_A.jsonl") if r["source"] != "chat_seed"]
if WEB:
    stats = collections.Counter()
    web_questions(base, WEB, load_web_spellings(), random.Random(6), stats)
    print("A's rows in the web spelling:", dict(stats))
seed = [{k: r[k] for k in ("prompt", "completion", "source")} for r in load(OUT / f"sft_v5_{ARM}.jsonl") if r["source"] in SEED]
rows = base + seed
with open(OUT / f"train_{ARM}.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"train_{ARM}: {len(rows)} rows", dict(collections.Counter(r["source"] for r in rows)))
