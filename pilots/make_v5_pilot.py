"""Arms O and P: arm A's trained questions with v5's own seed rows in place of v4's.

O   Every arm before O took its seed rows from v4's training data, so none of them trained the questions v5's
    seed adds, such as the informal ꯅꯪ ꯀꯅꯥꯅꯣ? and ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ? (chat_seed.NATIVE_Q), and every arm
    answered those wrongly. Nor did they have v5's other seed changes: answers that open "No," with ꯅꯠꯇꯦ, the
    spelling fixes (--fix-spelling) and the reworded questions (--reword). O trains train_A less its 28 v4 seed
    rows, plus every chat_seed, seed_pivot, chat_contrast and chat_casual row of a v5 build: the seed as v5 has
    it, with arms K-N's kinds of rows built from it. Does that seed teach the questions it adds, keep what K-N
    found, and cost anything elsewhere? v5's rewordings come from the same lexicon as the tests' new forms, so
    some of those are among O's training questions; the report keeps them apart from the rest.
P   O's rows, and each of their chats that asks for the user's name or place after the user gave it once
    more, with small talk between the two, as a v5 build with --told-talk makes them. Arm N, with the "who"
    rows and the small talk together, gave the name back in 37 of 56 chats (M 49) and answered all 8 "where
    do I live?" with "you have not told me your name". Do these rows bring that back, and at what cost?

  python -m data_pipeline.build_chat --base $MM_DATA/sft/sft_v3_nollama.jsonl --out $PILOT_OUT/sft_v5_O.jsonl \\
      --reword 0.5 --seed-think --pivot-frac 0.4 --contrast 96 --casual 112 --fix-spelling
  python pilots/make_v5_pilot.py O    # train_O.jsonl from $PILOT_OUT/sft_v5_O.jsonl
  python -m data_pipeline.build_chat ... (the same) --out $PILOT_OUT/sft_v5_P.jsonl --told-talk
  python pilots/make_v5_pilot.py P    # train_P.jsonl: train_O.jsonl + those rows of sft_v5_P.jsonl and its .val
"""
import collections
import json
import sys

from paths import OUT

ARM = sys.argv[1] if len(sys.argv) > 1 else "O"
assert ARM in ("O", "P"), ARM
SEED = ("chat_seed", "seed_pivot", "chat_contrast", "chat_casual")


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def without_talk(prompt: str) -> str:
    """The chat as it was before the small talk went in: its second exchange left out."""
    parts = prompt.split("<|im_start|>")
    return "<|im_start|>".join(parts[:3] + parts[5:])


if ARM == "O":
    v5 = load(OUT / "sft_v5_O.jsonl")
    seed = [{k: r[k] for k in ("prompt", "completion", "source")} for r in v5 if r["source"] in SEED]
    rows = [r for r in load(OUT / "train_A.jsonl") if r["source"] != "chat_seed"] + seed
else:
    rows = load(OUT / "train_O.jsonl")
    have = {(r["prompt"], r["completion"]) for r in rows}
    talk = [r for r in load(OUT / "sft_v5_P.jsonl") + load(OUT / "sft_v5_P.val.jsonl")
            if r.get("task", "").endswith("_talk")]
    new = [{k: r[k] for k in ("prompt", "completion", "source")} for r in talk
           if (without_talk(r["prompt"]), r["completion"]) in have]
    print(f"{len(new)} of the build's {len(talk)} rows with small talk have their chat in train_O")
    rows += new
with open(OUT / f"train_{ARM}.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"train_{ARM}: {len(rows)} rows", dict(collections.Counter(r["source"] for r in rows)))
