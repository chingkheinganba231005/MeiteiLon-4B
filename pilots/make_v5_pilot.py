"""Arms O, Q, R, S, T, U, V and W: arm A's trained questions with v5's own seed rows in place of v4's.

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
R   O + each of its seed rows whose last question says "you", once more with that question in the other
    register, ꯅꯪꯒꯤ for ꯅꯍꯥꯛꯀꯤ and back (build_chat --register-twins). 46 of the 61 seed questions in O that
    say ꯅꯍꯥꯛ are never asked with ꯅꯪ, and O missed ꯅꯪꯕꯨ ꯀꯩ ꯀꯧꯒꯗꯒꯦ? (what should I call you?) and ꯅꯪꯒꯤ
    ꯁꯦꯝꯁꯥꯕ ꯑꯗꯨ ꯀꯔꯝꯕꯅꯣ? (who made you?). The twins are made here from O's own seed rows, so that R is O and
    the twins and nothing else (a v5 build with the flag shuffles its rows anew).
S   O + Q's 446 retyped questions as new rows (build_chat --web-spelling 0.25 --web-twins): every question
    also as written. Q answered web-spelt questions in the standard spelling where O copied their spellings,
    but kept fewer of the seed's Manipur answers, mostly those it saw fewer times as written. Does S keep
    the first without the second? Its rows are O's and Q's own, so that S is O and Q's retyped rows and
    nothing else.
T   O + R's twins + S's twins, the two together as SFT v5 would have them (a full build also retypes a
    quarter of the register twins). Do both keep their gains side by side, and do S's rows, 27 of which
    repeat a taught Manipur answer, make up for the Manipur answers R lost (32 of 227, O 41, O2 45)?
U   T + each name dialog of the seed 16 times more, with names only the training uses (build_chat
    --told-names 16, 128 rows made here from O's dialog rows). The seed trains each dialog with 8 of its 20
    names, and the who-test's new told chats use others. S gave the name back in 9 of the 16 chats that
    open "ꯑꯩꯉꯣꯟꯗ X ꯀꯧꯔꯛꯎ꯫" (call me X), and answered the rest with a name it had trained or with X cut
    short; O2, O's own rows in another order, did so in 9 as well, O in 14 and M in 15. Told the name any
    other way, O, O2, Q, R and S missed 1 of 200 chats between them. Do more names teach the answer to give
    back whatever name the user gave? pilots/eval_told.py asks it with 25 names no row tells.
V   T + each Mayek name dialog of the seed 32 times more, each time with another rare name (build_chat
    --told-rare 32, 128 rows made here from O's dialog rows): as many rows as U, so trained in U's order. U
    gave the name back after "call me X" in 40 of eval_told.py's 50 chats, as T did, and both missed most
    on rare names whose last letter joins the ending ꯅꯤ in one token (ꯅꯤꯉꯣꯝꯕꯤ, ꯅꯤꯉꯣꯝꯕꯤꯅꯤ): arms O to U gave
    the name back in 60% of those chats and in 92% of the rest. U's names are all common. Do told rows with
    rare names, two in three of that kind, teach the model to give back any name whole?
W   T + 128 of its own rows once more, picked at random: as many rows as U and V, so trained in their order,
    with nothing new. U and V each differ from T in their 128 told rows and in their order, and another
    order alone moved the told-name test as far as any told rows did (O2, O's rows in another order, gave
    back 33 fewer of 80 rare names after "call me X" than O). Against W, U and V show what their told rows
    do with the order held.
Y   V's 128 rows with the same first exchanges and names, each followed by the question of every name dialog
    in turn, its own among them (build_chat --told-rare 32 --told-cross): as many rows as V, so trained in
    its order. Each of the seed's dialogs asks one question after its way of giving the name, and V, with 32
    rows of each, answered "what is my name?" after "call me X" with "you have not told me your name" in all
    12 of eval_told.py's chats, though it gave back more rare names than T after "hello, I am X". Do the
    same rows, with their questions crossed, keep that and lose the rest?

  python -m data_pipeline.build_chat --base $MM_DATA/sft/sft_v3_nollama.jsonl --out $PILOT_OUT/sft_v5_O.jsonl \\
      --reword 0.5 --seed-think --pivot-frac 0.4 --contrast 96 --casual 112 --fix-spelling
  python pilots/make_v5_pilot.py O     # train_O.jsonl from $PILOT_OUT/sft_v5_O.jsonl
  python -m data_pipeline.build_chat ... (the same) --out $PILOT_OUT/sft_v5_Q.jsonl --web-spelling 0.25
  python pilots/make_v5_pilot.py Q     # train_Q.jsonl from $PILOT_OUT/sft_v5_Q.jsonl
  python pilots/make_v5_pilot.py R     # train_R.jsonl from $PILOT_OUT/sft_v5_O.jsonl
  python pilots/make_v5_pilot.py S     # train_S.jsonl from $PILOT_OUT/sft_v5_O.jsonl and sft_v5_Q.jsonl
  python pilots/make_v5_pilot.py T     # train_T.jsonl, the same files
  python pilots/make_v5_pilot.py U     # train_U.jsonl, the same files
  python pilots/make_v5_pilot.py V     # train_V.jsonl, the same files
  python pilots/make_v5_pilot.py W     # train_W.jsonl, the same files
  python pilots/make_v5_pilot.py Y     # train_Y.jsonl, the same files
"""
import collections
import json
import random
import sys

from paths import OUT
from data_pipeline.build_chat import register_twins, told_name_rows, told_rare_rows, web_questions
from data_pipeline.paraphrase import load_web_spellings

ARM = sys.argv[1] if len(sys.argv) > 1 else "O"
WEB = {"O": 0.0, "Q": 0.25, "R": 0.0, "S": 0.25, "T": 0.25, "U": 0.25, "V": 0.25, "W": 0.25, "Y": 0.25}[ARM]
BUILD = {"R": "O", "S": "O", "T": "O", "U": "O", "V": "O", "W": "O", "Y": "O"}.get(ARM, ARM)
SEED = ("chat_seed", "seed_pivot", "chat_contrast", "chat_casual")
TWINS = ("S", "T", "U", "V", "W", "Y")   # the arms with web-spelt questions as new rows


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


base = [r for r in load(OUT / "train_A.jsonl") if r["source"] != "chat_seed"]
if WEB:
    stats = collections.Counter()
    base += web_questions(base, WEB, load_web_spellings(), random.Random(6), stats, add=ARM in TWINS)
    print("A's rows in the web spelling:", dict(stats))
v5 = [r for r in load(OUT / f"sft_v5_{BUILD}.jsonl") if r["source"] in SEED]
if ARM in TWINS:   # Q's seed rows are O's in the same order, a quarter of their questions retyped
    web = [r for r in load(OUT / "sft_v5_Q.jsonl") if r["source"] in SEED]
    assert len(web) == len(v5) and all(a["completion"] == b["completion"] for a, b in zip(v5, web))
    web_twins = [b for a, b in zip(v5, web) if a["prompt"] != b["prompt"]]
    print("web twins of the seed rows:", dict(collections.Counter(r["source"] for r in web_twins)))
told = []
if ARM == "U":   # as a build makes them: from the dialog rows, with the register twins of any that say "you"
    stats = collections.Counter()
    told = told_name_rows(v5, 16, random.Random(8), stats)
    told += register_twins(told, stats)
    print("told-name rows:", dict(stats))
if ARM in ("V", "Y"):   # U's row count, so U's order: the 128 rows of U, with rare names and Mayek only
    stats = collections.Counter()
    told = told_rare_rows(v5, 32, stats, cross=ARM == "Y")
    told += register_twins(told, stats)
    assert len(told) == 128, len(told)
    print("told-name rows:", dict(stats))
if ARM in ("R", "T", "U", "V", "W", "Y"):
    stats = collections.Counter()
    v5 += register_twins(v5, stats)
    print("register twins:", dict(stats))
if ARM in TWINS:
    v5 += web_twins
if ARM == "W":   # U's row count, so U's order: T's rows, then 128 of them again
    told = random.Random(9).sample(base + v5, 128)
v5 += told
seed = [{k: r[k] for k in ("prompt", "completion", "source")} for r in v5]
rows = base + seed
with open(OUT / f"train_{ARM}.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"train_{ARM}: {len(rows)} rows", dict(collections.Counter(r["source"] for r in rows)))
