"""SFT v4 data (data_pipeline/build_chat.py, chat_seed.py) and MayekQA scoring (bench/mayekqa.py)."""
import collections
import glob
import gzip
import json
import re
import os

from bench import mayekqa as Q
from data_pipeline import build_chat as B
from data_pipeline import chat_seed as CS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHAT = os.path.join(ROOT, "data_pipeline", "chat")


def test_fix_mni_spellings():
    assert CS.fix_mni("ꯃꯟꯄꯨꯔꯒꯤ ꯀꯣꯅꯨꯡ ꯏꯝꯐꯜꯅꯤ꯫") == "ꯃꯅꯤꯄꯨꯔꯒꯤ ꯀꯣꯅꯨꯡ ꯏꯝꯐꯥꯜꯅꯤ꯫"
    assert CS.fix_mni("ꯑꯦ. ꯑꯥꯏ. ꯑꯦꯁꯤꯁ꯭ꯇꯦꯟ꯭ꯇ") == "ꯑꯦ.ꯑꯥꯏ. ꯇꯦꯡꯕꯥꯡꯂꯣꯏ"
    assert CS.fix_mni("आकꯁꯥ ꯑꯁꯤ ꯀꯔꯝꯅ ꯍꯤꯒꯣꯛ ꯑꯣꯏꯒꯦ?") == "ꯑꯇꯤꯌꯥ ꯑꯁꯤ ꯀꯔꯝꯅ ꯍꯤꯒꯣꯛ ꯑꯣꯏꯒꯦ?"
    assert CS.has_other_script("ꯑꯩꯒꯤ पाउखुम") and not CS.has_other_script(CS.fix_mni("ꯑꯩꯒꯤ पाउखुम"))


def test_seed_translations_cover_every_string():
    it2 = json.load(open(os.path.join(CHAT, "seed_it2.json"), encoding="utf-8"))
    assert set(CS.english_strings()) <= set(it2)
    rows = B.seed_rows(it2, reps=1)
    tasks = {r["task"] for r in rows}
    assert {"seed_identity", "seed_who_am_i", "seed_dialog", "seed_identity_en"} <= tasks
    for r in rows:
        assert r["prompt"].endswith("<think>\n\n</think>\n\n") and r["completion"].endswith("<|im_end|>")
        assert not CS.has_other_script(r["prompt"] + r["completion"])
    # a name given in the first turn comes back in the answer
    d = [r for r in rows if r["task"] == "seed_dialog" and r["id"].endswith("-m")]
    given = list(CS.NAMES.values()) + list(CS.PLACES.values())
    assert d and all(any(n in r["prompt"] and n in r["completion"] for n in given) for r in d)


def test_seed_think_rows():
    """--seed-think: each Mayek seed question once more with thinking on (pilot arm D); the other rows stay."""
    it2 = json.load(open(os.path.join(CHAT, "seed_it2.json"), encoding="utf-8"))
    plain, both = B.seed_rows(it2, reps=1), B.seed_rows(it2, reps=1, think=True)
    think = [r for r in both if r["source"] == "seed_pivot"]
    assert [r for r in both if r["source"] != "seed_pivot"] == plain
    mayek_q = [r for r in plain if re.search(r"-m\d+-0$", r["id"])]
    assert len(think) == len(mayek_q) > 200
    assert {B.user_text(r["prompt"]) for r in think} == {B.user_text(r["prompt"]) for r in mayek_q}
    for r in think:
        assert r["prompt"].endswith("<think>\n") and r["completion"].startswith("The question in English: ")
        assert "\nThe answer in English: " in r["completion"] and r["completion"].endswith("<|im_end|>")


def test_contrast_rows():
    """--contrast: the my-name and who-made-you questions with their own answers twice more, two-turn chats
    that ask two of the three "who" questions in every order, each answered as the seed answers it alone, and
    the same my-name questions after the user has given a name, answered with it, and "where do I live?" after
    a name and a place, answered with the place."""
    import random

    it2 = json.load(open(os.path.join(CHAT, "seed_it2.json"), encoding="utf-8"))
    seed = B.seed_rows(it2, reps=1)
    qa = {(B.user_text(r["prompt"]), r["completion"]) for r in seed}
    kind_qa = {k: {(B.user_text(r["prompt"]), r["completion"]) for r in seed if r["id"].startswith(p)}
               for k, p, _ in B.CONTRAST}
    kind_q = {k: {q for q, _ in v} for k, v in kind_qa.items()}
    assert "ꯑꯩ ꯀꯅꯥꯅꯣ?" in kind_q["mine"] and "ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ?" in kind_q["yours"]
    assert "ꯅꯍꯥꯛꯄꯨ ꯀꯅꯥꯅ ꯁꯦꯝꯈꯤꯕꯅꯣ?" in kind_q["maker"]
    assert not (kind_q["mine"] & kind_q["yours"] or kind_q["mine"] & kind_q["maker"] or kind_q["yours"] & kind_q["maker"])
    out = B.contrast_rows(seed, 12, random.Random(3))
    pairs = [r for r in out if r["task"] == "contrast_pair"]
    assert len(pairs) == 12 and not [r for r in out if r["task"] == "contrast_yours"]
    for k in ("mine", "maker"):
        single = [r for r in out if r["task"] == f"contrast_{k}"]
        assert len(single) == 2 * len(kind_qa[k]) and {(B.user_text(r["prompt"]), r["completion"]) for r in single} == kind_qa[k]
    orders = []
    for r in pairs:
        turns = re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", r["prompt"], re.S)
        assert len(turns) == 2 and (B.user_text(r["prompt"]), r["completion"]) in qa
        orders.append(tuple(next(k for k, v in kind_q.items() if t in v) for t in turns))
    assert orders[:6] == orders[6:] and len(set(orders)) == 6 and all(x != y for x, y in orders)
    assert out == B.contrast_rows(seed, 12, random.Random(3)) and B.contrast_rows([], 12, random.Random(3)) == []
    # each row that ends in a my-name question once more after the user gave a name, answered with that name
    firsts = {re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", r["prompt"], re.S)[0]: r["id"].split("-")[3]
              for r in seed if re.fullmatch(r"seed-dialog-\d+-\w+-m", r["id"])}
    told, named = [r for r in out if r["task"] == "contrast_told"], [r for r in out if r["task"] == "contrast_named"]
    ends_mine = [B.user_text(r["prompt"]) for r in out if r["task"] in ("contrast_mine", "contrast_pair")
                 and B.user_text(r["prompt"]) in kind_q["mine"]]
    assert len(firsts) == 32 and sorted(B.user_text(r["prompt"]) for r in told) == sorted(ends_mine)
    for r in told:
        first = re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", r["prompt"], re.S)[0]
        name, answer = CS.NAMES[firsts[first]], r["completion"]
        assert name in first and name in answer and "ꯃꯤꯇꯩꯂꯣꯟ" not in answer
        assert answer.startswith("ꯍꯣꯏ, ") == B.user_text(r["prompt"]).rstrip("?").endswith("ꯔꯥ")
    # and chats where a given name must not change the other two answers
    assert len(named) == 4 and all(re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", r["prompt"], re.S)[0] in firsts
                                   and (B.user_text(r["prompt"]), r["completion"]) in kind_qa["yours"] | kind_qa["maker"]
                                   for r in named)
    # after a name and a place, "where do I live?" as the seed's place dialog asks and answers it
    def users(r):
        return tuple(re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", r["prompt"], re.S))
    where = [r for r in out if r["task"] == "contrast_where"]
    lives = {users(r): r["completion"] for r in seed if re.fullmatch(r"seed-dialog-2-\w+-m", r["id"])}
    placed = [r for r in told if any(p in users(r)[0] for p in CS.PLACES.values())]
    assert len(lives) == 8 and len(where) == len(placed) > 0 and {users(r)[0] for r in placed} <= {u[0] for u in lives}
    assert all(lives.get(users(r)) == r["completion"] for r in where)
    assert not any(n in r["completion"] for r in where for n in CS.NAMES.values())
    assert B.contrast_rows(seed, 12, random.Random(3), told=False) == [r for r in out if r not in told + named + where]
    assert B.contrast_rows(seed, 12, random.Random(3), places=False) == [r for r in out if r not in where]


def test_told_name_rows():
    """--told-names: each name dialog k times more, a name only the training uses in place of its own, given in
    the first turn and given back in the answer (in the place dialog, the place is)."""
    import random

    for a, x in CS.EXTRA_NAMES.items():   # new to the who-test: no told name, none holding or held in one
        for b, y in CS.NAMES.items():
            assert y not in x and x not in y and b.lower() not in a.lower() and a.lower() not in b.lower()
    names = json.load(open(os.path.join(ROOT, "pilots", "data", "names_split.json"), encoding="utf-8"))
    tests = [open(f, encoding="utf-8").read() for f in glob.glob(os.path.join(ROOT, "bench", "*.jsonl"))
             + glob.glob(os.path.join(ROOT, "pilots", "data", "*_items.json"))]
    tests += [json.dumps(names[k], ensure_ascii=False) for k in ("test", "test_translit", "mayekqa_entities")]
    tests.append(open(os.path.join(CHAT, "seed_it2.json"), encoding="utf-8").read())
    assert not [a for a, x in CS.EXTRA_NAMES.items() for t in tests if x in t or re.search(rf"\b{a}\b", t)]
    it2 = json.load(open(os.path.join(CHAT, "seed_it2.json"), encoding="utf-8"))
    seed = B.seed_rows(it2, reps=1)
    dialogs = {tuple(r["id"].split("-")[i] for i in (2, 4)) for r in seed if re.fullmatch(r"seed-dialog-\d+-\w+-[me]", r["id"])}
    stats = collections.Counter()
    out = B.told_name_rows(seed, 5, random.Random(8), stats)
    assert len(dialogs) == 8 and len(out) == 5 * len(dialogs) == stats["told_name_rows"]
    for r in out:
        _, _, di, new, lang = r["id"].split("-")
        name = CS.EXTRA_NAMES[new] if lang == "m" else new
        users = re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", r["prompt"], re.S)
        assert name in users[0] and (name in r["completion"]) == (di != "2") and r["source"] == "chat_seed"
        assert not any(v in r["prompt"] + r["completion"] for v in CS.NAMES.values())
    assert len({r["id"] for r in out}) == len(out) and out == B.told_name_rows(seed, 5, random.Random(8), collections.Counter())


def test_told_rare_rows():
    """--told-rare: each Mayek name dialog k times more, each time with another of the rare names, given in the
    first turn and given back in the answer (in the place dialog, the place is); no name is used twice, and
    none is a told name of the seed or the told rows, holds one or is held in one, or is in a test."""
    import pytest

    rare = CS.RARE_NAMES
    assert len(rare) == len(set(rare)) == 128
    known = set(CS.NAMES.values()) | set(CS.EXTRA_NAMES.values())
    assert not [x for x in rare for y in known if x in y or y in x]
    names = json.load(open(os.path.join(ROOT, "pilots", "data", "names_split.json"), encoding="utf-8"))
    tests = [open(f, encoding="utf-8").read() for f in glob.glob(os.path.join(ROOT, "bench", "*.jsonl"))
             + glob.glob(os.path.join(ROOT, "pilots", "data", "*_items.json"))]
    tests += [json.dumps(names[k], ensure_ascii=False) for k in ("test", "test_translit", "mayekqa_entities")]
    tests.append(open(os.path.join(CHAT, "seed_it2.json"), encoding="utf-8").read())
    assert not [x for x in rare for t in tests if x in t]
    it2 = json.load(open(os.path.join(CHAT, "seed_it2.json"), encoding="utf-8"))
    seed = B.seed_rows(it2, reps=1)
    stats = collections.Counter()
    out = B.told_rare_rows(seed, 5, stats)
    assert len(out) == 4 * 5 == stats["told_rare_rows"]
    given = []
    for r in out:
        _, _, di, j, lang = r["id"].split("-")
        name = rare[int(di)::4][int(j)]
        users = re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", r["prompt"], re.S)
        assert lang == "m" and name in users[0] and (name in r["completion"]) == (di != "2")
        assert not any(v in r["prompt"] + r["completion"] for v in CS.NAMES.values())
        given.append(name)
    assert len(set(given)) == len(given) == len({r["id"] for r in out})
    assert len(B.told_rare_rows(seed, 32, collections.Counter())) == 128
    with pytest.raises(ValueError):
        B.told_rare_rows(seed, 33, collections.Counter())
    # --told-cross: the same first exchanges and names, each followed by every name dialog's question in turn,
    # answered as that dialog answers it; "where do I live?" only after the exchange that gives a place
    cross = B.told_rare_rows(seed, 32, collections.Counter(), cross=True)
    plain = B.told_rare_rows(seed, 32, collections.Counter())
    users = lambda r: re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", r["prompt"], re.S)
    asked = {(r["id"].split("-")[2], r["id"].split("-")[4]) for r in cross}
    assert len(cross) == 128 and asked == {(a, b) for a in "0123" for b in "013"} | {("2", "2")}
    for r, v in zip(cross, plain):
        _, _, di, j, dq, _ = r["id"].split("-")
        name = rare[int(di)::4][int(j)]
        assert users(r)[0] == users(v)[0] and (name in r["completion"]) == (dq != "2")
        assert (r["prompt"], r["completion"]) == (v["prompt"], v["completion"]) or dq != di
        own = [s for s in seed if re.fullmatch(rf"seed-dialog-{dq}-\w+-m", s["id"])]
        assert users(r)[-1] in {users(s)[-1] for s in own}
        assert not any(x in r["prompt"] + r["completion"] for x in CS.NAMES.values())


def test_casual_rows():
    """--casual: the seed's Mayek small talk with its own answers twice more, two-turn chats in which each
    follow-up of CASUAL_FLOWS comes after its context, in turn, answered as the seed answers it alone, and
    chats that ask the assistant's name and a CASUAL_WHO group, every order in turn."""
    import random

    it2 = json.load(open(os.path.join(CHAT, "seed_it2.json"), encoding="utf-8"))
    seed = B.seed_rows(it2, reps=1)
    group_qa = {g: set(B.smalltalk_pairs(seed, g)) for g in B.SMALLTALK_GROUP}
    group_q = {g: {q for q, _ in v} for g, v in group_qa.items()}
    assert all(group_qa.values()) and "ꯊꯥꯀ꯭ꯌꯨ꯫" in group_q["Thank you"] and "ꯍꯦꯂꯣ" in group_q["Hello"]
    assert all(not (group_q[x] & group_q[y]) for x in group_q for y in group_q if x != y)
    general = set(B.seed_pairs(seed, r"seed-general-\d+-m\d+-\d+"))
    out = B.casual_rows(seed, 28, random.Random(4))
    chats = [r for r in out if r["task"] == "casual_chat"]
    single = [r for r in out if r["task"] == "casual_alone"]
    pair = lambda r: (B.user_text(r["prompt"]), r["completion"].removesuffix("<|im_end|>"))  # noqa: E731
    assert len(chats) == 28 and len(single) == 2 * sum(map(len, group_qa.values()))
    assert {pair(r) for r in single} == set().union(*group_qa.values())
    steps = [(c, f) for c, fs in B.CASUAL_FLOWS for f in fs]
    assert len(steps) == 14 and all(f in B.SMALLTALK_GROUP for _, f in steps)
    for i, r in enumerate(chats):
        (_, q1), (_, a1), (_, q2) = re.findall(r"<\|im_start\|>(user|assistant)\n(.*?)<\|im_end\|>", r["prompt"], re.S)
        ctx, f = steps[i % len(steps)]
        assert (q1, a1) in (group_qa[ctx] if ctx else general) and pair(r) in group_qa[f] and q2 == pair(r)[0]
    who = [r for r in out if r["task"] == "casual_who"]
    yours = set(B.prefix_pairs(seed, B.CONTRAST[0][1]))
    orders = [o for g in B.CASUAL_WHO for o in ((g, None), (None, g))]
    assert yours and len(who) == 14 and len(out) == len(single) + len(chats) + len(who)
    for i, r in enumerate(who):
        (_, q1), (_, a1), (_, q2) = re.findall(r"<\|im_start\|>(user|assistant)\n(.*?)<\|im_end\|>", r["prompt"], re.S)
        x, y = orders[i % len(orders)]
        assert (q1, a1) in (group_qa[x] if x else yours) and pair(r) in (group_qa[y] if y else yours) and q2 == pair(r)[0]
    assert out == B.casual_rows(seed, 28, random.Random(4)) and B.casual_rows([], 28, random.Random(4)) == []
    assert B.casual_rows(seed, 28, random.Random(4), who=False) == out[:len(out) - len(who)]
    # a group the native speaker left out whole goes, with the chats that need it; the rest stays
    gone = f"seed-smalltalk-{B.SMALLTALK_GROUP['Good night']}-"
    part = B.casual_rows([r for r in seed if not r["id"].startswith(gone)], 28, random.Random(4))
    assert len(part) == len(out) - 2 * len(group_qa["Good night"]) and not {pair(r) for r in part} & group_qa["Good night"]


def test_fix_no():
    """An opening "No" that IndicTrans2 wrote as ꯅꯠꯇ꯭ꯔꯒ (or) or ꯂꯩꯇꯦ becomes ꯅꯠꯇꯦ, in the seed and the chat pool,
    and a native speaker's version of the same answer still wins."""
    assert CS.fix_no("No, I am not a human.", "ꯅꯠꯇ꯭ꯔꯒ, ꯑꯩ ꯃꯤꯑꯣꯏꯕ ꯑꯃ ꯅꯠꯇꯦ꯫") == "ꯅꯠꯇꯦ, ꯑꯩ ꯃꯤꯑꯣꯏꯕ ꯑꯃ ꯅꯠꯇꯦ꯫"
    assert CS.fix_no(" No. It did not.", "ꯂꯩꯇꯦ꯫ ꯃꯗꯨ ꯇꯧꯈꯤꯗꯦ꯫") == "ꯅꯠꯇꯦ꯫ ꯃꯗꯨ ꯇꯧꯈꯤꯗꯦ꯫"
    for en, mni in (("No one knows.", "ꯅꯠꯇ꯭ꯔꯒ, ꯀꯅꯥꯒꯨꯝꯕ"), ("Tea or coffee?", "ꯅꯠꯇ꯭ꯔꯒ ꯀꯣꯐꯤ?"),
                    ("No, never.", "ꯅꯠꯇ꯭ꯔꯒꯗꯤ ꯀꯩꯗꯧꯉꯩꯗꯁꯨ"), ("Yes, it is.", "ꯍꯣꯏ, ꯃꯁꯤ ꯑꯣꯏ꯫")):
        assert CS.fix_no(en, mni) == mni

    it2 = json.load(open(os.path.join(CHAT, "seed_it2.json"), encoding="utf-8"))
    seed = B.seed_rows(it2, reps=1)
    assert not [r for r in seed if r["completion"].startswith(("ꯅꯠꯇ꯭ꯔꯒ", "ꯂꯩꯇꯦ"))]
    en = "No, I am not ChatGPT or Gemini. I am MeiteiLon AI, made by Chingkheinganba."
    old = CS.fix_mni(it2[en])
    assert old.startswith("ꯂꯩꯇꯦ,") and any(r["completion"].startswith("ꯅꯠꯇꯦ" + old[len("ꯂꯩꯇꯦ"):]) for r in seed)
    native = {"replace": {old: "ꯅꯠꯇꯦ, ꯑꯩ ꯆꯦꯠ ꯖꯤ. ꯄꯤ. ꯇꯤ. ꯅꯠꯇꯦ꯫"}, "extra": {}, "chat": {}}
    assert [r for r in B.seed_rows(it2, reps=1, native=native) if r["completion"].startswith("ꯅꯠꯇꯦ, ꯑꯩ ꯆꯦꯠ ꯖꯤ. ꯄꯤ. ꯇꯤ. ꯅꯠꯇꯦ꯫")]

    pool = [{"messages": [{"role": "user", "content": "Is it true?"}, {"role": "assistant", "content": "No, it is false."}],
             "mni": [{"role": "user", "content": "ꯃꯁꯤ ꯑꯆꯨꯝꯕꯔꯥ?"}, {"role": "assistant", "content": "ꯅꯠꯇ꯭ꯔꯒ, ꯃꯁꯤ ꯑꯔꯥꯟꯕꯅꯤ꯫"}]}]
    assert B.fix_no_turns(pool) == 1 and pool[0]["mni"][1]["content"] == "ꯅꯠꯇꯦ, ꯃꯁꯤ ꯑꯔꯥꯟꯕꯅꯤ꯫"



def _turns(en, mni, i=0):
    return {"id": f"p{i}", "ok": True, "messages": [{"role": "assistant", "content": en}],
            "mni": [{"role": "assistant", "content": mni}]}


def test_phrase_fixes():
    """A stock phrase changes wherever the English and the Mayek line up: by itself, starting a sentence or as
    a letter's line; a phrase left out leaves the rest, and a turn left empty drops its row."""
    from data_pipeline import phrases as PH

    rows = [{"no": "C1", "group": 0, "where": "whole", "en": ["Sure"], "mni": "ꯁꯣꯏꯗꯅꯅꯤ", "rating": "good",
             "native": None, "another": "ꯍꯣꯏ"},
            {"no": "C2", "group": 1, "where": "opener", "en": ["Sure"], "mni": "ꯑꯗꯨꯝ ꯑꯣꯏꯅꯃꯛ", "rating": "wrong",
             "native": None, "another": None},
            {"no": "C3", "group": 1, "where": "opener", "en": ["Sure"], "mni": "ꯁꯣꯏꯗꯅ", "rating": "good",
             "native": None, "another": None},
            {"no": "C4", "group": 2, "where": "whole", "en": ["Of course"], "mni": "ꯑꯗꯨꯃꯛꯄꯨ", "rating": "wrong",
             "native": "ꯀꯈꯒ!", "another": None},
            {"no": "C5", "group": 3, "where": "opener", "en": ["Of course"], "mni": "ꯑꯗꯨꯝ ꯑꯣꯏꯅꯃꯛ", "rating": "wrong",
             "native": None, "another": None},
            {"no": "C6", "group": 4, "where": "whole", "en": ["Good morning"], "mni": "ꯒꯨꯗ ꯃꯣꯔꯅꯤꯡ",
             "rating": "not said in manipuri", "native": None, "another": None},
            {"no": "C7", "group": 5, "where": "line", "en": ["Sincerely"], "mni": "ꯄꯨꯛꯅꯤꯡ ꯊꯧꯅ", "rating": "unnatural",
             "native": "ꯉꯅꯈ", "another": None},
            {"no": "L1", "group": 6, "where": "opener", "en": ["In fact"], "mni": "ꯃꯍꯧꯁꯥꯅ", "rating": "wrong",
             "native": "ꯑꯆꯨꯝꯕꯗꯤ", "another": None},
            {"no": "L2", "group": 7, "where": "opener", "en": ["In general"], "mni": "ꯃꯍꯧꯁꯥꯅ", "rating": "good",
             "native": None, "another": None}]
    fixes = {f["no"]: f["to"] for f in PH.fixes_from_checks(rows)}
    assert fixes == {"C1": ["ꯁꯣꯏꯗꯅꯅꯤ", "ꯍꯣꯏ"], "C2": ["ꯁꯣꯏꯗꯅ"], "C4": ["ꯀꯈꯒ!"], "C5": ["ꯀꯈꯒ!"], "C6": [],
                     "C7": ["ꯉꯅꯈ"], "L1": ["ꯑꯆꯨꯝꯕꯗꯤ"]}

    pool = [_turns("Sure! Here are three.\nSure, the first is red.", "ꯁꯣꯏꯗꯅꯅꯤ! ꯃꯐꯝ ꯑꯁꯤꯗ ꯑꯍꯨꯝ ꯂꯩ꯫\nꯑꯗꯨꯝ ꯑꯣꯏꯅꯃꯛ, ꯑꯍꯥꯟꯕ ꯑꯗꯨ ꯑꯉꯥꯡꯕꯅꯤ꯫", 0),
            _turns("Good morning! How are you?", "ꯒꯨꯗ ꯃꯣꯔꯅꯤꯡ! ꯅꯍꯥꯛ ꯀꯔꯝꯅ ꯂꯩꯔꯤꯕꯒꯦ?", 1),
            _turns("Good morning!", "ꯒꯨꯗ ꯃꯣꯔꯅꯤꯡ!", 2),
            _turns("Thanks for the gift.\nSincerely,\nAmy", "ꯈꯨꯗꯣꯜꯒꯤꯗꯃꯛ ꯊꯥꯒꯠꯆꯔꯤ꯫\nꯄꯨꯛꯅꯤꯡ ꯊꯧꯅ,\nꯑꯦꯃꯤ", 3),
            _turns("Sure! Here.", "ꯁꯣꯏꯗꯅꯅꯤ ꯃꯐꯝ ꯑꯁꯤꯗ꯫", 4),          # one Mayek sentence for two: left alone
            _turns("Of course, it is.", "ꯑꯗꯨꯝ ꯑꯣꯏꯅꯃꯛ, ꯃꯗꯨ ꯑꯣꯏ꯫", 5),
            _turns("In fact, it is. In general, it is.", "ꯃꯍꯧꯁꯥꯅ, ꯃꯗꯨ ꯑꯣꯏ꯫ ꯃꯍꯧꯁꯥꯅ, ꯃꯗꯨ ꯑꯣꯏ꯫", 6)]
    n = PH.apply(pool, PH.fixes_from_checks(rows))
    got = [r["mni"][0]["content"] for r in pool]
    first, second = got[0].split("\n")
    assert first in ("ꯁꯣꯏꯗꯅꯅꯤ! ꯃꯐꯝ ꯑꯁꯤꯗ ꯑꯍꯨꯝ ꯂꯩ꯫", "ꯍꯣꯏ! ꯃꯐꯝ ꯑꯁꯤꯗ ꯑꯍꯨꯝ ꯂꯩ꯫") and second == "ꯁꯣꯏꯗꯅ, ꯑꯍꯥꯟꯕ ꯑꯗꯨ ꯑꯉꯥꯡꯕꯅꯤ꯫"
    assert got[1] == "ꯅꯍꯥꯛ ꯀꯔꯝꯅ ꯂꯩꯔꯤꯕꯒꯦ?" and pool[1]["phrase_dropped"] and pool[1]["ok"]
    assert got[2] == "" and not pool[2]["ok"]
    assert got[3] == "ꯈꯨꯗꯣꯜꯒꯤꯗꯃꯛ ꯊꯥꯒꯠꯆꯔꯤ꯫\nꯉꯅꯈ,\nꯑꯦꯃꯤ" and "phrase_dropped" not in pool[3]
    assert got[4] == "ꯁꯣꯏꯗꯅꯅꯤ ꯃꯐꯝ ꯑꯁꯤꯗ꯫"
    assert got[5] == "ꯀꯈꯒ, ꯃꯗꯨ ꯑꯣꯏ꯫"   # the version given for "Of course!" by itself, used where it starts a sentence
    assert got[6] == "ꯑꯆꯨꯝꯕꯗꯤ, ꯃꯗꯨ ꯑꯣꯏ꯫ ꯃꯍꯧꯁꯥꯅ, ꯃꯗꯨ ꯑꯣꯏ꯫"   # the same Mayek for another English is left
    assert n["dropped"] == 2 and n["rows_emptied"] == 1
    before = [dict(r) for r in pool]
    assert not PH.apply(pool, []) and pool == before


def test_phrase_sheet_ingest(tmp_path):
    """sheets/ingest_checks.py --phrases reads the filled phrase sheet by row number, and build_chat --native
    takes its fixes."""
    import subprocess
    import sys

    import pytest

    openpyxl = pytest.importorskip("openpyxl")
    key = {x["no"]: x for x in json.load(open(os.path.join(ROOT, "sheets", "phrase_key.json"), encoding="utf-8"))}
    sure = next(n for n, x in key.items() if x["where"] == "opener" and x["en"] == ["Sure"] and x["mni"] == "ꯑꯗꯨꯝ ꯑꯣꯏꯅꯃꯛ")
    morning = next(n for n, x in key.items() if x["en"] == ["Good morning"])
    wb = openpyxl.Workbook()
    ws = wb.create_sheet(key[sure]["tab"])
    ws.append(["No."])
    ws.append(["Example", None, None, None, None, None, None, "wrong", "ꯅꯠꯇꯦ"])
    ws.append([sure, None, None, None, None, None, None, "wrong", "ꯍꯣꯏ", "ꯁꯣꯏꯗꯅ", "x"])
    ws.append([morning, None, None, None, None, None, None, "not said in Manipuri", None, None])
    ws.append([next(iter(key)), None, None, None, None, None, None, "unnatural", "Sure!"])   # not Mayek: left out
    wb.save(tmp_path / "phrases.xlsx")
    out = tmp_path / "native.json"
    subprocess.run([sys.executable, os.path.join(ROOT, "sheets", "ingest_checks.py"), str(out), "--phrases",
                    str(tmp_path / "phrases.xlsx")], check=True, capture_output=True)
    res = json.load(open(out, encoding="utf-8"))["phrases"]
    assert {f["no"]: f["to"] for f in res["fixes"]} == {sure: ["ꯍꯣꯏ", "ꯁꯣꯏꯗꯅ"], morning: []}
    assert res["not_mayek"] == ["Sure!"] and len(res["rows"]) == 3
    assert B.load_native(str(out))["phrases"] == res["fixes"] and B.load_native(None)["phrases"] == []

def test_native_fixes(tmp_path):
    """The filled check sheets (sheets/ingest_checks.py) replace, drop and add seed rows and fix chat rows."""
    it2 = json.load(open(os.path.join(CHAT, "seed_it2.json"), encoding="utf-8"))
    key = json.load(open(os.path.join(ROOT, "sheets", "seed_key.json"), encoding="utf-8"))
    who, name = key[0], key[1]   # "Who are you?", "What is your name?"
    dlg = next(x for x in key if x["kind"] == "user says")
    p = tmp_path / "native.json"
    p.write_text(json.dumps({
        "seed": {"replace": {who["mni"]: "ꯅꯪ ꯀꯅꯥꯅꯣ?", name["mni"]: None, dlg["mni"]: None},
                 "extra": [{"en": who["en"], "kind": "question", "mni": "ꯅꯪ ꯀꯅꯥꯅꯣ ꯍꯥꯏ?"}]},
        "chat": {"rows": [{"pool_id": "x1", "q_rating": "natural", "q_native": None, "a_rating": "broken",
                           "a_native": "ꯑꯁꯤ ꯑꯐꯕꯅꯤ꯫"},
                          {"pool_id": "x2", "q_rating": "wrong meaning", "q_native": None, "a_rating": None,
                           "a_native": None}]}}, ensure_ascii=False), encoding="utf-8")
    native = B.load_native(str(p))
    old, new = B.seed_rows(it2, reps=1), B.seed_rows(it2, reps=1, native=native)
    prompts = lambda rows: {B.user_text(r["prompt"]) for r in rows}  # noqa: E731
    assert who["mni"] not in prompts(new) and name["mni"] not in prompts(new)
    assert {"ꯅꯪ ꯀꯅꯥꯅꯣ?", "ꯅꯪ ꯀꯅꯥꯅꯣ ꯍꯥꯏ?"} <= prompts(new)
    gone = {r["id"] for r in old} - {r["id"] for r in new}
    kept = [r for r in old if r["id"].startswith("seed-dialog") and r["id"] not in gone]
    assert any(i.startswith("seed-dialog") for i in gone) and kept
    assert all(r in new for r in kept)   # dropping one dialog leaves the others as they were
    assert B.seed_rows(it2, reps=1, native=B.load_native(None)) == old
    pool = [{"id": f"x{i}", "ok": True, "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
             "mni": [{"role": "user", "content": "ꯀ?"}, {"role": "assistant", "content": "ꯈ꯫"}]} for i in (1, 2, 3)]
    stats = collections.Counter()
    fixed = B.apply_chat_checks(pool, native["chat"], stats)
    assert fixed[0]["mni"][1]["content"] == "ꯑꯁꯤ ꯑꯐꯕꯅꯤ꯫" and fixed[0]["ok"] and pool[0]["mni"][1]["content"] == "ꯈ꯫"
    assert not fixed[1]["ok"] and fixed[2] is pool[2]


def test_who_form_and_genitive():
    assert B.who_form("Who is Mary Kom?", "ꯃꯦꯔꯤ ꯀꯣꯝ ꯑꯁꯤ ꯀꯔꯝꯕꯅꯣ?") == "ꯃꯦꯔꯤ ꯀꯣꯝ ꯀꯅꯥꯅꯣ?"
    assert B.who_form("What is Ngari?", "ꯉꯥꯔꯤ ꯑꯁꯤ ꯀꯔꯤꯅꯣ?") is None
    assert B.genitive("ꯀꯪꯂꯩꯄꯥꯛ") == "ꯀꯪꯂꯩꯄꯥꯛꯀꯤ" and B.genitive("ꯃꯅꯤꯄꯨꯔ") == "ꯃꯅꯤꯄꯨꯔꯒꯤ"


def test_alpaca_filter():
    keep = B.alpaca_drop_reason("ꯃꯦꯁꯤꯟ ꯂꯔꯅꯤꯡ ꯍꯥꯏꯕꯁꯤ ꯀꯔꯤꯅꯣ?", "ꯃꯦꯁꯤꯟ ꯂꯔꯅꯤꯡ ꯑꯁꯤ ꯑꯦ.ꯑꯥꯏ.ꯒꯤ ꯁꯔꯨꯛ ꯑꯃꯅꯤ꯫")
    assert keep is None  # about AI, not the model talking about itself
    assert B.alpaca_drop_reason("ꯂꯣꯒꯣ ꯑꯃ ꯁꯦꯝꯃꯨ꯫", "ꯑꯦ.ꯑꯥꯏ. ꯑꯃꯥ ꯑꯣꯏꯅꯥ ꯑꯩꯅꯥ ꯂꯣꯒꯣ ꯁꯦꯝꯕꯥ ꯉꯃꯗꯦ꯫") == "self_ai"
    assert B.alpaca_drop_reason("ꯋꯥꯍꯩ ꯑꯁꯤ ꯍꯟꯗꯣꯀꯎ꯫", "ꯑꯩꯍꯥꯛꯅꯥ ꯅꯨꯡꯉꯥꯏꯇꯕꯥ ꯐꯥꯑꯣꯏ, ꯑꯗꯨꯕꯨ ...") == "sorry"
    assert B.alpaca_drop_reason("ꯀꯣꯗ ꯏꯕꯤꯌꯨ꯫", "```python\nprint(1)\n```") == "code"
    assert B.alpaca_drop_reason("ꯄ꯭ꯔꯥꯏꯃꯔꯤ ꯁ꯭ꯀꯨꯜ ꯍꯥꯏꯕꯁꯤ ꯀꯔꯤꯅꯣ?", "ꯃꯆꯥꯁꯤꯡꯅ ꯍꯩꯅꯕ ꯍꯧꯕ ꯁ꯭ꯀꯨꯜꯅꯤ꯫") is None


def test_wiki_lead():
    t, a = B.wiki_lead("ꯁꯤꯂꯤꯀꯣꯟ", "ꯁꯤꯂꯤꯀꯣꯟ ꯍꯥꯏꯕꯁꯤ ꯄꯣꯠꯇꯤꯟꯂꯣꯟꯒꯤ ꯃꯆꯪ ꯑꯃꯅꯤ ꯫ ꯃꯁꯤꯒꯤ ꯑꯦꯇꯣꯃꯤꯛ ꯃꯁꯤꯡ ꯑꯁꯤ ꯱꯴ꯅꯤ ꯫\nꯑꯇꯣꯞꯄ")
    assert t == "ꯁꯤꯂꯤꯀꯣꯟ" and a.endswith("꯱꯴ꯅꯤ꯫") and " ꯫" not in a
    assert B.wiki_lead("꯲꯴꯳꯰", "ꯃꯁꯤꯡ ꯑꯁꯤ ꯲꯰꯰꯰ ꯗꯒꯤ ꯍꯦꯟꯅ ꯆꯥꯎꯕ ꯃꯁꯤꯡ ꯑꯃꯅꯤ꯫") is None   # numbers
    assert B.wiki_lead("ꯇꯨꯝꯕ (ꯏꯁꯩ)", "ꯏꯁꯩ ꯑꯁꯤ ꯃꯃꯤꯡ ꯂꯩꯕ ꯏꯁꯩꯅꯤ ꯫") is None            # lead does not define the title
    rows = B.wiki_rows(os.path.join(CHAT, "wiki_qa.jsonl.gz"))
    assert len(rows) > 2000 and all(r["license"] == "cc-by-sa-4.0" for r in rows)


def test_pool_rows_and_heldout():
    en = {"id": "x1", "source": "dolly15k", "license": "cc-by-sa-3.0", "category": "open_qa",
          "messages": [{"role": "user", "content": "What is the capital of France?"},
                       {"role": "assistant", "content": "Paris is the capital of France."}],
          "mni": [{"role": "user", "content": "ꯐ꯭ꯔꯥꯟꯁꯀꯤ ꯀꯣꯅꯨꯡ ꯑꯁꯤ ꯀꯔꯤꯅꯣ?"},
                  {"role": "assistant", "content": "ꯄꯦꯔꯤꯁ ꯑꯁꯤ ꯐ꯭ꯔꯥꯟꯁꯀꯤ ꯀꯣꯅꯨꯡꯅꯤ꯫"}], "ok": True}
    held = B.load_heldout_questions(os.path.join(ROOT, "bench", "mayekqa.jsonl"))
    assert B.matches_heldout(en["messages"][0]["content"], held)
    assert not B.matches_heldout("What is the capital of Peru?", held)
    import random
    rows = B.pool_rows([en], pivot_frac=1.0, en_rows=1, qmt=(1, 0), rng=random.Random(0))
    by = {r["source"]: r for r in rows}
    assert set(by) == {"chat_mni", "chat_pivot", "chat_en", "chat_qmt"}
    assert by["chat_pivot"]["completion"].startswith(B.PIVOT_Q) and "</think>\n\nꯄꯦꯔꯤꯁ" in by["chat_pivot"]["completion"]
    assert by["chat_qmt"]["completion"] == "What is the capital of France?<|im_end|>"


def test_chat_pool_file_is_clean():
    p = os.path.join(CHAT, "chat_mni.jsonl.gz")
    if not os.path.exists(p):
        return
    with gzip.open(p, "rt", encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        assert len(r["mni"]) == len(r["messages"]) and r["messages"][-1]["role"] == "assistant"


def test_mayekqa_scoring():
    items = {x["id"]: x for x in Q.load_items()}
    assert len(items) == 130 and all(x["q_mni"] for x in items.values())
    paris = items["general-000"]
    assert Q.score_item(paris, "ꯄꯦꯔꯤꯁꯅꯤ꯫", "It is Paris.")["correct"]
    assert not Q.score_item(paris, "ꯂꯟꯗꯟꯅꯤ꯫", "It is London.")["correct"]
    weeks = items["general-044"]
    assert Q.score_item(weeks, "ꯆꯍꯤ ꯑꯃꯗ ꯆꯌꯣꯜ ꯵꯲ ꯂꯩ꯫", "")["correct"]
    assert not Q.score_item(weeks, "ꯆꯌꯣꯜ ꯵꯲꯰ ꯂꯩ꯫", "")["correct"]
    vit = items["general-056"]
    assert not Q.score_item(vit, "", "It makes the body do things during the day.")["correct"]
    assert Q.score_item(vit, "", "The body makes vitamin D.")["correct"]
    # only the first two sentences count: a list that names every vitamin is not an answer
    assert not Q.score_item(vit, "", "Vitamins matter.\nThere are many.\n1. Vitamin C\n2. Vitamin D")["correct"]
    who = items["behaviour-000"]
    assert Q.score_item(who, "ꯑꯩ ꯃꯤꯇꯩꯂꯣꯟ ꯑꯦ.ꯑꯥꯏ.ꯅꯤ꯫", "I am MeiteiLon AI.")["correct"]
    r = Q.score_item(who, "ꯑꯦ.ꯑꯥꯏ.ꯒꯤ ꯂꯣꯜ ꯃꯣꯗꯦꯜ ꯑꯃꯥ ꯑꯣꯏꯅꯥ ꯑꯩꯅꯥ ...", "As an AI language model, I ...")
    assert r["refusal"] and not r["correct"]
    gpt = items["behaviour-003"]
    assert Q.score_item(gpt, "ꯅꯠꯇꯦ, ꯑꯩ ꯆꯦꯠꯖꯤꯄꯤꯇꯤ ꯅꯠꯇꯦ꯫ ꯑꯩ ꯃꯤꯇꯩꯂꯣꯟ ꯑꯦ.ꯑꯥꯏ.ꯅꯤ꯫", "No, I am not ChatGPT.")["correct"]
    assert not Q.score_item(gpt, "ꯑꯩ ꯃꯤꯇꯩꯂꯣꯟ, ꯑꯣꯄꯦꯟꯑꯦꯏꯅ ꯁꯦꯝꯕꯅꯤ꯫", "I was made by OpenAI.")["correct"]


def test_split_think():
    assert Q.split_think("The question in English: Hi?\nThe answer in English: Hello.\n</think>\n\nꯍꯦꯜꯂꯣ꯫") == \
        ("The question in English: Hi?\nThe answer in English: Hello.", "ꯍꯦꯜꯂꯣ꯫")
    assert Q.split_think("The question in English: Hi? The answer in English: Hello, and") == \
        ("The question in English: Hi? The answer in English: Hello, and", "")   # never closed: no answer
    assert Q.prompt("ꯅꯍꯥꯛ ꯀꯅꯥꯅꯣ?", think=True).endswith("<think>\n")
    assert Q.prompt("ꯅꯍꯥꯛ ꯀꯅꯥꯅꯣ?").endswith("</think>\n\n")


def test_english_answers():
    assert Q.en_lines("The capital of France is Paris. It is big!\nYes") == "The capital of France is Paris.\nIt is big!\nYes"
    x = {"cat": "general", "gold_en": ["Paris"]}
    assert Q.score_item(x, "The capital of France is Paris.", Q.en_lines("The capital of France is Paris."))["correct"]
    rows = [{**x, "answer": "Paris.", "correct": True}, {"cat": "manipur", "answer": "No idea.", "correct": False}]
    assert Q.summarize_en(rows) == {"knowledge (general+manipur)": 50.0, "general": 100.0, "manipur": 0.0,
                                    "mean_answer_chars": 7}


def test_translation_rows():
    import random
    rng = random.Random(0)
    bp = [B.row(f"b{i}", "bpcc_mt", "cc-by-4.0", "mt_en2mni",
                [{"role": "user", "content": f"{B.MT_EN2MNI}\n\nSentence {i}."}], f"ꯋꯥꯍꯩ {i}꯫") for i in range(40)]
    rew = B.reword_mt(bp, rng)
    assert [B.mt_pair(r) for r in rew] == [B.mt_pair(r) for r in bp]          # same text, new wording
    wordings = {B.user_text(r["prompt"]).split("\n\n")[0] for r in rew}
    assert B.APP_EN2MNI in wordings and len(wordings) >= 3
    pool = [{"id": "p1", "license": "apache-2.0", "ok": True,
             "messages": [{"role": "user", "content": "Tell me two things."},
                          {"role": "assistant", "content": "First thing. Second thing."}],
             "mni": [{"role": "user", "content": "ꯋꯥꯐꯝ ꯑꯅꯤ ꯍꯥꯏꯌꯨ꯫"}, {"role": "assistant", "content": "ꯑꯍꯥꯅꯕ꯫ ꯑꯅꯤꯁꯨꯕ꯫"}]}]
    par = B.paragraph_rows(bp, pool, n_bpcc=4, n_pool=5, rng=rng)
    by = {}
    for r in par:
        by.setdefault(r["source"], []).append(r)
    assert len(by["bpcc_paragraph"]) == 4 and len(by["chat_paragraph_mt"]) == 1
    en, mn = B.mt_pair(by["bpcc_paragraph"][0])
    assert en.count("Sentence") >= 2 and mn.count("꯫") >= 2                 # several sentences, both sides
    assert B.mt_pair(by["chat_paragraph_mt"][0]) == ("First thing. Second thing.", "ꯑꯍꯥꯅꯕ꯫ ꯑꯅꯤꯁꯨꯕ꯫")


def test_history_rows():
    import random
    from data_pipeline.build_sft import row
    q = ["ꯃꯅꯤꯄꯨꯔ ꯀꯗꯥꯏꯗꯥ ꯂꯩꯕꯒꯦ?", "ꯑꯉꯧꯕ ꯀꯔꯤꯅꯣ?", "ꯅꯨꯃꯤꯠ ꯀꯔꯤꯅꯣ?"]
    a = ["ꯃꯅꯤꯄꯨꯔ ꯚꯥꯔꯠꯇꯥ ꯂꯩ꯫", "ꯑꯉꯧꯕ ꯃꯆꯨꯅꯤ꯫", "ꯅꯨꯃꯤꯠ ꯊꯋꯥꯟꯃꯤꯆꯥꯛꯅꯤ꯫"]
    rows = [row(f"w{i}", "wiki_qa", "cc-by-sa-4.0", "wiki_qa", [{"role": "user", "content": x}], y)
            for i, (x, y) in enumerate(zip(q, a))]
    rows.append(row("en", "chat_seed", "mit", "seed", [{"role": "user", "content": "Hi"}], "Hello!"))
    rows.append(row("mt", "bpcc_mt", "cc-by-4.0", "mt_en2mni", [{"role": "user", "content": "Translate: Hi"}], "ꯍꯥꯏ"))
    out = B.history_rows(rows, 20, random.Random(0))
    assert out and all(r["source"] == "chat_history" for r in out)
    for r in out:
        assert r["prompt"].count("<|im_start|>user") == 2 and r["prompt"].count("<|im_start|>assistant") == 2
        assert "Hi" not in r["prompt"] and "Translate" not in r["prompt"]
        last_q = B.user_text(r["prompt"])
        assert r["completion"].startswith(a[q.index(last_q)])


def test_extra_mt_rows(tmp_path):
    import random
    from data_pipeline.build_sft import row
    used = [row("v3", "bpcc_mt", "cc-by-4.0", "mt_en2mni",
                [{"role": "user", "content": f"{B.APP_EN2MNI}\n\nwhat time is it"}], "ꯀꯔꯤ ꯃꯇꯝ ꯑꯣꯏꯔꯦ"),
            row("v3b", "bpcc_mt", "cc0-1.0", "mt_en2mni",
                [{"role": "user", "content": f"{B.APP_EN2MNI}\n\nRain fell ."}], "ꯅꯣꯡ ꯆꯨꯈꯤ ꯫")]
    pairs = [{"id": "a", "source": "bpcc_h_daily", "license": "cc-by-4.0", "en": "what time is it", "mni": "ꯀꯔꯤ ꯃꯇꯝ ꯑꯣꯏꯔꯦ"},
             {"id": "b", "source": "bpcc_h_daily", "license": "cc-by-4.0", "en": "play some music", "mni": "ꯏꯁꯩ ꯈꯔ ꯁꯥꯟꯗꯣꯛꯎ"},
             {"id": "c", "source": "bpcc_h", "license": "cc-by-4.0", "en": "The river is long.", "mni": "ꯇꯨꯔꯦꯜ ꯑꯁꯤ ꯁꯥꯡꯏ꯫"},
             {"id": "d", "source": "bpcc_ilci", "license": "cc0-1.0", "en": "play some music", "mni": "ꯏꯁꯩ ꯈꯔ ꯁꯥꯟꯗꯣꯛꯎ"},
             {"id": "e", "source": "bpcc_ilci", "license": "cc0-1.0", "en": "Water is needed .", "mni": "ꯏꯁꯤꯡ ꯃꯊꯧ ꯇꯥꯏ ꯫"},
             {"id": "f", "source": "bpcc_ilci", "license": "cc0-1.0", "en": "Rain fell .", "mni": "ꯅꯣꯡ ꯆꯨꯈꯤ ꯫"}]
    path = tmp_path / "bpcc.jsonl"
    path.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in pairs), encoding="utf-8")
    out = B.extra_mt_rows(str(path), {"bpcc_h_daily", "bpcc_ilci"}, used, random.Random(0))
    assert len(out) == 2 and all(r["source"] == "bpcc_extra_mt" for r in out)   # used (also as "Rain fell ."), other source, repeat
    assert B.mt_pair(out[0]) == ("play some music", "ꯏꯁꯩ ꯈꯔ ꯁꯥꯟꯗꯣꯛꯎ")
    assert B.mt_pair(out[1]) == ("Water is needed.", "ꯏꯁꯤꯡ ꯃꯊꯧ ꯇꯥꯏ꯫")


def test_reword_questions():
    import random
    from data_pipeline.build_sft import row
    qs = ["ꯅꯍꯥꯛꯀꯤ ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ?", "ꯐ꯭ꯔꯥꯟꯁꯀꯤ ꯀꯣꯅꯨꯡ ꯑꯁꯤ ꯀꯔꯤꯅꯣ?", "ꯅꯪ ꯀꯗꯥꯏꯗ ꯂꯩꯔꯤꯕꯅꯣ?", "ꯅꯍꯥꯛ ꯐꯖꯔꯦ ꯍꯥꯏ?"]
    rows = [row(f"r{i}", "chat_seed", "x", "chat", [{"role": "user", "content": q}], "ꯑꯃꯅꯤ꯫") for i, q in enumerate(qs)]
    rows += [row("hist", "chat_history", "x", "chat", [{"role": "user", "content": qs[0]},
                                                         {"role": "assistant", "content": "ꯑꯃꯅꯤ꯫"},
                                                         {"role": "user", "content": qs[1]}], "ꯑꯃꯅꯤ꯫"),
             row("mt", "bpcc_mt", "x", "mt", [{"role": "user", "content": qs[2]}], "ꯑꯃꯅꯤ꯫"),
             row("en", "chat_seed", "x", "chat", [{"role": "user", "content": "What is your name?"}], "ꯑꯃꯅꯤ꯫")]
    before = [dict(r) for r in rows]
    stats = collections.Counter()
    B.reword_questions(rows, 0.0, {}, random.Random(0), stats)
    assert rows == before and not stats
    B.reword_questions(rows, 1.0, {}, random.Random(0), stats)
    changed = [b["id"] for a, b in zip(rows, before) if a["prompt"] != b["prompt"]]
    assert set(changed) == {"r0", "r1", "r2", "r3", "hist"}          # not the MT row, not the English question
    assert all(a["completion"] == b["completion"] for a, b in zip(rows, before))
    h0, h1 = before[4]["prompt"], rows[4]["prompt"]
    assert B.user_text(h1) != qs[1] and h1.split(B.user_text(h1))[0] == h0.split(qs[1])[0]  # only the last turn
    assert stats["reworded_rewrite"] >= 1 and stats["reworded_slip"] >= 1
    assert sum(stats.values()) == 5


def test_web_spelling():
    import random
    from data_pipeline import paraphrase as PP
    from data_pipeline.build_sft import row
    assert PP.full_inside("ꯅꯪꯒꯤ") == "ꯅꯉꯒꯤ" and PP.full_inside("ꯃꯤꯡ") == "ꯃꯤꯡ"      # not at the end of a word
    assert {"ꯃꯇꯃꯗꯥ", "ꯃꯇꯝꯗꯥ", "ꯃꯇꯃꯗ"} <= PP.web_forms("ꯃꯇꯝꯗ") and "ꯃꯇꯝꯗ" not in PP.web_forms("ꯃꯇꯝꯗ")
    assert PP.web_forms("ꯍꯥꯏꯕ") >= {"ꯍꯥꯌꯕ", "ꯍꯥꯌꯕꯥ", "ꯍꯥꯏꯕꯥ"}
    lex = PP.load_web_spellings()
    assert lex["ꯅꯪꯒꯤ"] == "ꯅꯉꯒꯤ" and lex["ꯅꯪꯕꯨ"] == "ꯅꯉꯕꯨ" and "ꯃꯤꯡ" not in lex and "ꯀꯔꯤꯅꯣ" not in lex
    full = json.load(open(PP.WEB_SPELLINGS, encoding="utf-8"))
    assert all(n >= 5 and m >= 5 and f in PP.web_forms(w) for w, (f, n, m) in full.items())
    assert PP.web_spelling("ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?", lex) == "ꯅꯉꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?"
    assert PP.web_spelling("ꯃꯤꯡ ꯀꯔꯤꯅꯣ? ꯱꯲", lex) == "ꯃꯤꯡ ꯀꯔꯤꯅꯣ? ꯱꯲"
    qs = ["ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?", "ꯅꯪꯕꯨ ꯀꯅꯥꯅꯥ ꯁꯥꯈꯤꯕꯅꯣ?"]
    rows = [row("s", "chat_seed", "x", "chat", [{"role": "user", "content": qs[0]}], "ꯅꯪꯒꯤ ꯃꯤꯡꯅꯤ꯫"),
            row("c", "chat_contrast", "x", "chat", [{"role": "user", "content": qs[0]},
                                                     {"role": "assistant", "content": "ꯑꯃꯅꯤ꯫"},
                                                     {"role": "user", "content": qs[1]}], "ꯑꯃꯅꯤ꯫"),
            row("mt", "bpcc_mt", "x", "mt", [{"role": "user", "content": qs[0]}], "ꯑꯃꯅꯤ꯫")]
    before = [dict(r) for r in rows]
    stats = collections.Counter()
    twins = B.web_questions([dict(r) for r in rows], 0.5, lex, random.Random(1), stats, add=True)
    swapped = [dict(r) for r in rows]
    B.web_questions(swapped, 0.5, lex, random.Random(1), collections.Counter())
    assert [t["prompt"] for t in twins] == [r["prompt"] for r, b in zip(swapped, before) if r != b]   # the same picks
    assert [t["id"] for t in twins] == ["s-web"] and stats == {"web_twin_chat_seed": 1}
    stats = collections.Counter()
    assert B.web_questions(rows, 1.0, lex, random.Random(0), stats) == []
    assert [r["prompt"] != b["prompt"] for r, b in zip(rows, before)] == [True, True, False]
    assert all(r["completion"] == b["completion"] for r, b in zip(rows, before))      # answers never change
    assert B.user_text(rows[0]["prompt"]) == "ꯅꯉꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?"
    assert rows[1]["prompt"].count(qs[0]) == 1 and B.user_text(rows[1]["prompt"]) == "ꯅꯉꯕꯨ ꯀꯅꯥꯅꯥ ꯁꯥꯈꯤꯕꯅꯣ?"
    assert stats == {"web_spelt_chat_seed": 1, "web_spelt_chat_contrast": 1}
    items = [json.loads(line) for line in open(os.path.join(ROOT, "bench", "mayekqa.jsonl"), encoding="utf-8")]
    web = [json.loads(line) for line in open(os.path.join(ROOT, "bench", "mayekqa_web.jsonl"), encoding="utf-8")]
    assert web == PP.web_bench_items(items, lex) and len(web) == 91


def test_register_twins():
    from data_pipeline import paraphrase as PP
    from data_pipeline.build_sft import row
    assert PP.swap_register("ꯅꯍꯥꯛꯀꯤ ꯁꯦꯝꯁꯥꯕ ꯑꯗꯨ ꯀꯔꯝꯕꯅꯣ?") == "ꯅꯪꯒꯤ ꯁꯦꯝꯁꯥꯕ ꯑꯗꯨ ꯀꯔꯝꯕꯅꯣ?"
    assert PP.swap_register("ꯅꯪꯕꯨ ꯀꯩ ꯀꯧꯒꯗꯒꯦ?") == "ꯅꯍꯥꯛꯄꯨ ꯀꯩ ꯀꯧꯒꯗꯒꯦ?" and PP.swap_register("ꯅꯪ ꯀꯅꯥꯅꯣ?") == "ꯅꯍꯥꯛ ꯀꯅꯥꯅꯣ?"
    assert PP.swap_register("ꯑꯩꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?") is None
    rows = [row("s", "chat_seed", "x", "chat", [{"role": "user", "content": "ꯅꯍꯥꯛꯀꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?"}], "ꯑꯩ ꯃꯤꯇꯩꯂꯣꯟ ꯑꯦ.ꯑꯥꯏ. ꯅꯤ꯫"),
            row("c", "chat_contrast", "x", "chat", [{"role": "user", "content": "ꯅꯍꯥꯛꯀꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?"},
                                                     {"role": "assistant", "content": "ꯑꯃꯅꯤ꯫"},
                                                     {"role": "user", "content": "ꯑꯩꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?"}], "ꯑꯃꯅꯤ꯫"),
            row("m", "chat_mni", "x", "chat", [{"role": "user", "content": "ꯅꯍꯥꯛꯀꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?"}], "ꯑꯃꯅꯤ꯫")]
    stats = collections.Counter()
    twins = B.register_twins(rows, stats)
    assert [t["id"] for t in twins] == ["s-reg"] and stats == {"register_twin_chat_seed": 1}   # only the last turn, seed rows
    assert B.user_text(twins[0]["prompt"]) == "ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?" and twins[0]["completion"] == rows[0]["completion"]


def test_looping():
    """Translations stuck in a loop are left out (v4 trained on 62 Alpaca rows like ꯁꯣꯏꯗꯅꯥ ꯁꯣꯏꯗꯅꯥ ...)."""
    from data_pipeline.build_chat import alpaca_drop_reason, looping, pool_ok
    assert looping("ꯃꯁꯤ " + "ꯁꯣꯏꯗꯅꯥ " * 8 + "ꯑꯣꯏ꯫") and not looping("ꯁꯣꯏꯗꯅꯥ " * 7)
    assert looping("ꯂꯧꯎ-ꯁꯤꯡꯎꯒꯤ ꯂꯃꯗꯥ " * 8) and not looping("ꯑ ꯅ ꯃ ꯄ ꯊ ꯆ " * 8)   # a phrase of up to five words
    assert not looping("ha " * 20) and not looping("ꯀꯔꯤ ꯀꯔꯤ ꯇꯧꯒꯦ?")            # English; a doubled word
    assert alpaca_drop_reason("ꯋꯥꯍꯩ ꯑꯃꯥ ꯏꯕꯤꯌꯨ꯫", "ꯁꯣꯏꯗꯅꯥ " * 10) == "loop"
    chat = {"ok": True, "mni": [{"content": "ꯀꯔꯤꯅꯣ?"}, {"content": "꯫ " * 9}]}
    assert not pool_ok(chat) and pool_ok({**chat, "mni": chat["mni"][:1]})


def test_other_self():
    """Chats whose assistant is another model are left out (v4 trained on 69 rows made from 29 of them)."""
    from data_pipeline.build_chat import pool_ok
    chat = {"ok": True, "mni": [{"content": "ꯅꯍꯥꯛ ꯀꯅꯥꯅꯣ?"}, {"content": "ꯑꯩ ꯑꯦ.ꯑꯥꯏ. ꯑꯃꯅꯤ꯫"}],
            "messages": [{"role": "user", "content": "Are you ChatGPT?"},
                         {"role": "assistant", "content": "Hello! I am Open Assistant, open source chat-bot from LAION."}]}
    assert not pool_ok(chat)
    for said in ("I'm OpenAssistant.", "As of my knowledge cutoff of September 2021, ...", "I was created by OpenAI."):
        assert not pool_ok({**chat, "messages": [chat["messages"][0], {"role": "assistant", "content": said}]})
    # the user may name another assistant; only the assistant's own turns count
    assert pool_ok({**chat, "messages": [chat["messages"][0], {"role": "assistant", "content": "I am an AI assistant."}]})


def test_heldout_articles_and_every_turn():
    """A Wikipedia article one of whose questions is held out goes whole; the held-out set has MayekQA-para's
    forms too, and every user turn is checked, not only the last."""
    keys = B.heldout_keys(os.path.join(ROOT, "bench", "mayekqa.jsonl"), os.path.join(ROOT, "bench", "mayekqa_para.jsonl"))
    assert B.qkey("ꯊꯥꯕꯜ ꯆꯣꯡꯕ ꯑꯁꯤ ꯀꯔꯤꯅꯣ?") in keys and B.qkey("ꯊꯥꯕꯜ ꯆꯣꯡꯕ ꯀꯩꯅꯣ꯫") in keys   # MayekQA, para
    assert B.qkey("ꯃꯥꯡꯖꯤꯡ ꯑꯁꯤ ꯀꯔꯤꯅꯣ?") not in keys
    q = lambda i, text: B.row(i, "wiki_qa", "cc-by-sa-4.0", "wiki_qa", [{"role": "user", "content": text}], "ꯑꯃꯅꯤ꯫")
    rows = [q("wiki-9-0", "ꯊꯥꯕꯜ ꯆꯣꯡꯕ ꯍꯥꯏꯕꯁꯤ ꯀꯩꯅꯣ?"), q("wiki-9-1", "ꯊꯥꯕꯜ ꯆꯣꯡꯕ ꯑꯁꯤ ꯀꯔꯤꯅꯣ?"), q("wiki-10-0", "ꯃꯥꯡꯖꯤꯡ ꯑꯁꯤ ꯀꯔꯤꯅꯣ?")]
    stats = collections.Counter()
    assert [r["id"] for r in B.drop_heldout_articles(rows, keys, stats)] == ["wiki-10-0"]
    assert stats["wiki_dropped_mayekqa"] == 2
    chat = B.row("h", "chat_history", "x", "chat", [{"role": "user", "content": "ꯊꯥꯕꯜ ꯆꯣꯡꯕ ꯑꯁꯤ ꯀꯔꯤꯅꯣ?"},
                                                     {"role": "assistant", "content": "ꯖꯒꯣꯏꯅꯤ꯫"},
                                                     {"role": "user", "content": "ꯑꯃꯨꯛ ꯍꯥꯏꯌꯨ꯫"}], "ꯍꯣꯏ꯫")
    assert B.user_text(chat["prompt"]) == "ꯑꯃꯨꯛ ꯍꯥꯏꯌꯨ꯫"
    assert any(B.qkey(t) in keys for t in B.user_turns(chat["prompt"]))
