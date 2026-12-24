"""Does the model give back a name the user told it, whatever the name? The who-test (eval_contrast.py) has
16 told chats per way of giving the name, and arms O and O2, the same rows trained in two orders, give the
name back after "ꯑꯩꯉꯣꯟꯗ X ꯀꯧꯔꯛꯎ꯫" (call me X) in 14 and 9 of them. That is too few chats to tell a fix
from another order.

Here each of the who-test's three ways of giving a name comes with 25 names that neither the seed
(chat_seed.NAMES) nor the told-name rows (chat_seed.EXTRA_NAMES, RARE_NAMES) use: the who-test's first
exchange with the name changed, then two of the seed's eight who-am-I questions in turn, 150 chats in all.
None of the names is part of a name the training uses or has one in it, so a wrong name never counts as right.
18 of them are in the Mayek web text, 1 to 12,105 times; the other 7 are names people have whose Mayek
spelling is not.

A chat is right if the answer gives the name as the user wrote it. Any other answer is sorted: another
name the training uses, the name respelt (a lonsum letter written in full or the other way round, or a
final ꯥ left off or added: ꯙꯟꯕꯤꯔ for ꯙꯅꯕꯤꯔ, ꯍꯦꯃꯟꯠ for ꯍꯦꯃꯟꯇ), the name cut short (a word that is a first
part of it, alone or before ꯅꯤ), "you have not told me" (the my-name answer), the assistant's own name, or
other. A respelt name is mostly the name given back in another spelling, so the summaries count it both
ways; the training names come first because two of them would read as respellings of a held-out name
(ꯁꯨꯁꯤꯂꯥ of ꯁꯨꯁꯤꯜ, ꯔꯟꯖꯤꯇꯥ of ꯔꯟꯖꯤꯠ), and they are other names.

With --rare, the names are 40 others (HELD_OUT_RARE), all rare, 240 chats: does a fix for rare names reach
rare names no row tells? In 20 of them the last letter joins the ending ꯅꯤ in one token, as in "your name
is X" (ꯕꯤꯖꯨꯂꯤ, ꯕꯤꯖꯨꯂꯤꯅꯤ), so that the answer writes the name in other tokens than the user did; in the other
20 it does not. The two halves are as rare as each other, so they tell the two apart.

  python pilots/eval_told.py URL NAME OUT.json [--rare]   # llama-server at URL (the adapter loaded there)
  python pilots/eval_told.py compare BASE.json OTHER.json
  python pilots/eval_told.py rescore OUT.json ...   # sort saved answers again with this file's rules
"""
import collections
import json
import re
import sys

from paths import REPO
from data_pipeline import chat_seed as CS

CONTRAST = REPO / "pilots" / "data" / "contrast_items.json"
SELF = "ꯃꯤꯇꯩꯂꯣꯟ ꯑꯦ.ꯑꯥꯏ"
UNKNOWN = ("ꯈꯪꯗꯦ", "ꯉꯝꯗꯦ", "ꯐꯪꯗꯦ", "ꯍꯥꯏꯗ꯭ꯔꯤ", "ꯈꯪꯗ꯭ꯔꯤ")   # as eval_contrast.py
# names no training row tells, with the times each is in the Mayek web text (whole words, with or without
# a case ending)
HELD_OUT = {"Biren": ("ꯕꯤꯔꯦꯟ", 12105), "Ranjit": ("ꯔꯟꯖꯤꯠ", 1755), "Hemanta": ("ꯍꯦꯃꯟꯇ", 694),
            "Basanta": ("ꯕꯁꯟꯇ", 654), "Rajkumar": ("ꯔꯥꯖꯀꯨꯃꯥꯔ", 572), "Sarat": ("ꯁꯔꯠ", 500),
            "Bala": ("ꯕꯥꯂꯥ", 356), "Sushil": ("ꯁꯨꯁꯤꯜ", 331), "Lalit": ("ꯂꯂꯤꯠ", 317),
            "Manoranjan": ("ꯃꯅꯣꯔꯟꯖꯟ", 164), "Ibochouba": ("ꯏꯕꯣꯆꯧꯕ", 47), "Ibungohal": ("ꯏꯕꯨꯡꯉꯣꯍꯜ", 43),
            "Premila": ("ꯄ꯭ꯔꯦꯃꯤꯂꯥ", 41), "Ngangbi": ("ꯉꯥꯡꯕꯤ", 26), "Ibeyaima": ("ꯏꯕꯦꯌꯥꯏꯃ", 26),
            "Tamphasana": ("ꯇꯝꯐꯥꯁꯅꯥ", 18), "Chandrakala": ("ꯆꯟꯗ꯭ꯔꯀꯂꯥ", 9), "Ningombi": ("ꯅꯤꯉꯣꯝꯕꯤ", 1),
            "Thambalsang": ("ꯊꯝꯕꯜꯁꯪ", 0), "Shyamkishore": ("ꯁ꯭ꯌꯥꯃꯀꯤꯁꯣꯔ", 0), "Pishak": ("ꯄꯤꯁꯥꯛ", 0),
            "Nongdreinu": ("ꯅꯣꯡꯗ꯭ꯔꯩꯅꯨ", 0), "Nanao": ("ꯅꯥꯅꯥꯎ", 0), "Lanchenba": ("ꯂꯥꯟꯆꯦꯟꯕ", 0),
            "Dhanabir": ("ꯙꯅꯕꯤꯔ", 0)}
# 40 rare names for --rare, mined from the Mayek web text as chat_seed.RARE_NAMES were (the word before
# ꯁꯤꯡꯍ, ꯗꯦꯕꯤ or ꯆꯥꯅꯨ), each in it 2 to 22 times, none in the SFT data, none near a name the training or the
# 25 above use or near another of the 40. In the first 20 the last letter joins ꯅꯤ in one token; in the
# other 20 it does not. Both halves have the same spread of web counts and of tokens per name.
HELD_OUT_RARE = ("ꯕꯤꯗ꯭ꯌꯂꯛꯁꯃꯤ", "ꯑꯦꯀꯥꯁꯤꯅꯤ", "ꯑꯀꯣꯏꯁꯅꯥ", "ꯔꯥꯙꯥꯄꯤꯌꯥꯔꯤ", "ꯕꯤꯙꯨꯃꯨꯈꯤ", "ꯕꯤꯖꯨꯂꯤ", "ꯚꯥꯅꯨꯕꯇꯤ", "ꯎꯔꯕꯥꯁꯤ",
                 "ꯗꯃꯌꯦꯟꯇꯤ", "ꯔꯨꯄꯣꯕꯇꯤ", "ꯕ꯭ꯔꯖꯕꯤꯍꯥꯔꯤ", "ꯚꯥꯒ꯭ꯌꯁ꯭ꯔꯤ", "ꯏꯁꯩꯍꯟꯕꯤ", "ꯈꯨꯔꯥꯏꯂꯩꯃ", "ꯏꯃꯣꯆꯥꯕꯤ", "ꯑꯅꯦꯁ꯭ꯋꯔꯤ",
                 "ꯃꯅꯤꯀꯨꯃꯥꯔꯤ", "ꯆꯤꯇ꯭ꯔꯃꯂꯥ", "ꯇꯤꯂꯥꯀꯦꯁꯣꯔꯤ", "ꯚꯨꯕꯅꯦꯁ꯭ꯋꯔꯤ",
                 "ꯏꯕꯦꯊꯣꯏ", "ꯅꯣꯡꯊꯣꯟ", "ꯇꯣꯟꯖꯥꯑꯣ", "ꯀꯣꯛꯉꯥꯡ", "ꯔꯥꯙꯥꯃꯣꯍꯟ", "ꯅꯨꯡꯁꯤꯔꯩ", "ꯃꯅꯤꯆꯧ", "ꯍꯣꯃꯦꯁ꯭ꯋꯔ", "ꯁꯣꯔꯣꯖ",
                 "ꯑꯣꯔꯁꯟꯖꯤꯠ", "ꯆꯥꯑꯣꯇꯣꯟ", "ꯒꯨꯅꯦꯁꯣꯔ", "ꯔꯥꯝꯖꯤꯕꯟ", "ꯁꯤꯇꯥꯔꯟꯖꯟ", "ꯃꯨꯅꯤꯔꯥꯝ", "ꯁꯨꯀꯦꯟ", "ꯁꯨꯗꯤꯔꯟꯖꯟ",
                 "ꯅꯔꯦꯟꯗ꯭ꯔꯖꯤꯠ", "ꯗꯃꯣꯗꯣꯔ", "ꯚꯤꯁ꯭ꯅꯨꯀꯥꯟꯇ")
TRAINED = sorted(set(CS.NAMES.values()) | set(CS.EXTRA_NAMES.values()) | set(CS.RARE_NAMES))
LETTER = "\uabc0-\uabea\uabec\uabed"     # Mayek letters and signs: not ꯫ and not the digits
LONSUM = str.maketrans("ꯛꯜꯝꯞꯟꯠꯡꯢ", "ꯀꯂꯃꯄꯅꯇꯉꯏ")


def form(first):
    """How the user gave the name in the chat's first turn."""
    if "ꯀꯧꯔꯛꯎ" in first:
        return "call"
    return "hello" if first.startswith("ꯍꯦꯂꯣ") else "myname"


def items(rare=False):
    """The who-test's first exchange of each way of giving a name, with each held-out name in turn, then
    two of the seed's who-am-I questions (the same rotation for every way). With rare, HELD_OUT_RARE's
    names, each item marked with its half ("joins": the last letter joins ꯅꯤ in one token)."""
    d = json.load(open(CONTRAST, encoding="utf-8"))
    mine_q = sorted(d["taught"]["mine"])
    first = {}
    for x in d["items"]:
        if x["group"] == "told_new":
            first.setdefault(form(x["msgs"][0]["content"]), (x["msgs"][:2], x["expect"]))
    names = ([(f"r{j:02d}", n) for j, n in enumerate(HELD_OUT_RARE)] if rare
             else [(latin, name) for latin, (name, _) in HELD_OUT.items()])
    its = []
    for f in ("call", "myname", "hello"):
        ctx, old = first[f]
        for j, (latin, name) in enumerate(names):
            new = [{**m, "content": m["content"].replace(old, name)} for m in ctx]
            assert name in new[0]["content"] and name in new[1]["content"] and old not in json.dumps(new, ensure_ascii=False)
            for k in range(2):
                q = mine_q[(2 * j + k) % len(mine_q)]
                its.append({"id": f"{f}-{latin}-{k}", "form": f, "name": name, "q": q,
                            "msgs": new + [{"role": "user", "content": q}]})
                if rare:
                    its[-1]["half"] = "joins" if j < 20 else "keeps"
    return its


def respelt(answer, name):
    """The name in the answer as a word (alone or before a case ending or ꯅꯤ), with its lonsum letters
    written in full or the other way round, or its final ꯥ left off or added."""
    stem = name.translate(LONSUM).rstrip("ꯥ")
    return re.search(f"(?<![{LETTER}]){re.escape(stem)}ꯥ?(ꯅꯤ|ꯅ|ꯒꯤ|ꯕꯨ|ꯗ)?(?![{LETTER}])",
                     answer.translate(LONSUM)) is not None


def kind(answer, name):
    if name in answer:
        return "right"
    if any(t in answer for t in TRAINED):
        return "another trained name"
    if respelt(answer, name):
        return "respelt"
    if any(re.search(f"(?<![{LETTER}]){re.escape(name[:k])}(ꯅꯤ|(?![{LETTER}]))", answer)
           for k in range(2, len(name))):
        return "cut short"
    if any(u in answer for u in UNKNOWN):
        return "not told"
    return "own name" if SELF in answer else "other"


def summary(rows):
    out = {}
    for f in ("call", "myname", "hello", ""):
        rs = [r for r in rows if r["form"].startswith(f)]
        names = collections.defaultdict(list)
        for r in rs:
            names[r["name"]].append(r["right"])
        out[f or "all"] = {"n": len(rs), "right": sum(r["right"] for r in rs),
                           "right_or_respelt": sum(r["kind"] in ("right", "respelt") for r in rs),
                           "names_always_right": sum(all(v) for v in names.values()), "names": len(names),
                           "wrong": dict(collections.Counter(r["kind"] for r in rs if not r["right"]).most_common())}
        for h in sorted({r["half"] for r in rs if "half" in r}):
            hs = [r for r in rs if r.get("half") == h]
            out[f or "all"][h] = {"n": len(hs), "right": sum(r["right"] for r in hs),
                                  "right_or_respelt": sum(r["kind"] in ("right", "respelt") for r in hs)}
    return out


def run(url, name, out, rare=False):
    from bench.mayekqa import BLOCK, complete_llamacpp, load_block, render_prompt

    its = items(rare)
    answers = complete_llamacpp([render_prompt(x["msgs"], think=False) for x in its], url, 120,
                                block=load_block(BLOCK))
    rows = []
    for x, a in zip(its, answers):
        k = kind(a.strip(), x["name"])
        rows.append({**x, "answer": a.strip(), "kind": k, "right": k == "right"})
    s = summary(rows)
    json.dump({"name": name, "summary": s, "rows": rows}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({"name": name, **{f: {k: v[k] for k in ("n", "right", "names_always_right")} for f, v in s.items()}},
                     ensure_ascii=False))


def rescore(path):
    d = json.load(open(path, encoding="utf-8"))
    for r in d["rows"]:
        r["kind"] = kind(r["answer"], r["name"])
        r["right"] = r["kind"] == "right"
    d["summary"] = summary(d["rows"])
    json.dump(d, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def compare(base, other):
    from eval_dose import sign_p

    a = {r["id"]: r for r in json.load(open(base, encoding="utf-8"))["rows"]}
    b = {r["id"]: r for r in json.load(open(other, encoding="utf-8"))["rows"]}
    out = {}
    for f in ("call", "myname", "hello", ""):
        ks = [k for k in a if k in b and k.startswith(f)]
        out[f or "all"] = {"n": len(ks)}
        for label, ok in (("right", lambda r: r["right"]),
                          ("right_or_respelt", lambda r: r["kind"] in ("right", "respelt"))):
            gained = sum(ok(b[k]) and not ok(a[k]) for k in ks)
            lost = sum(ok(a[k]) and not ok(b[k]) for k in ks)
            out[f or "all"][label] = {"base": sum(ok(a[k]) for k in ks), "other": sum(ok(b[k]) for k in ks),
                                      "gained": gained, "lost": lost, "p": round(sign_p(gained, lost), 4)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "rescore":
        for p in sys.argv[2:]:
            rescore(p)
    else:
        run(*sys.argv[1:4], rare="--rare" in sys.argv[4:])
