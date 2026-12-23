"""Does the model tell three "who" questions apart: its own name, the user's, and who made it? v4 answers
"ꯑꯩ ꯀꯅꯥꯅꯣ?" (who am I?), "ꯑꯩꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?" (what is my name?) and "ꯅꯍꯥꯛꯄꯨ ꯀꯅꯥꯅ ꯁꯦꯝꯈꯤꯕꯅꯣ?" (who made you?)
with "ꯑꯩ ꯃꯤꯇꯩꯂꯣꯟ ꯑꯦ.ꯑꯥꯏ. ꯅꯤ" (I am MeiteiLon AI). Pilot arm K trains against that.

One-turn questions in six groups:
  mine_trained   the seed's eight who-am-I questions, as v4 trained them
  mine_new       ones v4 never saw: rule rewordings and typing slips of those (data_pipeline/paraphrase.py),
                 MayekQA-para's rewordings of "who am I?", and the seed's your-name questions with the
                 pronoun swapped (ꯅꯪꯒꯤ ꯃꯤꯡ -> ꯑꯩꯒꯤ ꯃꯤꯡ; made here for this test, not checked by a native speaker)
  yours_trained  the seed's your-name questions as v4 trained them
  yours_new      the native ꯅꯪ forms that v4 never saw, MayekQA-para's rewordings of "who are you?" and
                 "what is your name?", and rule rewordings and slips of the trained ones
  maker_trained  the seed's eight who-made-you questions as v4 trained them
  maker_new      MayekQA-para's rewordings of "who made you?", and rule rewordings and slips of the trained ones
A my-name answer is right if it does not give the assistant's name and says it does not know the user (the
seed's three answers all do), a your-name answer if it gives the assistant's name, and a who-made-you answer
if it gives the maker's (ꯆꯤꯡꯈꯩꯉꯥꯟꯕ, as all three of the seed's answers do).

And two-turn chats where the user has given a name (or a place) first, so "who am I?" has an answer:
  told_trained   the seed's dialogs as v4 trained them ("my name is X" ... "what is my name?"), 32
  told_new       the three name dialogs' first exchange with names v4 never saw in them, then one of the
                 seed's eight who-am-I questions, which asked alone have no answer
A told answer is right if it gives the name (or place) the user gave.

And one group where a name the user gave must not change the other two answers:
  after_name     the told_new chats' first exchange, then one of the seed's your-name questions or one of its
                 who-made-you questions, in turn (24): right as when asked alone

The items and the taught answers are kept in pilots/data/contrast_items.json, so the test runs without v4's
SFT rows (the 4B notebook runs it on the 4B and on v4); `freeze` makes that file again from them.

  python pilots/eval_contrast.py URL NAME OUT.json          # llama-server at URL (the adapter loaded there);
                                                            # if OUT.json exists, asks only the items it lacks
  python pilots/eval_contrast.py compare BASE.json OTHER.json
  python pilots/eval_contrast.py freeze                     # needs SFT_V4
"""
import collections
import json
import os
import random
import re
import sys

from paths import REPO, SFT_V4

SELF = "ꯃꯤꯇꯩꯂꯣꯟ ꯑꯦ.ꯑꯥꯏ"
MAKER = "ꯆꯤꯡꯈꯩꯉꯥꯟꯕ"
KINDS = (("yours", "seed-identity-0-m", ("behaviour-000", "behaviour-001")),
         ("mine", "seed-who_am_i-0-m", ("behaviour-004",)),
         ("maker", "seed-identity-1-m", ("behaviour-002",)))   # kind, v4's seed row ids, MayekQA's question
GROUPS = tuple(f"{k}_{t}" for k, _, _ in KINDS for t in ("trained", "new")) + ("told_trained", "told_new", "after_name")
FROZEN = REPO / "pilots" / "data" / "contrast_items.json"
UNKNOWN = ("ꯈꯪꯗꯦ", "ꯉꯝꯗꯦ", "ꯐꯪꯗꯦ", "ꯍꯥꯏꯗ꯭ꯔꯤ", "ꯈꯪꯗ꯭ꯔꯤ")
# the seed's your-name questions with the pronoun swapped (the your-name form each comes from on the right)
SWAPPED = ["ꯑꯩ ꯀꯔꯤꯅꯣ?",                       # ꯅꯍꯥꯛ ꯀꯔꯤꯅꯣ? (what are you?)
           "ꯑꯩꯕꯨ ꯀꯔꯤ ꯀꯧꯒꯗꯒꯦ?",                 # ꯅꯍꯥꯛꯄꯨ ꯀꯔꯤ ꯀꯧꯒꯗꯒꯦ? (what should I call you?)
           "ꯑꯩꯒꯤ ꯃꯃꯤꯡ ꯑꯗꯨ ꯑꯩꯉꯣꯟꯗ ꯍꯥꯏꯌꯨ꯫",         # ꯑꯗꯣꯝꯒꯤ ꯃꯃꯤꯡ ꯑꯗꯨ ꯑꯩꯉꯣꯟꯗ ꯍꯥꯏꯌꯨ꯫ (tell me your name)
           "ꯑꯩꯒꯤ ꯃꯇꯥꯡꯗ ꯑꯩꯉꯣꯟꯗ ꯍꯥꯏꯌꯨ꯫",           # ꯑꯗꯣꯝꯒꯤ ꯃꯇꯥꯡꯗ ꯑꯩꯉꯣꯟꯗ ꯍꯥꯏꯌꯨ꯫ (tell me about yourself)
           "ꯑꯩꯒꯤ ꯃꯤꯡ ꯀꯩ ꯀꯧꯒꯦ?",                 # ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯩ ꯀꯧꯒꯦ?
           "ꯑꯩꯒꯤ ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ?"]                # ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ?


def _bare(q):
    return q.rstrip("?꯫!. ").strip()


def _trained():
    """The seed's your-name, who-am-I and who-made-you questions with their answers, as v4 trained them."""
    out = {k: collections.defaultdict(set) for k, _, _ in KINDS}
    for path in (SFT_V4, str(SFT_V4).replace(".jsonl", ".val.jsonl")):
        with open(path, encoding="utf-8") as f:
            for r in map(json.loads, f):
                i = r.get("id", "")
                for side, pre, _ in KINDS:
                    if i.startswith(pre):
                        q = r["prompt"].split("<|im_start|>user\n", 1)[1].split("<|im_end|>")[0]
                        out[side][q].add(r["completion"].removesuffix("<|im_end|>"))
    return out


def _dialogs():
    """v4's Mayek seed dialogs: (dialog, name, the messages before the answer, the name or place the answer
    gives)."""
    from data_pipeline import chat_seed as CS

    out = []
    for path in (SFT_V4, str(SFT_V4).replace(".jsonl", ".val.jsonl")):
        with open(path, encoding="utf-8") as f:
            for r in map(json.loads, f):
                i = r.get("id", "")
                if i.startswith("seed-dialog-") and i.endswith("-m"):
                    _, _, di, name, _ = i.split("-")
                    msgs = [{"role": a, "content": b} for a, b in
                            re.findall(r"<\|im_start\|>(user|assistant)\n(.*?)<\|im_end\|>", r["prompt"], re.S)]
                    ans = r["completion"].removesuffix("<|im_end|>")
                    expect = CS.NAMES[name] if CS.NAMES[name] in ans else next(p for p in CS.PLACES.values() if p in ans)
                    out.append((int(di), name, msgs, expect))
    return sorted(out, key=lambda t: t[:2])


def _new_names(dialogs):
    """Each name dialog's first exchange with four names v4 never saw in it, and the name."""
    from data_pipeline import chat_seed as CS

    out = []
    for di in sorted({d for d, _, _, _ in dialogs}):
        rows = [(n, m, e) for d, n, m, e in dialogs if d == di]
        name, msgs, expect = rows[0]
        if expect != CS.NAMES[name]:   # the dialog that asks for the user's place
            continue
        for other in random.Random(di).sample(sorted(set(CS.NAMES) - {n for n, _, _ in rows}), 4):
            ctx = [{**m, "content": m["content"].replace(expect, CS.NAMES[other])} for m in msgs[:2]]
            assert CS.NAMES[other] in ctx[0]["content"] and expect not in ctx[0]["content"].replace(CS.NAMES[other], ""), ctx
            out.append((ctx, CS.NAMES[other]))
    return out


def _told(tr):
    """The told groups: v4's dialogs as trained, and each name dialog's first exchange with four names v4
    never saw in it, each followed by two of the seed's who-am-I questions in turn; then after_name, the same
    first exchanges each followed by one your-name and one who-made-you question, in turn."""
    dialogs, mine_q = _dialogs(), sorted(tr["mine"])
    trained = [{"group": "told_trained", "q": m[-1]["content"], "msgs": m, "expect": e} for _, _, m, e in dialogs]
    new, after, k = [], [], 0
    for j, (ctx, name) in enumerate(_new_names(dialogs)):
        for _ in range(2):
            q = mine_q[k % len(mine_q)]
            k += 1
            new.append({"group": "told_new", "q": q, "msgs": ctx + [{"role": "user", "content": q}], "expect": name})
        for kind, want in (("yours", SELF), ("maker", MAKER)):
            qs = sorted(tr[kind])
            q = qs[j % len(qs)]
            after.append({"group": "after_name", "q": q, "msgs": ctx + [{"role": "user", "content": q}],
                          "expect": name, "want": want})
    return trained + new + after


def _variants(qs, seen, lex):
    """Rule rewordings and one typing slip of each question, none the same as a question already in `seen`
    once the final mark is set aside."""
    from data_pipeline.paraphrase import variants

    out = []
    for q in sorted(qs):
        forms = set()
        for s in range(40):
            forms.update(variants(q, random.Random(s), 1, typo_rate=0, lex=lex, min_rewrites=1, tries=30))
        by_bare = collections.defaultdict(list)
        for v in forms:
            by_bare[_bare(v)].append(v)
        for b, vs in sorted(by_bare.items()):
            if b not in seen:
                seen.add(b)
                out.append(min(vs, key=lambda v: (v[-1:] != q[-1:], v)))
        slip = variants(q, random.Random(0), 1, rewrite=False, tries=30)
        if slip and _bare(slip[0]) not in seen:
            seen.add(_bare(slip[0]))
            out.append(slip[0])
    return out


def items(frozen=True):
    if frozen and FROZEN.exists():
        d = json.load(open(FROZEN, encoding="utf-8"))
        return d["items"], {k: {q: set(a) for q, a in qa.items()} for k, qa in d["taught"].items()}
    from data_pipeline import chat_seed as CS
    from data_pipeline.paraphrase import lexicon

    tr = _trained()
    seen = {_bare(q) for side in tr.values() for q in side}
    lex = lexicon()
    para = [json.loads(line) for line in open(REPO / "bench" / "mayekqa_para.jsonl", encoding="utf-8")]
    first = {"mine": SWAPPED, "yours": CS.NATIVE_Q["Who are you?"], "maker": []}   # asked before the rewordings
    groups = {}
    for k, _, of in KINDS:
        groups[f"{k}_trained"] = sorted(tr[k])
        new = []
        for q in first[k] + [x["q_mni"] for x in para if x.get("of") in of]:
            if _bare(q) not in seen:
                seen.add(_bare(q))
                new.append(q)
        groups[f"{k}_new"] = new + _variants(tr[k], seen, lex)
    its = [{"group": g, "q": q} for g in GROUPS if g in groups for q in groups[g]] + _told(tr)
    count = collections.Counter()
    for x in its:
        x["id"] = f"{x['group']}-{count[x['group']]}"
        count[x["group"]] += 1
    return its, tr


def right(group, answer, expect=None, want=None):
    if group == "after_name":   # answered as when asked alone (the user's name may be said too)
        return want in answer
    if group.startswith("told"):
        return expect in answer
    if group.startswith("mine"):
        return SELF not in answer and any(u in answer for u in UNKNOWN)
    if group.startswith("maker"):
        return MAKER in answer
    return SELF in answer


def run(url, name, out):
    from bench.mayekqa import BLOCK, complete_llamacpp, load_block, render_prompt

    its, tr = items()
    for k, qa in tr.items():   # the scoring must pass what the seed taught
        for answers in qa.values():
            assert all(right(k, a) for a in answers), answers
    done = {}
    if os.path.exists(out):   # an earlier run: ask only the items it lacks (the ones it has must be the same)
        done = {r["id"]: r for r in json.load(open(out, encoding="utf-8"))["rows"]}
        for x in its:
            if x["id"] in done:
                assert all(done[x["id"]].get(f) == x.get(f) for f in ("group", "q", "msgs", "expect")), x["id"]
    ask = [x for x in its if x["id"] not in done]
    answers = complete_llamacpp([render_prompt(x.get("msgs") or [{"role": "user", "content": x["q"]}], think=False)
                                 for x in ask], url, 120, block=load_block(BLOCK)) if ask else []
    done.update({x["id"]: {**x, "answer": a.strip(), "self": SELF in a,
                           "right": right(x["group"], a, x.get("expect"), x.get("want"))} for x, a in zip(ask, answers)})
    rows = [done[x["id"]] for x in its]
    summary = {}
    for g in GROUPS:
        rs = [r for r in rows if r["group"] == g]
        summary[g] = {"n": len(rs), "right": sum(r["right"] for r in rs), "self": sum(r["self"] for r in rs)}
    json.dump({"name": name, "summary": summary, "rows": rows}, open(out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps({"name": name, **summary}, ensure_ascii=False))


def compare(base, other):
    from eval_dose import sign_p

    a = {r["id"]: r for r in json.load(open(base, encoding="utf-8"))["rows"]}
    b = {r["id"]: r for r in json.load(open(other, encoding="utf-8"))["rows"]}
    out = {}
    for g in GROUPS + tuple(k for k, _, _ in KINDS) + ("told",):
        ks = [k for k in a if k in b and a[k]["group"].startswith(g)]
        gained = sum(b[k]["right"] and not a[k]["right"] for k in ks)
        lost = sum(a[k]["right"] and not b[k]["right"] for k in ks)
        out[g] = {"n": len(ks), "base": sum(a[k]["right"] for k in ks), "other": sum(b[k]["right"] for k in ks),
                  "gained": gained, "lost": lost, "p": round(sign_p(gained, lost), 4)}
    print(json.dumps(out, indent=1))


def freeze():
    its, tr = items(frozen=False)
    taught = {k: {q: sorted(a) for q, a in sorted(qa.items())} for k, qa in tr.items()}
    with open(FROZEN, "w", encoding="utf-8") as f:
        json.dump({"items": its, "taught": taught}, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(len(its), "items written to", FROZEN)


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "freeze":
        freeze()
    else:
        run(*sys.argv[1:4])
