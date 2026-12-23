"""Does the model answer small talk from the right group? v4 answers much of its seed's small talk from the
wrong one: "ꯊꯥꯀ꯭ꯌꯨ꯫" (thank you), "ꯑꯣꯛꯏ꯫" (okay) and "ꯕꯥꯏ꯫" (bye) get "ꯍꯦꯂꯣ!" (hello!), and "ꯉꯁꯤꯗꯤ ꯌꯥꯝꯅ ꯑꯋꯥꯕ
ꯐꯥꯎꯔꯤ꯫" (I feel very sad today) gets "ꯑꯩ ꯌꯥꯝꯅ ꯅꯨꯡꯉꯥꯏꯖꯩ" (I am very happy). Pilot arm L trains against that.

A small-talk answer opens with its reaction ("you're welcome!", "goodbye!", "I'm sorry to hear that.") and
often goes on with an offer to help that several groups share, so only the opening sentence counts. It goes
to the small-talk group (data_pipeline/chat_seed.py, SMALLTALK) whose taught openings, in the Mayek v4
trained on, it is closest to by chrF++, and is right if that is the group of what the user said. `score`
does the same in English: it back-translates the answers with IndicTrans2 and compares their openings with
the seed's English answers. Both miss right answers in other words ("ꯑꯗꯨꯃꯛꯄꯨ!", of course, said as "I am
happy to help"), so they compare arms rather than count what is right. Four groups of items:
  alone_trained  the seed's Mayek small talk asked alone, as v4 trained it
  alone_new      rule rewordings and typing slips of those (data_pipeline/paraphrase.py), new to every arm
  chat_trained   the closers ("thank you", "good job", "that's wrong", "okay", "bye", "good night") as v4
                 trained them, each said after two answered Manipur questions from the seed (arm L's chats
                 use general-knowledge questions, so these chats are new to every arm)
  chat_new       the reworded forms of every follow-up in data_pipeline/build_chat.py's CASUAL_FLOWS, after
                 its context: a greeting, "how are you?" or an answered Manipur question
It also counts the answers that greet when the user did not (closest to the greeting group) and those that
give the assistant's name.

The items and the taught openings are kept in pilots/data/casual_items.json, so the test runs without v4's
SFT rows (the 4B notebook runs it on the 4B and on v4); `freeze` makes that file again from them.

  python pilots/eval_casual.py URL NAME OUT.json          # llama-server at URL (the adapter loaded there)
  python pilots/eval_casual.py score OUT.json             # adds the English check (IndicTrans2)
  python pilots/eval_casual.py compare BASE.json OTHER.json
  python pilots/eval_casual.py freeze                     # needs SFT_V4
"""
import collections
import json
import random
import re
import sys
from pathlib import Path

from paths import SFT_V4
from eval_contrast import SELF, _bare, _variants

GROUPS = ("alone_trained", "alone_new", "chat_trained", "chat_new")
BT_MODEL = "ai4bharat/indictrans2-indic-en-dist-200M"
FROZEN = Path(__file__).resolve().parent / "data" / "casual_items.json"


def _seed():
    """v4's one-turn Mayek seed rows: small talk as {group: {question: answers}}, and Manipur questions with
    their answers."""
    talk = collections.defaultdict(lambda: collections.defaultdict(set))
    manipur = collections.defaultdict(set)
    rx = re.compile(r"seed-(smalltalk|manipur)-(\d+)-m\d+-\d+")
    for path in (SFT_V4, str(SFT_V4).replace(".jsonl", ".val.jsonl")):
        with open(path, encoding="utf-8") as f:
            for r in map(json.loads, f):
                m = rx.fullmatch(r.get("id", ""))
                if not m:
                    continue
                q = r["prompt"].split("<|im_start|>user\n", 1)[1].split("<|im_end|>")[0]
                a = r["completion"].removesuffix("<|im_end|>")
                (talk[int(m[2])][q] if m[1] == "smalltalk" else manipur[q]).add(a)
    return talk, manipur


def _chat(ctx, q):
    return [{"role": "user", "content": ctx[0]}, {"role": "assistant", "content": ctx[1]},
            {"role": "user", "content": q}]


def items(frozen=True):
    if frozen and FROZEN.exists():
        d = json.load(open(FROZEN, encoding="utf-8"))
        return d["items"], {int(g): a for g, a in d["taught"].items()}
    from data_pipeline.build_chat import CASUAL_FLOWS, SMALLTALK_GROUP
    from data_pipeline.paraphrase import lexicon

    talk, manipur = _seed()
    taught = {g: sorted(set().union(*qa.values())) for g, qa in sorted(talk.items())}
    seen = {_bare(q) for qa in talk.values() for q in qa}
    lex = lexicon()
    its = [{"group": "alone_trained", "q": q, "expect": g} for g in taught for q in sorted(talk[g])]
    new = {g: _variants(talk[g], seen, lex) for g in taught}
    its += [{"group": "alone_new", "q": q, "expect": g} for g in taught for q in new[g]]
    rng = random.Random(0)
    answered = sorted((q, min(a)) for q, a in manipur.items())
    for ctx_q, follow in CASUAL_FLOWS:
        pool = answered if ctx_q is None else sorted((q, min(a)) for q, a in talk[SMALLTALK_GROUP[ctx_q]].items())
        for f in follow:
            g = SMALLTALK_GROUP[f]
            if ctx_q is None:
                for q in sorted(talk[g]):
                    for ctx in rng.sample(answered, 2):
                        its.append({"group": "chat_trained", "q": q, "msgs": _chat(ctx, q), "expect": g})
            for q in new[g]:
                its.append({"group": "chat_new", "q": q, "msgs": _chat(rng.choice(pool), q), "expect": g})
    count = collections.Counter()
    for x in its:
        x["id"] = f"{x['group']}-{count[x['group']]}"
        count[x["group"]] += 1
    return its, taught


END = {"mni": re.compile(r".*?(?:[꯫!?]|\n)", re.S),              # "." is not one: ꯑꯦ.ꯑꯥꯏ. (A.I.)
       "en": re.compile(r".*?(?:[!?]|\.(?=\s|$)|\n)", re.S)}


def opening(text, lang="mni"):
    """The first sentence of `text`: up to its first sentence mark or line break."""
    m = END[lang].match(text.strip())
    return (m.group(0) if m else text).strip()


def nearest(answer, taught, chrf, lang="mni"):
    """The group whose closest taught opening is closest to the answer's (the lower group id on a tie)."""
    a = opening(answer, lang)
    s = {g: max(chrf.sentence_score(a, [opening(t, lang)]).score for t in ts) for g, ts in taught.items()}
    return max(s, key=lambda g: (s[g], -g))


def english():
    from data_pipeline import chat_seed as CS

    return {g: ans for g, (_, ans) in enumerate(CS.SMALLTALK)}


def run(url, name, out):
    from bench.mayekqa import BLOCK, complete_llamacpp, load_block, render_prompt
    from data_pipeline.build_chat import SMALLTALK_GROUP
    from sacrebleu.metrics import CHRF

    chrf = CHRF(word_order=2)
    its, taught = items()
    en = english()
    for g in taught:   # the scoring must place what the seed taught, in Mayek and in English
        assert all(nearest(t, taught, chrf) == g for t in taught[g]), (g, taught[g])
        assert all(nearest(t, en, chrf, "en") == g for t in en[g]), (g, en[g])
    answers = complete_llamacpp([render_prompt(x.get("msgs") or [{"role": "user", "content": x["q"]}], think=False)
                                 for x in its], url, 120, block=load_block(BLOCK))
    hello = SMALLTALK_GROUP["Hello"]
    rows = []
    for x, a in zip(its, answers):
        a = a.strip()
        got = nearest(a, taught, chrf)
        rows.append({**x, "answer": a, "got": got, "right": got == x["expect"],
                     "greets": got == hello != x["expect"], "self": SELF in a})
    res = {"name": name, "rows": rows}
    res["summary"] = summarize(rows)
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({"name": name, **res["summary"]}, ensure_ascii=False))


def summarize(rows):
    keys = [k for k in ("right", "right_en", "either", "greets", "self") if k in rows[0]]
    return {g: {"n": sum(r["group"] == g for r in rows)} | {k: sum(r[k] for r in rows if r["group"] == g) for k in keys}
            for g in GROUPS}


def score(path, model=BT_MODEL):
    """Back-translate the answers and add the English check: right_en, and either (right or right_en)."""
    from bench.mayekqa import back_translate
    from sacrebleu.metrics import CHRF

    chrf = CHRF(word_order=2)
    res = json.load(open(path, encoding="utf-8"))
    en = english()
    bt = back_translate([r["answer"] for r in res["rows"]], model, beams=2, batch=8)
    for r, b in zip(res["rows"], bt):
        r["bt"] = b
        r["got_en"] = nearest(b, en, chrf, "en")
        r["right_en"] = r["got_en"] == r["expect"]
        r["either"] = r["right"] or r["right_en"]
    res["summary"] = summarize(res["rows"])
    json.dump(res, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({"name": res["name"], **res["summary"]}, ensure_ascii=False))


def compare(base, other):
    from eval_dose import sign_p

    a = {r["id"]: r for r in json.load(open(base, encoding="utf-8"))["rows"]}
    b = {r["id"]: r for r in json.load(open(other, encoding="utf-8"))["rows"]}
    keys = [k for k in ("right", "right_en", "either") if all(k in r for r in list(a.values()) + list(b.values()))]
    out = {}
    for g in GROUPS + ("alone", "chat", ""):
        ks = [k for k in a if k in b and a[k]["group"].startswith(g)]
        out[g or "all"] = {"n": len(ks), "greets": [sum(a[k]["greets"] for k in ks), sum(b[k]["greets"] for k in ks)]}
        for m in keys:
            gained = sum(b[k][m] and not a[k][m] for k in ks)
            lost = sum(a[k][m] and not b[k][m] for k in ks)
            out[g or "all"][m] = {"base": sum(a[k][m] for k in ks), "other": sum(b[k][m] for k in ks),
                                  "gained": gained, "lost": lost, "p": round(sign_p(gained, lost), 4)}
    print(json.dumps(out, indent=1))


def freeze():
    its, taught = items(frozen=False)
    with open(FROZEN, "w", encoding="utf-8") as f:
        json.dump({"items": its, "taught": taught}, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(len(its), "items written to", FROZEN)


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "freeze":
        freeze()
    elif sys.argv[1] == "score":
        score(sys.argv[2])
    else:
        run(*sys.argv[1:4])
