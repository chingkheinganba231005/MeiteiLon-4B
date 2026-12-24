"""The rule docs/PLAN_4B.md (item 1) set for the told rows before U's, V's and Y's results were held against W.

An arm's told rows go into SFT_V5_ARGS if it gives back more of the told-name test's 40 rare names than the
control (each name is asked 6 times; a name counts for the arm when the arm gives it back in more of its 6
chats than the control does, and the 40 names are compared by a two-sided sign test, p < 0.05), and it loses
nothing against the control at p < 0.05 (sign test on the items only one of the two gets right) on the
who-test, the small talk, the taught answers (the seed test as written and reworded, each on its own) or the
Manipur items (the seed test's and MayekQA's Manipur questions, as written and reworded: 227 items).
A name given back is one the answer has right or respelt, as eval_told.py sorts them.

    python pilots/told_rule.py W U V Y                     # control first, then the arms; reads $PILOT_OUT
    python pilots/told_rule.py --dir results/pilots T U V  # the copies in the repo
"""
import collections
import json
import sys
from pathlib import Path

from paired import sign_test
from paths import OUT


def rows(d, name):
    with open(d / name, encoding="utf-8") as f:
        return json.load(f)["rows"]


def names(d, arm):
    """Name -> chats (of its 6) in which the arm gives it back."""
    c = collections.Counter()
    for r in rows(d, f"told_rare_lora{arm}.json"):
        c[r["name"]] += r["kind"] in ("right", "respelt")
    return c


def items(d, arm):
    """Test -> {item: right?} for the four tests the rule guards."""
    out = {
        "who-test": {r["id"]: bool(r["right"]) for r in rows(d, f"contrast_lora{arm}.json")},
        "small talk": {r["id"]: bool(r["right"]) for r in rows(d, f"casual_lora{arm}.json")},
        "taught answers, as written": {i: bool(r["kept"]) for i, r in enumerate(rows(d, f"seed_lora{arm}.json"))},
        "taught answers, reworded": {i: bool(r["kept"]) for i, r in enumerate(rows(d, f"seedrw_lora{arm}.json"))},
    }
    man = {}
    for t in ("seed", "seedrw"):
        for i, r in enumerate(rows(d, f"{t}_lora{arm}.json")):
            if r["set"] == "manipur":
                man[f"{t}-{i}"] = bool(r["kept"])
    for t in ("mayekqa", "mayekqa_para"):
        with open(d / f"{t}_lora{arm}.scored.jsonl", encoding="utf-8") as f:
            for r in map(json.loads, f):
                if r["cat"] == "manipur":
                    man[f"{t}-{r['id']}"] = bool(r["correct"])
    out["Manipur items"] = man
    return out


def judge(d, control, arm):
    cn, an = names(d, control), names(d, arm)
    assert set(cn) == set(an) and len(cn) == 40, "the told-name test's second set has 40 names"
    more, fewer = sum(an[n] > cn[n] for n in cn), sum(an[n] < cn[n] for n in cn)
    p = sign_test(more, fewer)
    names_pass = more > fewer and p < 0.05
    print(f"== {arm} against {control}")
    print(f"  40 rare names: {sum(an.values())} of {6 * len(an)} chats given back ({control} {sum(cn.values())});"
          f" names given back more often {more}, less often {fewer}, p = {p:.3f}: {'passes' if names_pass else 'fails'}")
    ci, ai = items(d, control), items(d, arm)
    losses = []
    for test, base in ci.items():
        mine = ai[test]
        assert set(mine) == set(base), test
        g = sum(mine[k] and not base[k] for k in base)
        lost = sum(base[k] and not mine[k] for k in base)
        pt = sign_test(g, lost)
        if lost > g and pt < 0.05:
            losses.append(test)
        print(f"  {test}: {sum(mine.values())} of {len(mine)} ({control} {sum(base.values())}),"
              f" {g} gained, {lost} lost, p = {pt:.3f}{'  (a loss)' if test in losses else ''}")
    ok = names_pass and not losses
    why = [] if names_pass else ["no more names than the control"]
    why += [f"loses on {t}" for t in losses]
    print(f"  {'its told rows go in' if ok else 'its told rows stay out'}{': ' + '; '.join(why) if why else ''}")
    return ok


if __name__ == "__main__":
    args = sys.argv[1:]
    d = OUT
    if args[:1] == ["--dir"]:
        d, args = Path(args[1]), args[2:]
    if len(args) < 2:
        sys.exit(__doc__)
    control, arms = args[0], args[1:]
    passed = [a for a in arms if judge(d, control, a)]
    print(f"passed: {', '.join(passed) or 'none'}")
