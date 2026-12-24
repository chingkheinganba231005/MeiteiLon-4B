"""The rule docs/PLAN_4B.md (item 1) set for arm J's drill rows before J's results.

J's gain is measured inside J, so that the training order, which differs between any two arms, cannot make it:
in the dose test's held-out sentences, the 276 of its words J drills must gain more from A than the 104 it
keeps out of its drill (eval_dose.py drill, a permutation test over the words, two-sided, p < 0.05).
Its cost may be no more than arm I's:
  * chrF++ of the dose test's distinct sentences at most one point below A's (eval_dose.py totals);
  * nothing lost against A at p < 0.05 (sign test on the items only one of the two gets right) on MayekQA's
    105 knowledge questions or its 10 behaviour questions, asked plainly and with thinking on, each on its own,
    or on the names test's 236 names, into Mayek and into English, each on its own (exact match, as
    eval_names.py counts it);
  * at least 95% of MayekQA's plain answers in Mayek (as bench/mayekqa.py summarize counts them).
If both hold, J's rows (build_chat --drill 8) go into SFT_V5_ARGS.

    python pilots/drill_rule.py A J                       # base, then the arm; reads $PILOT_OUT
    python pilots/drill_rule.py --dir results/pilots A J  # the copies in the repo
"""
import contextlib
import io
import json
import re
import sys
from pathlib import Path

import eval_dose
from paired import sign_test
from paths import OUT

nm = lambda s: " ".join(re.sub(r"[꯫.,!?\"'()\-]", " ", s.replace("ꯢ", "ꯏ")).split())  # noqa: E731
ne = lambda s: " ".join(re.sub(r"[^a-z ]", " ", s.lower().replace("-", " ")).split())  # noqa: E731


def scored(d, kind, arm):
    with open(d / f"{kind}_lora{arm}.scored.jsonl", encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def items(d, arm):
    """Test -> {item: right?} for the tests the rule guards."""
    out = {}
    for kind, how in (("mayekqa", "plainly"), ("think", "with thinking on")):
        rows = scored(d, kind, arm)
        out[f"MayekQA knowledge, {how}"] = {i: bool(r["correct"]) for i, r in rows.items()
                                           if r["cat"] in ("general", "manipur")}
        out[f"MayekQA behaviour, {how}"] = {i: bool(r["correct"]) for i, r in rows.items() if r["cat"] == "behaviour"}
    with open(d / f"names_lora{arm}.json", encoding="utf-8") as f:
        names = json.load(f)["rows"]
    out["names into Mayek"] = {r["en"]: nm(r["to_mni"]) == nm(r["mni"]) for r in names}
    out["names into English"] = {r["en"]: ne(r["to_en"]) == ne(r["en"]) for r in names}
    return out


def quiet(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args)


def judge(d, base, arm):
    print(f"== {arm} against {base}")
    bd, ad = str(d / f"dose_lora{base}.json"), str(d / f"dose_lora{arm}.json")
    g = quiet(eval_dose.drill, bd, ad, str(d / "drill_words.json"))["in_sentence"]
    gain = g["difference_points"] > 0 and g["p"] < 0.05
    print(f"  dose test, in sentences: the {g['drilled']} drilled words gain {g['drilled_gain_points']} points from "
          f"{base}, the {g['undrilled']} kept out {g['undrilled_gain_points']}: {g['difference_points']} points more,"
          f" p = {g['p']}: {'a gain' if gain else 'no gain'}")
    costs = []
    t = quiet(eval_dose.totals, bd, ad)["sentences"]
    if t["diff"] < -1.0:
        costs.append("chrF++")
    print(f"  chrF++ of the {t['n']} distinct sentences: {t['chrf_other']} ({base} {t['chrf_base']}), {t['diff']:+}"
          f" (95% interval {t['ci95'][0]} to {t['ci95'][1]}){'  (a loss)' if 'chrF++' in costs else ''}")
    bi, ai = items(d, base), items(d, arm)
    for test, b in bi.items():
        a = ai[test]
        assert set(a) == set(b), test
        gained = sum(a[k] and not b[k] for k in b)
        lost = sum(b[k] and not a[k] for k in b)
        p = sign_test(gained, lost)
        if lost > gained and p < 0.05:
            costs.append(test)
        print(f"  {test}: {sum(a.values())} of {len(a)} ({base} {sum(b.values())}), {gained} gained, {lost} lost,"
              f" p = {p:.3f}{'  (a loss)' if test in costs else ''}")
    from mayek import script as S
    rows = scored(d, "mayekqa", arm).values()
    share = 100 * sum(S.mayek_purity(r["answer"]) >= 0.8 for r in rows) / len(rows)
    if share < 95:
        costs.append("answers in Mayek")
    print(f"  MayekQA's plain answers in Mayek: {share:.1f}%{'  (below 95%)' if share < 95 else ''}")
    ok = gain and not costs
    why = ([] if gain else ["the drilled words gain no more than the others"]) + [f"loses on {c}" for c in costs]
    print(f"  {'its drill rows go in' if ok else 'its drill rows stay out'}{': ' + '; '.join(why) if why else ''}")
    return ok


if __name__ == "__main__":
    args = sys.argv[1:]
    d = OUT
    if args[:1] == ["--dir"]:
        d, args = Path(args[1]), args[2:]
    if len(args) != 2:
        sys.exit(__doc__)
    judge(d, *args)
