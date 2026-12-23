"""Question-by-question comparison of the arms on MayekQA's knowledge questions.

--set para (default), reworded MayekQA: for each arm, how many reworded questions it gets right, and how
often a question it answers right as written stays right when reworded. --set qa and --set think: MayekQA
as written, without and with thinking. --set web: MayekQA in the web spelling (bench/mayekqa_web.jsonl). --set read: the questions an arm read near-verbatim in its thinking
(chrF++ >= 70 against the English original, as reading_score.py counts them). --set names: the names test's
236 names, exact both ways (as eval_names.py counts them). For each pair of arms: the
questions only one of them gets right, with a two-sided sign test on those. Totals of 10-15% on 105-255
questions move by a few answers, so the pairs say more than the totals. --spelling (with --set qa, para or
web): every answer, not only the knowledge ones, checked for misspelt words as data_pipeline/spelling.py
finds them (a full letter where the lonsum belongs, ꯌ for ꯏ; it needs $MM_DATA), and for each pair of arms
the answers only one of them writes without one.

    python pilots/paired.py v4 loraA loraB
    python pilots/paired.py --set think v4 loraA loraD
    python pilots/paired.py --set names v4 loraC loraF
    python pilots/paired.py --cats behaviour,taught v4 v4q8 v4q4im   # other MayekQA categories (any set)
    python pilots/paired.py --set web --spelling v4 loraO loraQ      # misspelt words in the answers
"""
import collections
import json
import re
import sys
from itertools import combinations
from math import comb

from paths import OUT

KNOW = ("general", "manipur")   # --cats replaces these


def load(path):
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def sign_test(b, c):
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def read_ok(r, chrf):
    t = r.get("reasoning", "")
    q = t.split("The question in English:", 1)[1].split("The answer in English:")[0].strip() if "The question in English:" in t else ""
    return chrf.sentence_score(q, [r["q_en"]]).score >= 70


def compare(arms, which):
    files = {"qa": "mayekqa_{}.scored.jsonl", "think": "think_{}.scored.jsonl", "read": "think_{}.scored.jsonl",
             "web": "mayekqa_web_{}.scored.jsonl"}
    rows = {a: load(OUT / files[which].format(a)) for a in arms}
    ids = sorted(i for i, r in rows[arms[0]].items() if r["cat"] in KNOW)
    if which == "read":
        from sacrebleu.metrics import CHRF
        chrf = CHRF(word_order=2)
        ok = {a: {i for i in ids if read_ok(rows[a][i], chrf)} for a in arms}
    else:
        ok = {a: {i for i in ids if rows[a][i]["correct"]} for a in arms}
    out = {"set": which, "n": len(ids), "arms": {a: {"right": len(ok[a])} for a in arms}, "pairs": {}}
    for x, y in combinations(arms, 2):
        b, c = len(ok[x] - ok[y]), len(ok[y] - ok[x])
        out["pairs"][f"{x} vs {y}"] = {f"only {x}": b, f"only {y}": c, "sign_test_p": round(sign_test(b, c), 3)}
    print(json.dumps(out, indent=1, ensure_ascii=False))


def names(arms):
    nm = lambda s: " ".join(re.sub(r"[꯫.,!?\"'()\-]", " ", s.replace("ꯢ", "ꯏ")).split())  # noqa: E731
    ne = lambda s: " ".join(re.sub(r"[^a-z ]", " ", s.lower().replace("-", " ")).split())  # noqa: E731
    rows = {a: json.load(open(OUT / f"names_{a}.json", encoding="utf-8"))["rows"] for a in arms}
    out = {"set": "names", "n": len(rows[arms[0]])}
    for d, ref, hyp, f in (("en2mni", "mni", "to_mni", nm), ("mni2en", "en", "to_en", ne)):
        ok = {a: {i for i, r in enumerate(rows[a]) if f(r[hyp]) == f(r[ref])} for a in arms}
        out[d] = {"arms": {a: {"right": len(ok[a])} for a in arms}, "pairs": {}}
        for x, y in combinations(arms, 2):
            b, c = len(ok[x] - ok[y]), len(ok[y] - ok[x])
            out[d]["pairs"][f"{x} vs {y}"] = {f"only {x}": b, f"only {y}": c, "sign_test_p": round(sign_test(b, c), 3)}
    print(json.dumps(out, indent=1, ensure_ascii=False))


def spelling(arms, which):
    from data_pipeline.spelling import default_speller
    sp = default_speller()
    if sp is None:
        sys.exit("--spelling needs $MM_DATA/parallel/bpcc_train.jsonl")
    files = {"qa": "mayekqa_{}.scored.jsonl", "para": "mayekqa_para_{}.scored.jsonl", "web": "mayekqa_web_{}.scored.jsonl"}
    rows = {a: load(OUT / files[which].format(a)) for a in arms}
    ids = sorted(rows[arms[0]])
    out, bad = {"set": which, "n": len(ids), "arms": {}, "pairs": {}}, {}
    for a in arms:
        words, errs, bad[a] = 0, collections.Counter(), set()
        for i in ids:
            n, e = sp.errors([rows[a][i]["answer"]])
            words += n
            errs.update(w for w, _ in e)
            if e:
                bad[a].add(i)
        out["arms"][a] = {"words": words, "misspelt": sum(errs.values()), "answers_with_one": len(bad[a]),
                          "commonest": errs.most_common(5)}
    for x, y in combinations(arms, 2):
        b, c = len(bad[y] - bad[x]), len(bad[x] - bad[y])
        out["pairs"][f"{x} vs {y}"] = {f"clean only in {x}": b, f"clean only in {y}": c,
                                       "sign_test_p": round(sign_test(b, c), 3)}
    print(json.dumps(out, indent=1, ensure_ascii=False))


def main(arms):
    para = {a: load(OUT / f"mayekqa_para_{a}.scored.jsonl") for a in arms}
    orig = {a: load(OUT / f"mayekqa_{a}.scored.jsonl") for a in arms}
    ids = sorted(i for i, r in para[arms[0]].items() if r["cat"] in KNOW)
    out = {"n": len(ids), "arms": {}, "pairs": {}}
    for a in arms:
        base = {i: orig[a][i.rsplit("-v", 1)[0]]["correct"] for i in ids}
        right = {i for i in ids if para[a][i]["correct"]}
        orig_right = {i for i in ids if base[i]}
        out["arms"][a] = {"reworded_right": len(right), "right_as_written": len(orig_right),
                          "kept_when_reworded": round(len(right & orig_right) / max(len(orig_right), 1), 2)}
    for x, y in combinations(arms, 2):
        b = sum(para[x][i]["correct"] and not para[y][i]["correct"] for i in ids)
        c = sum(para[y][i]["correct"] and not para[x][i]["correct"] for i in ids)
        out["pairs"][f"{x} vs {y}"] = {f"only {x}": b, f"only {y}": c, "sign_test_p": round(sign_test(b, c), 3)}
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    args = sys.argv[1:]
    which, spelt = "para", False
    while args[:1] in (["--set"], ["--cats"], ["--spelling"]):
        if args[0] == "--spelling":
            spelt, args = True, args[1:]
            continue
        if args[0] == "--set":
            which = args[1]
        else:
            KNOW = tuple(args[1].split(","))
        args = args[2:]
    arms = args or ["v4", "loraA", "loraB"]
    if spelt:
        spelling(arms, which)
    else:
        main(arms) if which == "para" else names(arms) if which == "names" else compare(arms, which)
