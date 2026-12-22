"""Question-by-question comparison of the arms on reworded MayekQA (knowledge questions only).

For each arm: how many reworded questions it gets right, and how often a question it answers right as
written stays right when reworded. For each pair of arms: the questions only one of them gets right, with a
two-sided sign test on those. Totals of 10-15% on 255 questions move by a few answers, so the pairs say
more than the totals.

    python pilots/paired.py v4 loraA loraB
"""
import json
import sys
from itertools import combinations
from math import comb

from paths import OUT

KNOW = ("general", "manipur")


def load(path):
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def sign_test(b, c):
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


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
    main(sys.argv[1:] or ["v4", "loraA", "loraB"])
