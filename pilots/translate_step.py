"""Is the lost answer a translation problem? For the knowledge questions an arm answers right in English
inside its thinking (as pilots/writing_step.py counts them), ask the same model to translate that English
answer into Mayek, with thinking off and the apps' translation prompt. Score with `bench.mayekqa score`
as usual, then compare question by question with the Mayek answer it wrote after </think>.
  python pilots/translate_step.py generate URL ARM     # writes translate_ARM.jsonl in PILOT_OUT
  python -m bench.mayekqa score $PILOT_OUT/translate_ARM.jsonl ...
  python pilots/translate_step.py compare v4 loraD ... # needs translate_ARM.scored.jsonl
"""
import json
import sys
from math import comb

from paths import OUT
from bench.mayekqa import BLOCK, complete_llamacpp, load_block, render_prompt
from data_pipeline.build_chat import APP_EN2MNI

KNOW = ("general", "manipur")


def english_answer(r):
    t = r.get("reasoning", "")
    return t.split("The answer in English:", 1)[1].strip() if "The answer in English:" in t else ""


def knew(arm):
    rows = [r for r in map(json.loads, open(OUT / f"think_{arm}.scored.jsonl", encoding="utf-8")) if r["cat"] in KNOW]
    return [r for r in rows if any(g.lower() in english_answer(r).lower() for g in r["gold_en"])]


def source(r):
    """The first line of the English answer that holds a gold answer (usually the only line)."""
    lines = [l.strip() for l in english_answer(r).splitlines() if l.strip()]
    hit = [l for l in lines if any(g.lower() in l.lower() for g in r["gold_en"])]
    return (hit or lines)[0][:400]


def sign_p(a, b):
    n, k = a + b, min(a, b)
    return round(min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n), 3) if n else 1.0


def generate(url, arm):
    rows = knew(arm)
    p = lambda t: render_prompt([{"role": "user", "content": f"{APP_EN2MNI}\n\n{t}"}], think=False)
    outs = complete_llamacpp([p(source(r)) for r in rows], url, 120, block=load_block(BLOCK))
    with open(OUT / f"translate_{arm}.jsonl", "w", encoding="utf-8") as f:
        for r, o in zip(rows, outs):
            f.write(json.dumps({"model": f"{arm}-translate", "id": r["id"], "q": r["q"], "answer": o,
                                "source": source(r)}, ensure_ascii=False) + "\n")


def compare(arms):
    res = {}
    for a in arms:
        think = {r["id"]: r for r in knew(a)}
        tr = {r["id"]: r for r in map(json.loads, open(OUT / f"translate_{a}.scored.jsonl", encoding="utf-8"))}
        ids = [i for i in think if i in tr]
        only_t = [i for i in ids if tr[i]["correct"] and not think[i]["correct"]]
        only_k = [i for i in ids if think[i]["correct"] and not tr[i]["correct"]]
        res[a] = {"n": len(ids), "thinking_right": sum(think[i]["correct"] for i in ids),
                  "translation_right": sum(bool(tr[i]["correct"]) for i in ids),
                  "only_translation": len(only_t), "only_thinking": len(only_k),
                  "sign_test_p": sign_p(len(only_t), len(only_k)),
                  "rows": [{"id": i, "source": tr[i]["source"], "thinking": think[i]["answer"],
                            "translation": tr[i]["answer"], "back": tr[i]["back"],
                            "thinking_right": think[i]["correct"], "translation_right": tr[i]["correct"]}
                           for i in ids]}
    print(json.dumps({a: {k: v for k, v in r.items() if k != "rows"} for a, r in res.items()}, indent=1))
    json.dump(res, open(OUT / "translate_step.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "generate":
        generate(sys.argv[2], sys.argv[3])
    else:
        compare(sys.argv[2:])
