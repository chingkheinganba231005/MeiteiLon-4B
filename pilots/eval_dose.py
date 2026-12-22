"""Dose test (dose_test.json, written by make_dose_pilot.py): each word translated alone into Mayek, and the
held-out BPCC sentence that uses it translated with the apps' prompt, both with the apps' settings. A word is
right if the answer holds the glossary's Mayek word, bare or with a case ending. chrF++ of the sentences
against BPCC's reference shows whether the drill hurts translation as a whole.
  python pilots/eval_dose.py URL NAME OUT.json
  python pilots/eval_dose.py compare BASE.json ARM.json     # word by word, per dose, with a sign test
"""
import json
import sys
from math import comb

from paths import OUT
from data_pipeline.glossary import MNI_WORD, SUFFIXES


def right(answer, mni):
    return any(w == mni or (w.startswith(mni) and w[len(mni):] in SUFFIXES) for w in MNI_WORD.findall(answer))


def sign_p(a, b):
    n, k = a + b, min(a, b)
    return round(min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n), 3) if n else 1.0


def run(url, name, out):
    from bench.mayekqa import BLOCK, complete_llamacpp, load_block, render_prompt
    from data_pipeline.build_chat import APP_EN2MNI
    from sacrebleu.metrics import CHRF

    T = json.load(open(OUT / "dose_test.json", encoding="utf-8"))
    block = load_block(BLOCK)
    p = lambda t: render_prompt([{"role": "user", "content": t}], think=False)
    alone = complete_llamacpp([p(f"Translate into Manipuri (Meetei Mayek):\n\n{x['en']}") for x in T], url, 20, block=block)
    sents = complete_llamacpp([p(f"{APP_EN2MNI}\n\n{x['sentence']}") for x in T], url, 120, block=block)
    rows = [{**x, "alone": a, "alone_right": right(a, x["mni"]), "translation": s, "in_sentence_right": right(s, x["mni"])}
            for x, a, s in zip(T, alone, sents)]
    res = {"name": name, "chrf": round(CHRF(word_order=2).corpus_score(sents, [[x["reference"] for x in T]]).score, 1)}
    for d in sorted({x["dose"] for x in T}):
        g = [r for r in rows if r["dose"] == d]
        res[f"dose{d}"] = {"n": len(g), "alone_pct": round(100 * sum(r["alone_right"] for r in g) / len(g), 1),
                           "in_sentence_pct": round(100 * sum(r["in_sentence_right"] for r in g) / len(g), 1)}
    json.dump({"summary": res, "rows": rows}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res))


def compare(base, arm):
    B, A = (json.load(open(f, encoding="utf-8")) for f in (base, arm))
    b = {r["en"]: r for r in B["rows"]}
    res = {"base": B["summary"]["name"], "arm": A["summary"]["name"]}
    for d in sorted({r["dose"] for r in A["rows"]}):
        g = [r for r in A["rows"] if r["dose"] == d]
        res[f"dose{d}"] = {}
        for k in ("alone_right", "in_sentence_right"):
            gain = sum(1 for r in g if r[k] and not b[r["en"]][k])
            loss = sum(1 for r in g if b[r["en"]][k] and not r[k])
            res[f"dose{d}"][k.replace("_right", "")] = {"base": sum(b[r["en"]][k] for r in g), "arm": sum(r[k] for r in g),
                                                       "gained": gain, "lost": loss, "p": sign_p(gain, loss)}
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        compare(*sys.argv[2:4])
    else:
        run(*sys.argv[1:4])
