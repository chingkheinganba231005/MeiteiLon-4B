"""Dose test (dose_test.json, written by make_dose_pilot.py): each word translated alone into Mayek, and the
held-out BPCC sentence that uses it translated with the apps' prompt, both with the apps' settings. A word is
right if the answer holds the glossary's Mayek word, bare or with a case ending. chrF++ of the sentences
against BPCC's reference shows whether the drill hurts translation as a whole.
  python pilots/eval_dose.py URL NAME OUT.json
  python pilots/eval_dose.py compare BASE.json ARM.json     # word by word, per dose, with a sign test
  python pilots/eval_dose.py totals BASE.json OTHER.json     # all doses together, and chrF++ on the distinct
                                                            # sentences with a paired bootstrap (two files of a model)
  python pilots/eval_dose.py drill BASE.json ARM.json [2,6,16]   # the words drilled at those doses against the
                                                            # words drilled at none: how much more they gain
                                                            # from BASE, in points, with a permutation test
  python pilots/eval_dose.py drill dose_loraA.json dose_loraJ.json drill_words.json   # arm J: the words its
                                                            # drill has against the dose-0 words it keeps out
Two arms trained on different rows also train in different orders, and the order alone can move a test as far
as the rows under test (control W, results/pilots/README.md). The undrilled words share the arm's order, so the
drilled words' gain over theirs is the drill's.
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


def totals(base, other, resamples=1000):
    import random
    from sacrebleu.metrics import CHRF
    B, A = (json.load(open(f, encoding="utf-8"))["rows"] for f in (base, other))
    b = {r["en"]: r for r in B}
    res = {}
    for k in ("alone_right", "in_sentence_right"):
        gain = sum(1 for r in A if r[k] and not b[r["en"]][k])
        loss = sum(1 for r in A if b[r["en"]][k] and not r[k])
        res[k.replace("_right", "")] = {"base": sum(r[k] for r in B), "other": sum(r[k] for r in A),
                                        "gained": gain, "lost": loss, "p": sign_p(gain, loss)}
    sents = {}
    for r in A:   # a sentence that holds two test words is translated the same way both times: count it once
        sents.setdefault(r["sentence"], (r["reference"], b[r["en"]]["translation"], r["translation"]))
    refs, h0, h1 = zip(*sents.values())
    chrf = CHRF(word_order=2)
    score = lambda hyp, idx: chrf.corpus_score([hyp[i] for i in idx], [[refs[i] for i in idx]]).score  # noqa: E731
    idx = range(len(refs))
    s0, s1 = score(h0, idx), score(h1, idx)
    rng = random.Random(0)
    diffs = sorted(score(h1, smp) - score(h0, smp) for smp in
                   ([rng.randrange(len(refs)) for _ in idx] for _ in range(resamples)))
    per = [chrf.sentence_score(y, [r]).score - chrf.sentence_score(x, [r]).score for r, x, y in zip(refs, h0, h1)]
    res["sentences"] = {"n": len(refs), "chrf_base": round(s0, 2), "chrf_other": round(s1, 2), "diff": round(s1 - s0, 2),
                        "ci95": [round(diffs[int(0.025 * resamples) - 1], 2), round(diffs[int(0.975 * resamples) - 1], 2)],
                        "better": sum(d > 0 for d in per), "worse": sum(d < 0 for d in per)}
    print(json.dumps(res, indent=1))
    return res


def drill(base, arm, doses="2,6,16", resamples=10000):
    """Words drilled at `doses` (or, given a drill_words.json, the words that file drills) against the words
    drilled at none (dose 0, which no arm drills), each word's change from base to arm
    (+1, 0 or -1), alone and in its sentence: the drilled words' mean change less the others', in points, and
    the share of random relabellings of the words that give a difference as large or larger either way."""
    import random
    B, A = (json.load(open(f, encoding="utf-8"))["rows"] for f in (base, arm))
    b = {r["en"]: r for r in B}
    if str(doses).endswith(".json"):
        listed = {w.lower() for w in json.load(open(doses, encoding="utf-8"))["drilled"]}
        on_word = lambda r: r["dose"] != 0 and r["en"].lower() in listed  # noqa: E731
        assert not any(r["dose"] == 0 and r["en"].lower() in listed for r in A), "a dose-0 word is drilled"
    else:
        want = {int(d) for d in str(doses).split(",")}
        on_word = lambda r: r["dose"] in want  # noqa: E731
    res = {"base": base, "arm": arm, "drilled": str(doses)}
    for k in ("alone_right", "in_sentence_right"):
        ch = [(on_word(r), int(r[k]) - int(b[r["en"]][k])) for r in A if r["dose"] == 0 or on_word(r)]
        on = [c for d, c in ch if d]
        off = [c for d, c in ch if not d]
        diff = 100 * (sum(on) / len(on) - sum(off) / len(off))
        allc, n = on + off, len(on)
        rng = random.Random(0)
        hits = 0
        for _ in range(resamples):
            rng.shuffle(allc)
            hits += abs(100 * (sum(allc[:n]) / n - sum(allc[n:]) / (len(allc) - n))) >= abs(diff) - 1e-9
        res[k.replace("_right", "")] = {"drilled": n, "undrilled": len(off),
                                        "drilled_gain_points": round(100 * sum(on) / n, 1),
                                        "undrilled_gain_points": round(100 * sum(off) / len(off), 1),
                                        "difference_points": round(diff, 1), "p": round((hits + 1) / (resamples + 1), 4)}
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        compare(*sys.argv[2:4])
    elif sys.argv[1] == "totals":
        totals(*sys.argv[2:4])
    elif sys.argv[1] == "drill":
        drill(*sys.argv[2:5])
    else:
        run(*sys.argv[1:4])
