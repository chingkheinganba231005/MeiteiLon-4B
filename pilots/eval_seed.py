"""Does a model file keep what v4 was taught? Every Mayek seed question in v4's SFT data (identity, the user's
own name, limits, small talk, Manipur, general facts: data_pipeline/chat_seed.py, 282 questions), asked
once with the apps' settings. Each answer is scored by chrF++ against the nearest of the answers v4 was
taught for that question (one to three), and counts as kept at 70 or more. Where every taught answer names
the assistant (ꯃꯤꯇꯩꯂꯣꯟ), the answer must name it too.

This measures how much of the training a file keeps, not how well a model answers new questions: these
are training questions, so it is for telling apart files of the same model (GGUF types, importance
matrices) and the pilot's arms trained on top of it, not models trained apart. With --reworded each question is asked once in another form, as MayekQA-para
makes them (data_pipeline/paraphrase.py): a native-confirmed rewrite where a rule applies, else a typing
slip. Questions with neither are left out.
  python pilots/eval_seed.py URL NAME OUT.json [--reworded]
  python pilots/eval_seed.py compare BASE.json OTHER.json     # question by question, with sign tests
"""
import collections
import json
import random
import sys

from paths import SFT_V4
from eval_dose import sign_p

NAME = "ꯃꯤꯇꯩꯂꯣꯟ"
SETS = ("identity", "who_am_i", "limits", "smalltalk", "manipur", "general")


def questions():
    taught = collections.defaultdict(set)
    for path in (SFT_V4, str(SFT_V4).replace(".jsonl", ".val.jsonl")):
        with open(path, encoding="utf-8") as f:
            for r in map(json.loads, f):
                task = r.get("task", "")
                if r.get("source") == "chat_seed" and task.removeprefix("seed_") in SETS:
                    q = r["prompt"].split("<|im_start|>user\n", 1)[1].split("<|im_end|>")[0]
                    taught[(task.removeprefix("seed_"), q)].add(r["completion"].removesuffix("<|im_end|>").strip())
    return [{"set": s, "q": q, "taught": sorted(a)} for (s, q), a in sorted(taught.items())]


def reworded(items, seed=0):
    from data_pipeline.paraphrase import lexicon, variants
    lex, rng, out = lexicon(), random.Random(seed), []
    for x in items:
        v = (variants(x["q"], rng, 1, typo_rate=0, lex=lex, min_rewrites=1, tries=30)
             or variants(x["q"], rng, 1, rewrite=False, tries=30))
        if v:
            out.append({**x, "asked": v[0]})
    return out


def run(url, name, out, *flags):
    from bench.mayekqa import BLOCK, complete_llamacpp, load_block, render_prompt
    from sacrebleu.metrics import CHRF

    chrf = CHRF(word_order=2)
    items = reworded(questions()) if "--reworded" in flags else questions()
    answers = complete_llamacpp([render_prompt([{"role": "user", "content": x.get("asked", x["q"])}], think=False)
                                 for x in items], url, 200, block=load_block(BLOCK))
    rows = []
    for x, a in zip(items, answers):
        best = max(chrf.sentence_score(a.strip(), [t]).score for t in x["taught"])
        named = all(NAME in t for t in x["taught"])
        rows.append({**x, "answer": a, "chrf": round(best, 1), "kept": best >= 70,
                     "names_it": (NAME in a) if named else None})
    res = {"name": name}
    for s in SETS + ("all",):
        g = [r for r in rows if s in (r["set"], "all")]
        n = [r for r in g if r["names_it"] is not None]
        res[s] = {"n": len(g), "kept": sum(r["kept"] for r in g), "mean_chrf": round(sum(r["chrf"] for r in g) / len(g), 1),
                  "named": f"{sum(r['names_it'] for r in n)}/{len(n)}" if n else None}
    json.dump({"summary": res, "rows": rows}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res))


def compare(base, other, resamples=1000):
    B, A = (json.load(open(f, encoding="utf-8"))["rows"] for f in (base, other))
    b = {(r["set"], r["q"]): r for r in B}
    res = {}
    for s in SETS + ("all",):
        g = [r for r in A if s in (r["set"], "all")]
        pairs = [(b[(r["set"], r["q"])], r) for r in g]
        out = {}
        for k in ("kept", "names_it"):
            pp = [(x[k], y[k]) for x, y in pairs if x[k] is not None]
            gain, loss = sum(y and not x for x, y in pp), sum(x and not y for x, y in pp)
            out[k] = {"base": sum(x for x, _ in pp), "other": sum(y for _, y in pp), "gained": gain, "lost": loss,
                      "p": sign_p(gain, loss)}
        d = [y["chrf"] - x["chrf"] for x, y in pairs]
        rng = random.Random(0)
        boot = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(resamples))
        out["chrf_diff"] = {"mean": round(sum(d) / len(d), 2),
                            "ci95": [round(boot[int(0.025 * resamples) - 1], 2), round(boot[int(0.975 * resamples) - 1], 2)]}
        res[s] = out
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        compare(*sys.argv[2:4])
    else:
        run(*sys.argv[1:])
