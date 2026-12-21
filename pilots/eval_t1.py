"""Answer the T1 questions as written, reworded and mistyped, through a llama.cpp server (the apps'
prompt, greedy, repeat penalty 1.1, misspelt tokens blocked), and compare each answer with the answer
the model was trained on (chrF++) and with the answer to the question as written.
  python pilots/eval_t1.py URL NAME OUT.json
"""
import json, sys

from paths import OUT
from bench.mayekqa import BLOCK, complete_llamacpp, load_block, prompt
from sacrebleu.metrics import CHRF

url, name, out = sys.argv[1:4]
items = [json.loads(l) for l in open(OUT / "test_T1.jsonl", encoding="utf-8")]
block = load_block(BLOCK)
chrf = CHRF(word_order=2)
ans = {}
for form in ("q", "rewrite", "slip"):
    ans[form] = complete_llamacpp([prompt(x[form]) for x in items], url, 200, block=block)
s = lambda h, r: chrf.sentence_score(h, [r]).score
res = {"name": name, "n": len(items)}
for form in ("q", "rewrite", "slip"):
    sc = [s(a, x["ref"]) for a, x in zip(ans[form], items)]
    res[f"chrf_ref_{form}"] = round(sum(sc) / len(sc), 2)
    res[f"recall50_{form}"] = round(100 * sum(v >= 50 for v in sc) / len(sc), 1)
for form in ("rewrite", "slip"):
    sc = [s(a, b) for a, b in zip(ans[form], ans["q"])]
    res[f"same_as_q_{form}"] = round(sum(sc) / len(sc), 2)
json.dump({"summary": res, "answers": [{**x, **{f"ans_{f}": ans[f][i] for f in ans}} for i, x in enumerate(items)]},
          open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(res, indent=1))
