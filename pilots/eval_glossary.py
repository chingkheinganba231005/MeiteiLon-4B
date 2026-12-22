"""Glossary test: 300 glossary words arm H trained on and 300 it did not (glossary_test.json, written by
make_glossary_pilot.py), each translated alone into Mayek with the apps' settings. A word is right if the
answer holds the glossary's Mayek word, bare or with a case ending (ꯄꯦꯔꯤꯁ, ꯄꯦꯔꯤꯁꯇ).
  python pilots/eval_glossary.py URL NAME OUT.json
"""
import json
import sys

from paths import OUT
from bench.mayekqa import BLOCK, complete_llamacpp, load_block, render_prompt
from data_pipeline.glossary import MNI_WORD, SUFFIXES

url, name, out = sys.argv[1:4]
T = json.load(open(OUT / "glossary_test.json", encoding="utf-8"))
block = load_block(BLOCK)
p = lambda t: render_prompt([{"role": "user", "content": f"Translate into Manipuri (Meetei Mayek):\n\n{t}"}], think=False)


def right(answer, mni):
    return any(w == mni or (w.startswith(mni) and w[len(mni):] in SUFFIXES) for w in MNI_WORD.findall(answer))


res, rows = {"name": name}, []
for part in ("trained", "held"):
    items = T[part]
    outs = complete_llamacpp([p(x["en"]) for x in items], url, 20, block=block)
    ok = [right(o, x["mni"]) for o, x in zip(outs, items)]
    res[f"{part}_pct"] = round(100 * sum(ok) / len(items), 1)
    rows += [{**x, "part": part, "answer": o, "right": k} for x, o, k in zip(items, outs, ok)]
json.dump({"summary": res, "rows": rows}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(res))
