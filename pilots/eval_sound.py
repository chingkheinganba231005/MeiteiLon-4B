"""Sound test: the names test's 236 Mayek names, written in Latin letters by sound with the apps' settings,
scored against mayek/romanize.py (exact match and chrF++). Shows whether a model can sound out Mayek at all.
With --write it goes the other way: the Latin sound spelling (mayek/romanize.py) written in Mayek, scored
against the name as the names test counts it (punctuation dropped, ꯢ read as ꯏ).
  python pilots/eval_sound.py URL NAME OUT.json [--write]
"""
import json, re, sys

from paths import NAMES
from bench.mayekqa import BLOCK, complete_llamacpp, load_block, render_prompt
from mayek.romanize import romanize
from sacrebleu.metrics import CHRF

url, name, out = sys.argv[1:4]
write = "--write" in sys.argv[4:]
items = json.load(open(NAMES, encoding="utf-8"))["test_translit"]
if write:
    nm = lambda s: " ".join(re.sub(r"[꯫.,!?\"'()\-]", " ", s.replace("ꯢ", "ꯏ")).split())  # noqa: E731
    p = lambda t: render_prompt([{"role": "user", "content": f"Write this in Meetei Mayek, the way it sounds:\n\n{t}"}], think=False)  # noqa: E731
    got = complete_llamacpp([p(romanize(x["mni"])) for x in items], url, 40, block=load_block(BLOCK))
    ref, hyp = [nm(x["mni"]) for x in items], [nm(g) for g in got]
    res = {"name": name, "n": len(items), "write_exact": round(100 * sum(h == r for h, r in zip(hyp, ref)) / len(items), 1),
           "write_chrf": round(CHRF(word_order=2).corpus_score(hyp, [ref]).score, 1)}
    json.dump({"summary": res, "rows": [{**x, "sound": romanize(x["mni"]), "written": g} for x, g in zip(items, got)]},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res))
    sys.exit()
p = lambda t: render_prompt([{"role": "user", "content": f"Write this in Latin letters, the way it sounds:\n\n{t}"}], think=False)
got = complete_llamacpp([p(x["mni"]) for x in items], url, 40, block=load_block(BLOCK))
norm = lambda s: " ".join(re.sub(r"[^a-z ]", " ", s.lower()).split())
ref = [norm(romanize(x["mni"])) for x in items]
hyp = [norm(g) for g in got]
res = {"name": name, "n": len(items), "sound_exact": round(100 * sum(h == r for h, r in zip(hyp, ref)) / len(items), 1),
       "sound_chrf": round(CHRF(word_order=2).corpus_score(hyp, [ref]).score, 1)}
json.dump({"summary": res, "rows": [{**x, "sound": g, "ref": r} for x, g, r in zip(items, got, ref)]},
          open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(res))
