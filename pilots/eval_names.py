"""Names test: 236 held-out English/Meitei Mayek name pairs from Manipuri Wikipedia titles (sound-alike
spellings only; MayekQA's entities left out). The model translates each name both ways with the apps'
settings. Scores: exact match (Mayek: punctuation dropped, ꯢ read as ꯏ; English: case and punctuation
dropped) and chrF++.
  python pilots/eval_names.py URL NAME OUT.json
"""
import json, re, sys

from paths import NAMES
from bench.mayekqa import BLOCK, complete_llamacpp, load_block, render_prompt
from sacrebleu.metrics import CHRF

url, name, out = sys.argv[1:4]
items = json.load(open(NAMES, encoding="utf-8"))["test_translit"]
block = load_block(BLOCK)
p = lambda t: render_prompt([{"role": "user", "content": t}], think=False)
to_mni = complete_llamacpp([p(f"Translate into Manipuri (Meetei Mayek):\n\n{x['en']}") for x in items], url, 30, block=block)
to_en = complete_llamacpp([p(f"Translate into English:\n\n{x['mni']}") for x in items], url, 30, block=block)
nm = lambda s: " ".join(re.sub(r"[꯫.,!?\"'()\-]", " ", s.replace("ꯢ", "ꯏ")).split())
ne = lambda s: " ".join(re.sub(r"[^a-z ]", " ", s.lower().replace("-", " ")).split())
ch = CHRF(word_order=2)
res = {"name": name, "n": len(items),
       "en2mni_exact": round(100 * sum(nm(o) == nm(x["mni"]) for o, x in zip(to_mni, items)) / len(items), 1),
       "en2mni_chrf": round(ch.corpus_score([nm(o) for o in to_mni], [[nm(x["mni"]) for x in items]]).score, 1),
       "mni2en_exact": round(100 * sum(ne(o) == ne(x["en"]) for o, x in zip(to_en, items)) / len(items), 1),
       "mni2en_chrf": round(ch.corpus_score([ne(o) for o in to_en], [[ne(x["en"]) for x in items]]).score, 1)}
json.dump({"summary": res, "rows": [{**x, "to_mni": a, "to_en": b} for x, a, b in zip(items, to_mni, to_en)]},
          open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(res))
