"""How close is the model to the right Mayek word? For each test word (rows of a dose_*.json or
glossary_*.json file), with the eval prompt "Translate into Manipuri (Meetei Mayek):\n\n{en}", using the
model's full bf16 weights (V4_HF, plus a LoRA adapter if given): the log-probability of the glossary's
Mayek word, that of the first Mayek word the tested model actually wrote (ANSWER_FIELD of the rows), and
the rank of the right word's first token at the first answer position. The summary counts, for the words
the model got wrong, how many have the right word within 2 nats of the wrong one (or likelier).
  python pilots/probe.py $PILOT_OUT/dose_v4.json alone $PILOT_OUT/probe_v4.json [ADAPTER_DIR]
"""
import json
import math
import re
import statistics
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from paths import V4_HF
from training.chat_format import render_prompt

MNI_WORD = re.compile(r"[\uabc0-\uabea\uabec\uabed]+")
items_path, field, out = sys.argv[1:4]
adapter = sys.argv[4] if len(sys.argv) > 4 else None
torch.set_num_threads(4)
tok = AutoTokenizer.from_pretrained(V4_HF)
model = AutoModelForCausalLM.from_pretrained(V4_HF, dtype=torch.bfloat16)
if adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, adapter)
    model = model.merge_and_unload()
model.eval()

rows = json.load(open(items_path, encoding="utf-8"))["rows"]


@torch.no_grad()
def score(prompt_ids, cont_ids):
    ids = torch.tensor([prompt_ids + cont_ids])
    logits = model(ids).logits[0].float()
    lp = torch.log_softmax(logits, -1)
    n = len(prompt_ids)
    total = sum(lp[n - 1 + i, t].item() for i, t in enumerate(cont_ids))
    first = lp[n - 1]
    return total, first


res = []
for k, r in enumerate(rows):
    p = tok(render_prompt([{"role": "user", "content": f"Translate into Manipuri (Meetei Mayek):\n\n{r['en']}"}],
                          think=False), add_special_tokens=False)["input_ids"]
    gold = tok(r["mni"], add_special_tokens=False)["input_ids"]
    lp_gold, first = score(p, gold)
    rank = int((first > first[gold[0]]).sum().item()) + 1
    words = MNI_WORD.findall(r.get(field, "") or "")
    lp_said = None
    if words and words[0] != r["mni"]:
        lp_said, _ = score(p, tok(words[0], add_special_tokens=False)["input_ids"])
    res.append({"en": r["en"], "mni": r["mni"], "group": r.get("dose", r.get("part")), "said": words[0] if words else "",
                "right": bool(r.get(f"{field}_right", r.get("right"))), "lp_gold": round(lp_gold, 3),
                "lp_said": None if lp_said is None else round(lp_said, 3), "first_rank": rank, "gold_tokens": len(gold)})
    if k % 50 == 0:
        print(f"  {k + 1}/{len(rows)}", flush=True)

summ = {}
for g in sorted({x["group"] for x in res}, key=str):
    xs = [x for x in res if x["group"] == g]
    wrong = [x for x in xs if not x["right"] and x["lp_said"] is not None]
    summ[str(g)] = {"n": len(xs), "right": sum(x["right"] for x in xs),
                    "first_top1": sum(x["first_rank"] == 1 for x in xs), "first_top5": sum(x["first_rank"] <= 5 for x in xs),
                    "first_top20": sum(x["first_rank"] <= 20 for x in xs),
                    "median_lp_gold": round(statistics.median(x["lp_gold"] for x in xs), 2),
                    "median_p_gold": round(math.exp(statistics.median(x["lp_gold"] for x in xs)), 4),
                    "wrong_n": len(wrong),
                    "wrong_median_gap": round(statistics.median(x["lp_said"] - x["lp_gold"] for x in wrong), 2) if wrong else None,
                    "wrong_within_2": sum(x["lp_said"] - x["lp_gold"] <= 2 for x in wrong)}
json.dump({"summary": summ, "rows": res}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(summ, indent=1))
