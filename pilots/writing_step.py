"""Where thinking mode loses answers: for each arm, the knowledge questions whose English answer in the
thinking already holds a gold answer, and how many of those end as a right Mayek answer after </think>.
The rest were lost in writing the answer in Mayek, mostly its names and terms (Canberra as "Canada").
Also counts answers left empty because the turn ended inside the thinking.
  python pilots/writing_step.py v4 loraA loraC loraD loraE loraF
"""
import json
import sys

from paths import OUT

KNOW = ("general", "manipur")


def english_answer(r):
    t = r.get("reasoning", "")
    return t.split("The answer in English:", 1)[1] if "The answer in English:" in t else ""


out = {}
for a in sys.argv[1:]:
    rows = [r for r in map(json.loads, open(OUT / f"think_{a}.scored.jsonl", encoding="utf-8")) if r["cat"] in KNOW]
    knew = [r for r in rows if any(g.lower() in english_answer(r).lower() for g in r["gold_en"])]
    written = [r for r in knew if r["answer"].strip()]
    out[a] = {"n": len(rows), "right": sum(r["correct"] for r in rows), "english_right": len(knew),
              "mayek_right_of_those": sum(r["correct"] for r in knew),
              "kept_pct": round(100 * sum(r["correct"] for r in knew) / max(len(knew), 1), 1),
              "empty_answers": sum(not r["answer"].strip() for r in rows), "empty_of_english_right": len(knew) - len(written)}
print(json.dumps(out, indent=1))
