"""How well a model read MayekQA's questions: the "The question in English:" line of its thinking against
the question's English original (chrF++, and the share read near-verbatim, chrF++ >= 70), over all questions
and over the knowledge questions alone (the behaviour questions are seed questions the models were trained on).
  python pilots/reading_score.py think_v4.jsonl think_loraA.jsonl ..."""
import json, sys

from sacrebleu.metrics import CHRF

from paths import REPO

ch = CHRF(word_order=2)
items = {json.loads(l)["id"]: json.loads(l) for l in open(REPO / "bench" / "mayekqa.jsonl", encoding="utf-8")}
for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    scores, know = [], []
    for r in rows:
        t = r.get("reasoning", "")
        q = t.split("The question in English:", 1)[1].split("The answer in English:")[0].strip() if "The question in English:" in t else ""
        scores.append(ch.sentence_score(q, [items[r["id"]]["q_en"]]).score)
        if items[r["id"]]["cat"] in ("general", "manipur"):
            know.append(scores[-1])
    n, k = len(scores), len(know)
    print(json.dumps({"file": path.split("/")[-1], "n": n, "read_chrf": round(sum(scores) / n, 1),
                      "read_ok_pct": round(100 * sum(s >= 70 for s in scores) / n, 1), "n_know": k,
                      "read_chrf_know": round(sum(know) / k, 1), "read_ok_pct_know": round(100 * sum(s >= 70 for s in know) / k, 1)}))
