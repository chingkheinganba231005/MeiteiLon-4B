"""Thinking arm (D) of the pilot: train_A's 1,000 rows plus (1) every hand-written seed question (identity,
limits, small talk, Manipur, everyday facts) as a thinking row: English question and answer inside <think>,
the Mayek answer after it, and (2) 1,000 more translated chats in the same form, chosen from those v4 did
not already train as thinking rows. T1's questions and MayekQA's are left out."""
import gzip, json, random

from paths import OUT, REPO, SFT_V4
from data_pipeline import chat_seed as CS
from data_pipeline.build_chat import _pool_messages, pivot_reasoning, pool_ok
from training.chat_format import render_completion, render_prompt

R = REPO / "data_pipeline" / "chat"
it2 = json.load(open(R / "seed_it2.json", encoding="utf-8"))
mni = lambda s: CS.OVERRIDES.get(s) or CS.fix_mni(it2[s])  # noqa: E731


def think_row(q_mni, q_en, a_en, a_mni, source):
    return {"prompt": render_prompt([{"role": "user", "content": q_mni}], think=True),
            "completion": render_completion(a_mni, pivot_reasoning(q_en, a_en)), "source": source}


rows = []
for name, groups in CS.SETS:
    for qs, ans in groups:
        pairs = [(mni(q), q) for q in qs] + [(n, qs[0]) for n in CS.NATIVE_Q.get(qs[0], [])]
        for qi, (qm, qe) in enumerate(pairs):
            a = ans[qi % len(ans)]
            r = think_row(qm, qe, a, mni(a), "seed_pivot")
            if not CS.has_other_script(r["prompt"] + r["completion"]):
                rows.append(r)
n_seed = len(rows)

t1 = {json.loads(l)["id"] for l in open(OUT / "test_T1.jsonl", encoding="utf-8")}
done = {json.loads(l)["id"][len("pivot-"):] for l in open(SFT_V4, encoding="utf-8") if '"chat_pivot"' in l}
pool = [json.loads(l) for l in gzip.open(R / "chat_mni.jsonl.gz", "rt", encoding="utf-8")]
cand = []
for r in pool:
    if not pool_ok(r) or len(r["messages"]) != 2 or f"chat-{r['id']}" in t1 or r["id"] in done:
        continue
    m = _pool_messages(r)
    (qe, ae), (qm, am) = [x["content"] for x in r["messages"]], [x["content"] for x in m]
    if len(qm) <= 120 and len(am) <= 600 and len(ae) <= 600:
        cand.append(think_row(qm, qe, ae, am, "chat_pivot"))
rng = random.Random(0)
rows += rng.sample(cand, 1000)
rows += [json.loads(l) for l in open(OUT / "train_A.jsonl", encoding="utf-8")]
rng.shuffle(rows)
with open(OUT / "train_D.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"{n_seed} seed thinking rows, 1000 of {len(cand)} chat thinking rows, {len(rows)} rows -> {OUT / 'train_D.jsonl'}")
