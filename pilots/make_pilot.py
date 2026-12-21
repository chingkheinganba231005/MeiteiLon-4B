"""Pilot data for question-wording robustness, from v4's own training rows.

T1 (test): 200 short Mayek questions v4 was trained on, each with its trained answer and up to two
reworded forms (rule rewrites, and typing slips). The pilot never trains on these questions in any form.
train_A / train_B: 1,000 other trained questions with the same answers. A keeps every question as it is;
B rewords half of them. Same rows, same answers, same number of tokens: only the wording differs.
"""
import json, random, re

from paths import OUT, SFT_V4
from data_pipeline.paraphrase import variants, lexicon

SRC = {"chat_seed", "chat_mni", "wiki_qa"}


def q_of(p):
    return p.split("<|im_start|>user\n")[-1].split("<|im_end|>")[0]


def ok(r):
    q = q_of(r["prompt"])
    return (r["source"] in SRC and r["prompt"].count("<|im_start|>user") == 1 and "<|im_start|>system" not in r["prompt"]
            and len(q) <= 120 and len(r["completion"]) <= 600 and re.search("[\uabc0-\uabff]", q)
            and not re.search("[A-Za-z]{3}", q))


rows = [r for r in map(json.loads, open(SFT_V4, encoding="utf-8")) if ok(r)]
# one row per question (chat_seed repeats Mayek rows three times)
seen, uniq = set(), []
for r in rows:
    q = q_of(r["prompt"])
    if q not in seen:
        seen.add(q); uniq.append(r)
lex = lexicon()
rng = random.Random(1)
rng.shuffle(uniq)
test, train, i = [], [], 0
for r in uniq:
    q = q_of(r["prompt"])
    rw = variants(q, rng, 1, typo_rate=0, lex=lex, min_rewrites=1, tries=30)
    sl = variants(q, rng, 1, rewrite=False, tries=30)
    if len(test) < 200 and rw and sl:
        test.append({"id": r["id"], "source": r["source"], "q": q, "rewrite": rw[0], "slip": sl[0],
                     "ref": r["completion"].replace("<|im_end|>", "").strip()})
    elif len(train) < 1000 and (rw or sl):
        train.append((r, q, (rw or sl)[0], (sl or rw)[0]))
    if len(test) >= 200 and len(train) >= 1000:
        break
with open(OUT / "test_T1.jsonl", "w", encoding="utf-8") as f:
    for t in test:
        f.write(json.dumps(t, ensure_ascii=False) + "\n")
for arm in "AB":
    with open(OUT / f"train_{arm}.jsonl", "w", encoding="utf-8") as f:
        for k, (r, q, rw, sl) in enumerate(train):
            p = r["prompt"]
            if arm == "B" and k % 2 == 1:  # half reworded: alternate rule rewrites and typing slips
                p = p.replace(q, rw if k % 4 == 1 else sl)
            f.write(json.dumps({"prompt": p, "completion": r["completion"], "source": r["source"]}, ensure_ascii=False) + "\n")
from collections import Counter
print(len(test), Counter(t["source"] for t in test), len(train), Counter(r["source"] for r, *_ in train))
