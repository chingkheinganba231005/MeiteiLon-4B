"""The second pass for a model trained on the full v5 data: the kind of rows the pilots trained v4 on once
more, taken from the model's own v5 file.

Each pilot arm trained v4 once more on about 4,000 rows, seven in ten of them v5's own chat rows (the seed,
its thinking rows, the contrast and small-talk chats, the told-name rows) and the rest chats and Wikipedia
questions. In the full v5 data those chat rows are 2.2% of the rows. v4 trained on its seed at 0.9% of its
data and never learnt parts of it: 63 of its rows name its maker, and it names its maker in none of 8
answers. This takes the pilots' kinds of rows from sft_v5.jsonl in arm Y's numbers: every row of those
kinds, and of the sentence sheet's ways when the data has them, with 883 chats and 299 Wikipedia questions
at random (Y had 883 and 299).

  python pilots/make_topup.py $SFT/sft_v5.jsonl $SFT/topup.jsonl
  python pilots/lora_train.py --model <the SFT model> --train $SFT/topup.jsonl --out lora_top --merge <dir>
"""
import collections
import json
import random
import sys

KINDS = ("chat_seed", "seed_pivot", "chat_contrast", "chat_casual", "native_ways")
OTHER = {"chat_mni": 883, "wiki_qa": 299}


def topup_rows(rows: list[dict], seed: int = 0) -> list[dict]:
    keep = [r for r in rows if r["source"] in KINDS]
    rng = random.Random(seed)
    for src, n in OTHER.items():
        pool = [r for r in rows if r["source"] == src]
        keep += rng.sample(pool, min(n, len(pool)))
    return [{k: r[k] for k in ("prompt", "completion", "source")} for r in keep]


if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    with open(src, encoding="utf-8") as f:
        rows = topup_rows([json.loads(line) for line in f])
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{out}: {len(rows)} rows", dict(collections.Counter(r["source"] for r in rows)))
