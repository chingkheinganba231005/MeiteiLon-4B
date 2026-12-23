"""The native speaker's ways of saying everyday sentences, read back into English (bench/native_ways.jsonl,
made by `python -m data_pipeline.ways bench` from the filled sentence sheet).

Each sentence that kept a way back has all its ways here. The held-out way was never trained on; the others
are in the v5 chat data, so the 4B saw them and v4 did not. Each way is translated into English with the
apps' instruction and settings (bench/app_mt.py) and scored with chrF++ against the sheet's English, held-out
and trained ways apart.

  python -m bench.native_ways --backend llamacpp --url http://127.0.0.1:8090 --name 4b-q8 --block --out results/native_ways_4b_q8.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench.app_mt import MAX_NEW, app_prompt, score  # noqa: E402
from bench.mayekqa import BLOCK, complete_hf, complete_llamacpp, load_block  # noqa: E402

ITEMS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native_ways.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["hf", "llamacpp"], required=True)
    ap.add_argument("--model", help="HF model path or repo (hf backend)")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="llama.cpp server (llamacpp backend)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--items", default=ITEMS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--repeat-penalty", type=float, default=1.1, help="the apps use 1.1")
    ap.add_argument("--block", nargs="?", const=BLOCK, default=None,
                    help="block the misspelt-word tokens like the apps (default list: tokenizer/misspelt_tokens.json)")
    a = ap.parse_args()

    with open(a.items, encoding="utf-8") as f:
        items = [json.loads(l) for l in f]
    prompts = [app_prompt(x["mni"], "mni", "en") for x in items]
    t0 = time.time()
    if a.backend == "hf":
        hyps = complete_hf(prompts, a.model, MAX_NEW, a.batch, a.adapter, a.repeat_penalty, load_block(a.block))
    else:
        hyps = complete_llamacpp(prompts, a.url, MAX_NEW, a.repeat_penalty, load_block(a.block))
    report = {}
    for split in ("heldout", "train"):
        k = [i for i, x in enumerate(items) if x["split"] == split]
        if k:
            report[split] = score([hyps[i] for i in k], [items[i]["en"] for i in k], "en")
    name = a.name or a.model or a.url
    out = {"model": name, "repeat_penalty": a.repeat_penalty, "blocked_tokens": len(load_block(a.block) or []),
           "seconds": round(time.time() - t0), "scores": report,
           "outputs": [{**x, "out": h} for x, h in zip(items, hyps)]}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({name: report}, indent=1))


if __name__ == "__main__":
    main()
