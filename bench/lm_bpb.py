"""MayekBench / language modelling: bits-per-byte of any HF causal LM on held-out Mayek text.

Bits-per-byte (not per-token loss) is comparable across tokenizers.  Each document is scored
independently: we prepend the model's BOS if it has one, and long documents are scored with a
sliding window (stride = window/2, only the new half of each window is counted).

Usage:
  python -m bench.lm_bpb --model Qwen/Qwen3.5-0.8B-Base --data native-test [--max-docs 300]
Data choices: native-test, translit-test (from the corpus test split), smol (eval_sets),
flores-devtest / flores-dev (silver Mayek, bench/build_eval_sets.py), or a text file path.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MM = os.environ.get("MM_DATA", "/home/user/mm_data")


def load_eval_docs(name: str, max_docs: int | None = None) -> list[str]:
    if name in ("native-test", "translit-test", "native-val", "translit-val"):
        import pyarrow.parquet as pq

        cat, split = name.split("-")
        docs = []
        for f in sorted(glob.glob(os.path.join(MM, "corpus", split, f"{cat}-*.parquet"))):
            docs += pq.read_table(f, columns=["text"]).column("text").to_pylist()
    elif name.startswith("flores-"):
        p = os.path.join(MM, "bench", f"flores_{name.split('-', 1)[1]}.jsonl")
        docs = [json.loads(l)["mni_mtei"] for l in open(p, encoding="utf-8")]
    elif name == "smol":
        docs = [l.strip() for l in open(os.path.join(MM, "eval_sets", "smolsent_mni_mtei.txt"), encoding="utf-8") if l.strip()]
    else:
        docs = [l.rstrip("\n") for l in open(name, encoding="utf-8") if l.strip()]
    docs.sort(key=lambda d: hashlib.md5(d.encode()).hexdigest())  # deterministic subsample order
    return docs[:max_docs] if max_docs else docs


@torch.no_grad()
def _score_long(model, ids, window, device, dtype, p0=1):
    """Sliding-window NLL (nats) of ids[p0:] given everything before (ids[:p0] is the prefix)."""
    nll, n, stride, prev_end = 0.0, 0, window // 2, p0
    for start in range(0, max(1, len(ids) - 1), stride):
        end = min(start + window, len(ids))
        x = torch.tensor([ids[start:end]], device=device)
        with torch.autocast(device_type=device, dtype=dtype):
            logits = model(x).logits[0, :-1].float()
        lp = torch.log_softmax(logits, -1).gather(-1, x[0, 1:, None])[:, 0]
        first = max(prev_end, start + 1) - (start + 1)
        nll -= float(lp[first:].sum())
        n += lp[first:].numel()
        prev_end = end
        if end == len(ids):
            break
    return nll, n


@torch.no_grad()
def score_docs(model, tok, docs, window=1024, device="cpu", dtype=torch.bfloat16, batch_tokens=2048, prefix_ids=None):
    """Bits-per-byte over docs; short docs are batched (right-padded, padding never scored).
    prefix_ids (default: the model's BOS, else EOS) are context only, never scored."""
    if not prefix_ids:
        bos = tok.bos_token_id if tok.bos_token_id is not None else getattr(model.config, "bos_token_id", None)
        eos = tok.eos_token_id if tok.eos_token_id is not None else getattr(model.config, "eos_token_id", None)
        eos = eos[0] if isinstance(eos, list) else eos
        prefix_ids = [bos if bos is not None else (eos or 0)]
    p0, prefix = len(prefix_ids), prefix_ids[0]
    enc = [list(prefix_ids) + tok.encode(d, add_special_tokens=False) for d in docs]
    tot_nll, tot_tok = 0.0, 0
    short = sorted((i for i, e in enumerate(enc) if len(e) <= window), key=lambda i: len(enc[i]))
    for i, e in enumerate(enc):
        if len(e) > window:
            a, b = _score_long(model, e, window, device, dtype, p0)
            tot_nll, tot_tok = tot_nll + a, tot_tok + b
    j = 0
    while j < len(short):
        L = len(enc[short[j]])
        k = j
        while k < len(short) and (k - j + 1) * len(enc[short[k]]) <= max(batch_tokens, L):
            k += 1
        batch = [enc[i] for i in short[j:k]]
        T = max(map(len, batch))
        x = torch.full((len(batch), T), prefix, dtype=torch.long)
        mask = torch.zeros((len(batch), T), dtype=torch.long)
        for r, e in enumerate(batch):
            x[r, :len(e)] = torch.tensor(e)
            mask[r, :len(e)] = 1
        x, mask = x.to(device), mask.to(device)
        with torch.autocast(device_type=device, dtype=dtype):
            logits = model(input_ids=x, attention_mask=mask).logits
        for r, e in enumerate(batch):  # per row: never materialize [batch, T, vocab] in float32
            n = len(e) - p0
            lp = torch.log_softmax(logits[r, p0 - 1:len(e) - 1].float(), -1).gather(-1, x[r, p0:len(e), None])[:, 0]
            tot_nll -= float(lp.sum())
            tot_tok += n
        del logits
        j = k
    nbytes = sum(len(d.encode("utf-8")) for d in docs)
    return tot_nll / math.log(2) / nbytes, tot_tok, nbytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--data", default="native-test")
    ap.add_argument("--max-docs", type=int, default=None)
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--trust-remote-code", action="store_true", help="needed for e.g. sarvamai/sarvam-30b")
    ap.add_argument("--load-4bit", action="store_true", help="bitsandbytes NF4 (large baselines on one GPU)")
    ap.add_argument("--adapter", default=None, help="PEFT LoRA repo to merge into --model (other groups' fine-tunes)")
    ap.add_argument("--name", default=None, help="label for the results row (default: --adapter or --model)")
    ap.add_argument("--prefix", default=None, help="comma-separated context tokens before each doc, e.g. '<s>,<meitei>'")
    ap.add_argument("--out", default="results/bench_lm_bpb.jsonl")
    args = ap.parse_args()
    from transformers import AutoTokenizer

    from training.cpt import load_model

    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.adapter or args.model, trust_remote_code=args.trust_remote_code)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(args.threads)
    model = load_model(args.model, trust_remote_code=args.trust_remote_code, load_4bit=args.load_4bit, adapter=args.adapter)
    model = (model if args.load_4bit else model.to(device)).eval()
    docs = load_eval_docs(args.data, args.max_docs)
    t0 = time.time()
    prefix_ids = [tok.convert_tokens_to_ids(t) for t in args.prefix.split(",")] if args.prefix else None
    bpb, ntok, nbytes = score_docs(model, tok, docs, args.window, device, prefix_ids=prefix_ids)
    r = {"model": args.name or args.adapter or args.model, "prefix": args.prefix, "data": args.data, "docs": len(docs), "bytes": nbytes, "tokens": ntok,
         "bytes_per_token": nbytes / max(1, ntok), "bpb": bpb, "seconds": round(time.time() - t0)}
    print(json.dumps(r))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
