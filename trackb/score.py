"""Score documents with a small Track B Mayek LM: bits per byte per document (CCNet-style quality signal).

A model trained on native Mayek only assigns high bits/byte to text that does not look like native
Meiteilon: legacy-font damage that survived repair, transliteration failures, lists of names,
mixed-script boilerplate, broken machine translation.  The scores are used to inspect and filter
the transliterated corpus and SFT data; they are not a measure of factual quality.

Usage:
  python -m trackb.score --run $MM_DATA/runs/native16k --data $MM_DATA/tok/qwen35-mayek16k \
      --parquet $MM_DATA/corpus/train/translit-*.parquet --out $MM_DATA/scores/translit_train.parquet
  python -m trackb.score ... --jsonl $MM_DATA/sft/sft_v3_nollama.jsonl --field completion --out scores/sft.parquet
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trackb.model import Config, MayekLM  # noqa: E402

BF16 = False  # bf16 autocast (AMX CPUs): ~2-3x faster, bits/byte within ~0.005


def load_scorer(run_dir: str, data_dir: str):
    st = torch.load(os.path.join(run_dir, "model.pt"), map_location="cpu")
    model = MayekLM(Config(**st["cfg"]))
    model.load_state_dict(st["model"])
    model.eval()
    meta = json.load(open(os.path.join(data_dir, "meta.json")))
    vocab = json.load(open(os.path.join(data_dir, "vocab.json")))
    to_compact = {}
    for cid, oid in enumerate(vocab):
        if oid >= 0:
            to_compact[oid] = cid
    from transformers import AutoTokenizer

    rust = AutoTokenizer.from_pretrained(meta["tokenizer"]).backend_tokenizer
    return model, rust, to_compact


@torch.no_grad()
def score_texts(model, rust, to_compact, texts, seq: int = 512, batch_tokens: int = 16384):
    """Return (bits_per_byte, n_bytes) for every text."""
    encs = rust.encode_batch(list(texts), add_special_tokens=False)
    seqs = []
    for e in encs:
        ids = [0] + [to_compact.get(i, 1) for i in e.ids] + [0]  # docs start after <eos> and end with it
        seqs.append(ids)
    nll = np.zeros(len(texts))
    # cut long docs into windows of seq+1 tokens overlapping by one token
    pieces = []
    for di, ids in enumerate(seqs):
        for s in range(0, max(1, len(ids) - 1), seq):
            w = ids[s:s + seq + 1]
            if len(w) >= 2:
                pieces.append((di, w))
    pieces.sort(key=lambda p: len(p[1]))
    i = 0
    while i < len(pieces):
        L = len(pieces[i][1]) - 1
        j = i
        while j < len(pieces) and (j - i + 1) * (len(pieces[j][1]) - 1) <= batch_tokens:
            j += 1
        j = max(j, i + 1)
        grp = pieces[i:j]
        L = max(len(w) for _, w in grp) - 1
        x = torch.zeros(len(grp), L, dtype=torch.long)
        y = torch.full((len(grp), L), -100, dtype=torch.long)
        for r, (_, w) in enumerate(grp):
            t = torch.tensor(w)
            x[r, : len(w) - 1] = t[:-1]
            y[r, : len(w) - 1] = t[1:]
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=BF16):
            logits = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100,
                               reduction="none").view(len(grp), L)
        per = loss.sum(1).numpy()
        for r, (di, _) in enumerate(grp):
            nll[di] += per[r]
        i = j
    nbytes = np.array([max(1, len(t.encode("utf-8"))) for t in texts])
    return nll / math.log(2) / nbytes, nbytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="Track B run dir with model.pt")
    ap.add_argument("--data", required=True, help="Track B data dir the run was trained on (vocab.json, meta.json)")
    ap.add_argument("--parquet", nargs="*", default=[])
    ap.add_argument("--jsonl", default=None)
    ap.add_argument("--field", default="completion", help="jsonl field to score")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=4000, help="documents per scoring call")
    ap.add_argument("--bf16", action="store_true", help="bf16 autocast for the forward pass")
    ap.add_argument("--sample", type=float, default=1.0, help="score a random fraction of the documents")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    global BF16
    BF16 = args.bf16
    import pyarrow as pa
    import pyarrow.parquet as pq

    model, rust, to_compact = load_scorer(args.run, args.data)
    ids, texts, srcs = [], [], []
    files = [f for p in args.parquet for f in sorted(glob.glob(p))]
    for f in files:
        t = pq.read_table(f, columns=["id", "text"])
        ids += t.column("id").to_pylist()
        texts += t.column("text").to_pylist()
        srcs += [os.path.basename(f)] * t.num_rows
    if args.jsonl:
        for k, line in enumerate(open(args.jsonl, encoding="utf-8")):
            r = json.loads(line)
            v = r.get(args.field)
            if isinstance(v, list):  # chat-style list of messages
                v = "\n".join(m.get("content", "") for m in v)
            ids.append(str(r.get("id", k)))
            texts.append(v or "")
            srcs.append(r.get("source", os.path.basename(args.jsonl)))
    if args.sample < 1.0:
        keep = np.random.default_rng(0).random(len(texts)) < args.sample
        ids, texts, srcs = ([v for v, k in zip(col, keep) if k] for col in (ids, texts, srcs))
    print(f"{len(texts)} texts", flush=True)
    bpb = np.zeros(len(texts))
    nb = np.zeros(len(texts), dtype=np.int64)
    t0 = time.time()
    for s in range(0, len(texts), args.chunk):
        b, n = score_texts(model, rust, to_compact, texts[s:s + args.chunk])
        bpb[s:s + args.chunk], nb[s:s + args.chunk] = b, n
        if (s // args.chunk) % 25 == 0:
            print(f"{s + len(b)}/{len(texts)} ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pq.write_table(pa.table({"id": ids, "source": srcs, "bpb": bpb, "n_bytes": nb}), args.out)
    q = np.quantile(bpb, [0.01, 0.1, 0.5, 0.9, 0.99])
    print("quantiles 1/10/50/90/99%:", np.round(q, 3).tolist(), flush=True)


if __name__ == "__main__":
    main()
