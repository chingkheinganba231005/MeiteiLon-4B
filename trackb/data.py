"""Tokenize the corpus into compact token streams for small-model training.

A small model cannot afford a 250K-row embedding, so the token ids actually used in the corpus are
remapped to a compact vocabulary (0 = <eos>, 1 = <unk>).  Bits-per-byte is unaffected by the
remapping.  For every stream we store the tokens and the exact UTF-8 byte count of the text they
encode, which is what bits-per-byte is normalized by.

Output layout ($MM_DATA/tok/<name>/):
  vocab.json               compact id -> original tokenizer id (-1 = eos, -2 = unk)
  <split>-<category>.bin   token stream (uint16 if the vocab fits, else uint32), docs end with <eos>
  smol.bin                 SMOL native sentences (eval only), if the file exists
  meta.json                dtype, byte/token/doc counts and unk rate per stream

Usage:
  python -m trackb.data --tokenizer $MM_DATA/tokenizers/Qwen3.5-2B-mayek16k --name qwen35-mayek16k
  python -m trackb.data --tokenizer bytes --name bytes
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MM = os.environ.get("MM_DATA", "/home/user/mm_data")
SMOL = os.path.join(MM, "eval_sets", "smolsent_mni_mtei.txt")


def load_docs(split: str, category: str, include_nc: bool = True):
    import pyarrow.parquet as pq

    docs = []
    for f in sorted(glob.glob(os.path.join(MM, "corpus", split, f"{category}-*.parquet"))):
        t = pq.read_table(f, columns=["text", "license"])
        for text, lic in zip(t.column("text").to_pylist(), t.column("license").to_pylist()):
            if not include_nc and "nc" in lic:
                continue
            docs.append(text)
    return docs


def make_encoder(name: str):
    if name == "bytes":
        def enc(batch):
            return [np.frombuffer(s.encode("utf-8"), dtype=np.uint8).astype(np.uint32) for s in batch]
        return enc
    from transformers import AutoTokenizer

    rust = AutoTokenizer.from_pretrained(name).backend_tokenizer

    def enc(batch):
        return [np.asarray(e.ids, dtype=np.uint32) for e in rust.encode_batch(batch, add_special_tokens=False)]
    return enc


def encode_all(enc, docs, bs=2000):
    out = []
    for i in range(0, len(docs), bs):
        out.extend(enc(docs[i:i + bs]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True, help="HF tokenizer dir/name, or 'bytes'")
    ap.add_argument("--name", required=True)
    ap.add_argument("--max-train-docs", type=int, default=None)
    ap.add_argument("--no-nc", action="store_true", help="exclude non-commercial sources")
    ap.add_argument("--bpcc-mayek", action="store_true",
                    help="add the Mayek side of BPCC pairs (human translations) to native train, 16 sentences per doc")
    args = ap.parse_args()
    out = os.path.join(MM, "tok", args.name)
    os.makedirs(out, exist_ok=True)
    enc = make_encoder(args.tokenizer)

    streams = {}
    for split in ("train", "val", "test"):
        for cat in ("native", "translit"):
            docs = load_docs(split, cat, include_nc=not args.no_nc)
            bp = os.path.join(MM, "parallel", f"bpcc_{split}.jsonl")
            if cat == "native" and split == "train" and args.bpcc_mayek and os.path.exists(bp):
                sents = [json.loads(l)["mni"] for l in open(bp, encoding="utf-8")]
                docs = docs + ["\n".join(sents[i:i + 16]) for i in range(0, len(sents), 16)]
            if split == "train" and args.max_train_docs:
                random.Random(0).shuffle(docs)
                docs = docs[: args.max_train_docs]
            ids = encode_all(enc, docs)
            nbytes = sum(len(d.encode("utf-8")) for d in docs)
            streams[f"{split}-{cat}"] = (ids, nbytes, len(docs))
            print(split, cat, len(docs), "docs", nbytes, "bytes", sum(map(len, ids)), "tokens", flush=True)
    if os.path.exists(SMOL):
        lines = [l.strip() for l in open(SMOL, encoding="utf-8") if l.strip()]
        streams["smol"] = (encode_all(enc, lines), sum(len(l.encode("utf-8")) for l in lines), len(lines))

    # compact vocab from the train streams; ids unseen in training map to <unk>
    hi = max(int(x.max()) for ids, _, _ in streams.values() for x in ids if x.size) + 1
    cnt = np.zeros(hi, dtype=np.int64)
    for k, (ids, _, _) in streams.items():
        if k.startswith("train"):
            cnt += np.bincount(np.concatenate(ids), minlength=hi)
    used = np.nonzero(cnt)[0]
    order = used[np.argsort(-cnt[used], kind="stable")]
    vocab = [-1, -2] + order.tolist()
    remap = np.ones(hi, dtype=np.int64)  # default <unk>
    remap[order] = np.arange(2, 2 + order.size)
    dtype = np.uint16 if len(vocab) < 65536 else np.uint32
    json.dump(vocab, open(os.path.join(out, "vocab.json"), "w"))
    meta = {"tokenizer": args.tokenizer, "vocab_size": len(vocab), "dtype": np.dtype(dtype).name,
            "include_nc": not args.no_nc, "streams": {}}
    eos = np.zeros(1, dtype=np.int64)
    for k, (ids, nbytes, ndocs) in streams.items():
        parts = []
        for x in ids:
            parts.append(remap[x])
            parts.append(eos)
        arr = np.concatenate(parts).astype(dtype) if parts else np.zeros(0, dtype=dtype)
        arr.tofile(os.path.join(out, f"{k}.bin"))
        ntok = int(arr.size) - ndocs
        meta["streams"][k] = {"tokens": int(arr.size), "bytes": nbytes, "docs": ndocs,
                              "bytes_per_token": nbytes / max(1, ntok),
                              "unk_rate": float((arr == 1).sum()) / max(1, ntok)}
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
