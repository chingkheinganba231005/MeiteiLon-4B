"""Pre-tokenize the continued-pretraining mixture with the extended tokenizer (full vocabulary ids).

Done on CPU so GPU time is spent only on training.  Each stream is a flat uint32 file of token ids,
documents separated by the tokenizer's end-of-text token.  Streams:

  native-train / native-val       native Meetei Mayek
  translit-train / translit-val   Bengali-script Manipuri transliterated to Mayek
  parallel-train / parallel-val   BPCC English<->Mayek pair documents (data_pipeline/build_parallel.py)
  replay-en-train / -val          FineWeb-Edu sample (keeps English knowledge; counters forgetting)
  replay-math-train / -val        FineMath-4plus (keeps math ability, which the reasoning stage needs)
  bridge-train                    Manipuri<->English Wikipedia document pairs (data_pipeline/build_bridge.py)

meta.json records tokens, bytes and docs per stream; bytes let training report bits-per-byte.

Usage:
  python -m training.pretokenize --tokenizer $MM_DATA/tokenizers/Qwen3.5-2B-mayek16k \
      --out $MM_DATA/cpt/qwen35-mayek16k --replay-en-tokens 60e6 --replay-math-tokens 30e6
  python -m training.pretokenize ... --push <user>/mayek-cpt-qwen35-mayek16k   # private HF dataset
  python -m training.pretokenize ... --streams translit --translit-short-endings   # -ꯗꯥ/-ꯕꯥ/-ꯒꯥ as BPCC writes them
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trackb.data import load_docs  # noqa: E402

MM = os.environ.get("MM_DATA", "/home/user/mm_data")

REPLAY = {
    "replay-en": ("HuggingFaceFW/fineweb-edu", ["sample/10BT/000_00000.parquet"]),
    "replay-math": ("HuggingFaceTB/finemath", ["finemath-4plus/train-00000-of-00064.parquet"]),
}


class StreamWriter:
    def __init__(self, path, eos):
        self.f = open(path, "wb")
        self.eos = np.asarray([eos], dtype=np.uint32)
        self.tokens = self.bytes = self.docs = 0

    def add(self, ids, nbytes):
        a = np.asarray(ids, dtype=np.uint32)
        a.tofile(self.f)
        self.eos.tofile(self.f)
        self.tokens += a.size + 1
        self.bytes += nbytes
        self.docs += 1

    def close(self):
        self.f.close()
        return {"tokens": self.tokens, "bytes": self.bytes, "docs": self.docs,
                "bytes_per_token": self.bytes / max(1, self.tokens - self.docs)}


def encode_docs(rust, docs, writer, bs=1000, max_tokens=None):
    for i in range(0, len(docs), bs):
        batch = docs[i:i + bs]
        for d, e in zip(batch, rust.encode_batch(batch, add_special_tokens=False)):
            writer.add(e.ids, len(d.encode("utf-8")))
        if max_tokens and writer.tokens >= max_tokens:
            break


def iter_replay_docs(repo, files, text_col="text"):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    for fn in files:
        pf = pq.ParquetFile(hf_hub_download(repo, fn, repo_type="dataset"))
        for rg in range(pf.num_row_groups):
            yield from pf.read_row_group(rg, columns=[text_col]).column(text_col).to_pylist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--replay-en-tokens", type=float, default=60e6)
    ap.add_argument("--replay-math-tokens", type=float, default=30e6)
    ap.add_argument("--replay-val-docs", type=int, default=500)
    ap.add_argument("--no-nc", action="store_true", help="exclude non-commercial sources")
    ap.add_argument("--streams", nargs="*", default=["native", "translit", "parallel", "bridge", "replay-en", "replay-math"],
                    help="which streams to (re)build; others already in meta.json are kept")
    ap.add_argument("--push", default=None, help="private HF dataset repo id to upload to")
    ap.add_argument("--translit-short-endings", action="store_true",
                    help="rewrite -ꯗꯥ/-ꯕꯥ/-ꯒꯥ of transliterated text word by word as BPCC writes them (data_pipeline/short_endings.py)")
    args = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    rust = tok.backend_tokenizer
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    if eos is None or eos == tok.unk_token_id:
        eos = tok.eos_token_id
    os.makedirs(args.out, exist_ok=True)
    meta = {"tokenizer": args.tokenizer, "eos_id": int(eos), "vocab_rows": None, "streams": {}}
    mp = os.path.join(args.out, "meta.json")
    if os.path.exists(mp):
        meta["streams"] = json.load(open(mp))["streams"]
    ext = os.path.join(args.tokenizer, "mayek_extension.json")
    if os.path.exists(ext):
        e = json.load(open(ext))
        meta["vocab_rows"] = e["new_vocab_rows"]
        meta["first_new_id"] = e["first_new_id"]

    for cat in ("native", "translit", "parallel", "bridge"):
        if cat not in args.streams:
            continue
        for split in (("train",) if cat == "bridge" else ("train", "val")):
            docs = load_docs(split, cat, include_nc=not args.no_nc)
            if not docs:
                continue
            if cat == "translit" and args.translit_short_endings:
                from data_pipeline.short_endings import load as load_shortener

                sh = load_shortener()
                docs = [sh(d) for d in docs]
                meta.setdefault("translit_short_endings", {})[split] = dict(sh.stats)
                print("short endings:", dict(sh.stats), flush=True)
            w = StreamWriter(os.path.join(args.out, f"{cat}-{split}.bin"), eos)
            encode_docs(rust, docs, w)
            meta["streams"][f"{cat}-{split}"] = w.close()
            print(cat, split, meta["streams"][f"{cat}-{split}"], flush=True)

    for name, budget in (("replay-en", args.replay_en_tokens), ("replay-math", args.replay_math_tokens)):
        if budget <= 0 or name not in args.streams:
            continue
        repo, files = REPLAY[name]
        it = iter_replay_docs(repo, files)
        val = [next(it) for _ in range(args.replay_val_docs)]
        w = StreamWriter(os.path.join(args.out, f"{name}-val.bin"), eos)
        encode_docs(rust, val, w)
        meta["streams"][f"{name}-val"] = w.close()
        w = StreamWriter(os.path.join(args.out, f"{name}-train.bin"), eos)
        buf = []
        for d in it:
            buf.append(d)
            if len(buf) == 2000:
                encode_docs(rust, buf, w)
                buf = []
                if w.tokens >= budget:
                    break
        if buf and w.tokens < budget:
            encode_docs(rust, buf, w)
        meta["streams"][f"{name}-train"] = w.close()
        print(name, meta["streams"][f"{name}-train"], flush=True)

    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
    if args.push:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.push, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(folder_path=args.out, repo_id=args.push, repo_type="dataset")
        print("pushed", args.push)


if __name__ == "__main__":
    main()
