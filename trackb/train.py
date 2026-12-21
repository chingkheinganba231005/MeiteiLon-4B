"""Train a small Mayek LM from scratch on CPU (or GPU) and report bits-per-byte.

Data comes from ``trackb/data.py`` token streams.  Training mix: the native stream is repeated
``--native-epochs`` times per pass of the transliterated stream (native Mayek is scarce and is what
we care about most), documents shuffled.  Evaluation: bits-per-byte on held-out native and
transliterated text (non-overlapping windows), plus the SMOL native sentences if tokenized.

Resumable: checkpoints every --ckpt-every steps to <out>/ckpt.pt.

Example (CPU, ~25M non-embedding params):
  python -m trackb.train --data $MM_DATA/tok/qwen35-mayek16k --out runs/tb-16k \
      --d-model 384 --layers 8 --heads 6 --kv-heads 2 --seq 512 --batch 16 --steps 3000
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trackb.model import Config, MayekLM  # noqa: E402


def load_stream(d, name, dtype="uint32"):
    p = os.path.join(d, f"{name}.bin")
    return np.fromfile(p, dtype=dtype) if os.path.exists(p) else None


def split_docs(arr):
    ends = np.nonzero(arr == 0)[0]
    starts = np.concatenate([[0], ends[:-1] + 1])
    return list(zip(starts, ends + 1))


def doc_bounds(arr):
    """(starts, ends) of the documents in a stream; every document ends with <eos> = 0."""
    if arr is None:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    ends = np.nonzero(arr == 0)[0] + 1
    return np.concatenate([[0], ends[:-1]]).astype(np.int64), ends.astype(np.int64)


class MixSampler:
    """Infinite stream of training tokens: shuffled documents, native repeated k times per epoch.

    An epoch is only an index permutation (source id, doc id); tokens are gathered per batch and
    stay in the streams' compact dtype, so memory stays at the size of the streams themselves.
    """

    def __init__(self, native, translit, native_epochs: float, seed: int = 0):
        self.src = (translit, native)
        self.bounds = (doc_bounds(translit), doc_bounds(native))
        if len(self.bounds[0][0]) + len(self.bounds[1][0]) == 0:
            raise ValueError("no training documents")
        self.k = native_epochs
        self.rng = np.random.default_rng(seed)
        self.order = None
        self.pos = 0
        self.buf = np.zeros(0, dtype=np.int64)
        self.epoch = 0

    def _new_epoch(self):
        nt, nn = len(self.bounds[0][0]), len(self.bounds[1][0])
        reps = int(math.floor(self.k)) + (1 if self.rng.random() < self.k - math.floor(self.k) else 0)
        src = np.concatenate([np.zeros(nt, dtype=np.uint8), np.ones(nn * reps, dtype=np.uint8)])
        idx = np.concatenate([np.arange(nt, dtype=np.int32), np.tile(np.arange(nn, dtype=np.int32), reps)])
        perm = self.rng.permutation(src.size)
        self.order, self.pos = (src[perm], idx[perm]), 0
        self.epoch += 1

    def take(self, n):
        parts, have = [self.buf], self.buf.size
        while have < n:
            if self.order is None or self.pos >= self.order[0].size:
                self._new_epoch()
            s, i = self.order[0][self.pos], self.order[1][self.pos]
            self.pos += 1
            seg = self.src[s][self.bounds[s][0][i]:self.bounds[s][1][i]]
            parts.append(seg)
            have += seg.size
        allt = np.concatenate([p.astype(np.int64) for p in parts])
        out, self.buf = allt[:n], allt[n:]
        return out


@torch.no_grad()
def eval_bpb(model, arr, nbytes, seq, batch, device, max_tokens=None):
    """bits-per-byte over non-overlapping windows; normalized by the stream's UTF-8 byte count
    (scaled if only a prefix is evaluated)."""
    if arr is None or arr.size < seq + 1:
        return None
    model.eval()
    n = arr.size if max_tokens is None else min(arr.size, max_tokens)
    nwin = (n - 1) // seq
    tot_nll, tot_tok = 0.0, 0
    for b0 in range(0, nwin, batch):
        idx = [arr[i * seq:(i * seq) + seq + 1] for i in range(b0, min(nwin, b0 + batch))]
        x = torch.tensor(np.stack(idx).astype(np.int64), device=device)
        inp, tgt = x[:, :-1], x[:, 1:].clone()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            _, loss = model(inp, tgt, reduction="sum")
        tot_nll += float(loss)
        tot_tok += tgt.numel()
    model.train()
    frac = (nwin * seq) / max(1, arr.size - 1)
    return tot_nll / math.log(2) / (nbytes * frac), tot_nll / tot_tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--native-epochs", type=float, default=4.0)
    ap.add_argument("--no-translit", action="store_true")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--byte-budget", type=float, default=None,
                    help="stop after this many training bytes (fair comparison across tokenizers)")
    ap.add_argument("--native-subset-tokens", type=int, default=None,
                    help="use only a random subset of native docs with about this many tokens (data-scarcity ablation)")
    ap.add_argument("--compile", type=int, default=1, help="torch.compile the training forward (1.6x on CPU)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    meta = json.load(open(os.path.join(args.data, "meta.json")))
    V = meta["vocab_size"]
    V = ((V + 63) // 64) * 64
    cfg = Config(vocab_size=V, d_model=args.d_model, n_layers=args.layers, n_heads=args.heads,
                 n_kv_heads=args.kv_heads, max_seq=args.seq)
    model = MayekLM(cfg).to(device)
    print(f"params: {model.n_params(False)/1e6:.1f}M total, {model.n_params()/1e6:.1f}M non-embedding, vocab {V}", flush=True)
    native = load_stream(args.data, "train-native", meta.get("dtype", "uint32"))
    translit = None if args.no_translit else load_stream(args.data, "train-translit", meta.get("dtype", "uint32"))
    if native is not None and args.native_subset_tokens:
        docs = split_docs(native)
        order = np.random.default_rng(1234).permutation(len(docs))
        keep, n = [], 0
        for i in order:
            if n >= args.native_subset_tokens:
                break
            keep.append(native[docs[i][0]:docs[i][1]])
            n += docs[i][1] - docs[i][0]
        native = np.concatenate(keep)
        meta["streams"]["train-native"] = dict(meta["streams"]["train-native"], tokens=int(native.size))
        print(f"native subset: {len(keep)} docs, {native.size} tokens", flush=True)
    if args.native_epochs <= 0:
        native = None
    sampler = MixSampler(native, translit, args.native_epochs, args.seed)
    bpt = {}  # bytes per token per stream, for the byte budget
    for k, v in meta["streams"].items():
        bpt[k] = v["bytes_per_token"]
    # expected bytes per training token under the mix
    nt = 0 if native is None else meta["streams"]["train-native"]["tokens"] * args.native_epochs
    tt = 0 if translit is None else meta["streams"]["train-translit"]["tokens"]
    mix_bpt = (nt * bpt["train-native"] + tt * bpt.get("train-translit", 0)) / max(1, nt + tt)
    tokens_per_step = args.batch * args.accum * args.seq
    steps = args.steps
    if args.byte_budget:
        steps = int(args.byte_budget / (mix_bpt * tokens_per_step))
        print(f"byte budget {args.byte_budget:.3g} -> {steps} steps ({mix_bpt:.2f} bytes/token)", flush=True)

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.dim() < 2 else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    step, log = 0, []
    ck = os.path.join(args.out, "ckpt.pt")
    if os.path.exists(ck):
        st = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step, log = st["step"], st["log"]
        sampler.rng = np.random.default_rng(args.seed + step)
        print(f"resumed at step {step}", flush=True)

    def lr_at(s):
        if s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        p = (s - args.warmup) / max(1, steps - args.warmup)
        return args.lr * (args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))

    evals = {k: load_stream(args.data, k, meta.get("dtype", "uint32")) for k in ("val-native", "val-translit", "test-native", "test-translit", "smol")}

    def run_eval(final=False):
        r = {"step": step}
        for k in (("test-native", "test-translit", "smol") if final else ("val-native", "val-translit", "smol")):
            arr = evals[k]
            if arr is None:
                continue
            res = eval_bpb(model, arr, meta["streams"][k]["bytes"], args.seq, args.batch, device,
                           max_tokens=None if final else 200_000)
            if res:
                r[f"{k}_bpb"], r[f"{k}_nll"] = res
        return r

    fwd = torch.compile(model) if args.compile else model
    t0, tok_done = time.time(), 0
    model.train()
    while step < steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        tot = 0.0
        for _ in range(args.accum):
            x = torch.tensor(sampler.take(args.batch * (args.seq + 1)).reshape(args.batch, args.seq + 1), device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                _, loss = fwd(x[:, :-1], x[:, 1:])
            (loss / args.accum).backward()
            tot += float(loss) / args.accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        tok_done += tokens_per_step
        if step % 25 == 0:
            el = time.time() - t0
            print(f"step {step}/{steps} loss {tot:.4f} lr {lr_at(step):.2e} {tok_done/el:.0f} tok/s", flush=True)
        if step % args.eval_every == 0 or step == steps:
            r = run_eval()
            r["train_loss"] = tot
            r["tokens"] = step * tokens_per_step
            r["train_bytes"] = step * tokens_per_step * mix_bpt
            log.append(r)
            print("EVAL", json.dumps(r), flush=True)
        if step % args.ckpt_every == 0 or step == steps:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "log": log,
                        "cfg": cfg.to_dict(), "args": vars(args)}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
    final = run_eval(final=True)
    res = {"args": vars(args), "cfg": cfg.to_dict(), "params_total": model.n_params(False),
           "params_non_emb": model.n_params(), "final_test": final, "log": log, "data_meta": meta,
           "train_seconds": time.time() - t0}
    json.dump(res, open(os.path.join(args.out, "result.json"), "w"), indent=1)
    torch.save({"model": model.state_dict(), "cfg": cfg.to_dict()}, os.path.join(args.out, "model.pt"))
    print("FINAL", json.dumps(final), flush=True)


if __name__ == "__main__":
    main()
