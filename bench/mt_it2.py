"""IndicTrans2 (ai4bharat, MIT) on the MayekBench MT sets: the dedicated-MT reference system.

Same test subsets (bench.run_bench.mt_sets, rows[:limit]) and the same chrF / script scoring
(bench.run_bench.mt_scores) as the LLMs, so the rows in results/mayekbench.jsonl compare directly.
Needs the IndicTrans2 environment (transformers 4.x + IndicTransToolkit; see
data_pipeline/translate_it2.py):

    it2env/bin/python -m bench.mt_it2 --limit 200
    it2env/bin/python -m bench.mt_it2 --limit 200 --directions mni2en

Caveat printed with the results: IndicTrans2 was trained on BPCC, so its bpcc scores are not a
held-out test (its IN22 sets are its authors' own benchmark, held out from training).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench.run_bench import mt_scores, mt_sets  # noqa: E402

MODELS = {"en2mni": ("ai4bharat/indictrans2-en-indic-1B", "eng_Latn", "mni_Mtei", "en", "mni_mtei"),
          "mni2en": ("ai4bharat/indictrans2-indic-en-1B", "mni_Mtei", "eng_Latn", "mni_mtei", "en")}


@torch.no_grad()
def translate(model, tok, ip, sents, src, tgt, device, beams=4, batch=16, max_batch_chars=1200):
    order = sorted(range(len(sents)), key=lambda i: len(sents[i]))
    out = [None] * len(sents)
    chunks, cur = [], []
    for i in order:  # length-sorted batches, capped in characters (beam search on CPU is memory-hungry)
        if cur and (len(cur) == batch or sum(len(sents[j]) for j in cur) + len(sents[i]) > max_batch_chars):
            chunks.append(cur)
            cur = []
        cur.append(i)
    if cur:
        chunks.append(cur)
    t0 = time.time()
    for n, ch in enumerate(chunks):
        pre = ip.preprocess_batch([sents[i] for i in ch], src_lang=src, tgt_lang=tgt)
        enc = tok(pre, truncation=True, padding="longest", return_tensors="pt").to(device)
        cap = min(256, int(enc["input_ids"].shape[1] * 2) + 10)
        gen = model.generate(**enc, use_cache=True, min_length=0, max_length=cap, num_beams=beams,
                             num_return_sequences=1, no_repeat_ngram_size=4)
        dec = tok.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        for i, o in zip(ch, ip.postprocess_batch(dec, lang=tgt)):
            out[i] = o.strip()
        if n % 10 == 0:
            print(f"  {sum(map(len, chunks[:n + 1]))}/{len(sents)} sentences, {time.time() - t0:.0f}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--directions", nargs="*", default=["en2mni", "mni2en"])
    ap.add_argument("--beams", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="results/mayekbench.jsonl")
    args = ap.parse_args()
    from IndicTransToolkit.processor import IndicProcessor
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32  # fp32 on CPU, as in translate_it2.py
    ip = IndicProcessor(inference=True)
    res = {"model": "ai4bharat/indictrans2-1B", "chat": False, "limit": args.limit, "beams": args.beams,
           "note": "dedicated MT; trained on BPCC, so its bpcc scores are not held out"}
    t0 = time.time()
    # finished (direction, set) results are kept in a sidecar file, so an interrupted run resumes
    part = f"{args.out}.it2_partial_{args.limit}_{args.beams}.json"
    done = json.load(open(part)) if os.path.exists(part) else {}
    for d in args.directions:
        name, src, tgt, src_k, tgt_k = MODELS[d]
        todo = [(n, rows) for n, rows in mt_sets(args.limit) if f"{d}/{n}" not in done]
        model = None
        for set_name, rows in todo:
            if model is None:
                tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
                model = AutoModelForSeq2SeqLM.from_pretrained(name, trust_remote_code=True, torch_dtype=dtype,
                                                              low_cpu_mem_usage=True).to(device).eval()
            hyps = translate(model, tok, ip, [r[src_k] for r in rows], src, tgt, device, args.beams)
            done[f"{d}/{set_name}"] = mt_scores(d, set_name, hyps, [r[tgt_k] for r in rows])
            json.dump(done, open(part, "w"), ensure_ascii=False)
            print(json.dumps({k: v for k, v in done[f"{d}/{set_name}"].items() if "sample" not in k}), flush=True)
        del model
    for k in sorted(done):
        if k.split("/")[0] in args.directions:
            res.update(done[k])
    res["seconds"] = round(time.time() - t0)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
