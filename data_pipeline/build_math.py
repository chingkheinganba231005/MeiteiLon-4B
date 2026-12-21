"""Mayek math reasoning data: GSM8K (MIT) translated into Meetei Mayek with an LLM teacher.

Outputs ($MM_DATA/math/):
  gsm8k_mni_test.jsonl    benchmark: question_en, question_mni, answer         (MayekBench math)
  gsm8k_mni_train.jsonl   question/solution in English and Mayek, answer
  grpo_train.jsonl        {"prompt", "answer"} for training/grpo.py
  sft_reasoning.jsonl     SFT rows (build_sft schema), two variants per problem:
                            think_mni  - Mayek question, Mayek reasoning, Mayek answer
                            think_en   - Mayek question, English reasoning, Mayek answer (pivot)

Translations failing the number/script checks are dropped (see data_pipeline/translate_llm.py).

Usage:
  python -m data_pipeline.build_math --model google/gemma-4-31B-it \
      --base-url https://router.huggingface.co/v1 --splits test --limit 50      # pilot
  python -m data_pipeline.build_math --model <served-model> --base-url http://localhost:8000/v1
  it2env/bin/python -m data_pipeline.build_math --backend it2 --model ai4bharat/indictrans2-en-indic-1B --splits test
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mayek.script import to_mayek_digits  # noqa: E402
from training.chat_format import render_completion, render_prompt  # noqa: E402

MM = os.environ.get("MM_DATA", "/home/user/mm_data")
OUT = os.path.join(MM, "math")
BOXED_INSTR = "ꯑꯔꯣꯏꯕ ꯄꯥꯎꯈꯨꯝ \\boxed{} ꯃꯅꯨꯡꯗ ꯏꯕꯤꯌꯨ꯫"  # "Write the final answer inside \boxed{}." (professional spelling, as BPCC / IndicTrans2)


def load_gsm8k(split):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    p = hf_hub_download("openai/gsm8k", f"main/{split}-00000-of-00001.parquet", repo_type="dataset")
    t = pq.read_table(p).to_pylist()
    rows = []
    for i, r in enumerate(t):
        sol, ans = r["answer"].split("####")
        sol = re.sub(r"<<[^>]*>>", "", sol).strip()  # drop calculator annotations
        rows.append({"id": f"gsm8k-{split}-{i}", "question_en": r["question"].strip(), "solution_en": sol,
                     "answer": ans.strip().replace(",", "")})
    return rows


def write(name, rows):
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(rows), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["llm", "it2"], default="llm",
                    help="llm: OpenAI-compatible chat model (--base-url); it2: IndicTrans2 (data_pipeline/translate_it2.py)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--offset", type=int, default=0, help="skip the first N problems of each split")
    ap.add_argument("--no-solutions", action="store_true", help="train split: translate questions only")
    ap.add_argument("--splits", nargs="*", default=["test", "train"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--beams", type=int, default=4, help="IndicTrans2 beam size (1 = greedy, ~3x faster)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.backend == "it2":
        from data_pipeline.translate_it2 import IT2Translator

        tr = IT2Translator(args.model, beams=args.beams)
    else:
        from data_pipeline.translate_llm import Translator, flores_few_shot

        tr = Translator(args.model, args.base_url, few_shot=flores_few_shot())
    for split in args.splits:
        rows = load_gsm8k(split)[args.offset:][: args.limit]
        qs = tr.translate_many([r["question_en"] for r in rows], workers=args.workers)
        if split == "test":
            out = [dict(r, question_mni=q) for r, q in zip(rows, qs) if q]
            for r in out:
                r.pop("solution_en", None)
            write("gsm8k_mni_test.jsonl", out)
            continue
        sols = ([None] * len(rows) if args.no_solutions
                else tr.translate_many([r["solution_en"] for r in rows], workers=args.workers))
        full, grpo, sft = [], [], []
        for r, q, s in zip(rows, qs, sols):
            if not q:
                continue
            ans_m = to_mayek_digits(r["answer"])
            user = f"{q}\n\n{BOXED_INSTR}"
            grpo.append({"prompt": render_prompt([{"role": "user", "content": user}]), "answer": r["answer"]})
            final = f"\\boxed{{{ans_m}}}"
            sft.append({"id": r["id"] + "-en", "source": "gsm8k_translated", "license": "mit", "task": "math_think_en",
                        "prompt": render_prompt([{"role": "user", "content": user}]),
                        "completion": render_completion(final, reasoning=r["solution_en"])})
            if s:
                sft.append({"id": r["id"] + "-mni", "source": "gsm8k_translated", "license": "mit",
                            "task": "math_think_mni", "prompt": render_prompt([{"role": "user", "content": user}]),
                            "completion": render_completion(final, reasoning=s)})
            full.append(dict(r, question_mni=q, solution_mni=s))
        write("gsm8k_mni_train.jsonl", full)
        write("grpo_train.jsonl", grpo)
        write("sft_reasoning.jsonl", sft)


if __name__ == "__main__":
    main()
