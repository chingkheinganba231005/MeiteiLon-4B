"""Measure how well candidate base-model tokenizers handle Meetei Mayek text.

Metrics (on the same held-out native Mayek sample for every tokenizer):
  tok/word      tokens per whitespace word (fertility)
  bytes/tok     UTF-8 bytes per token (Mayek = 3 bytes/char)
  chars/tok     characters per token
  single%       share of Mayek word *types* encoded as a single token (with leading space)
  partial%      share of tokens that decode to an incomplete UTF-8 sequence (byte-fallback pieces)

Usage:
  python -m tokenizer.fertility --sample results/fertility_sample.txt --out results/fertility.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mayek.script import mayek_words  # noqa: E402

DEFAULT_MODELS = [
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3.5-2B",
    "Qwen/Qwen3.8-27B",
    "Qwen/Qwen4-35B-A3B",
    "google/gemma-4-E2B-it",
    "google/gemma-3-1b-it",
    "meta-llama/Llama-3.2-1B",
    "ibm-granite/granite-4.1-3b",
    "mistralai/Ministral-3-3B-Base-2512",
    "HuggingFaceTB/SmolLM3-3B",
    "allenai/Olmo-3-1025-7B",
    "openai/gpt-oss-20b",
    "deepseek-ai/DeepSeek-V4-Flash",
    "sarvamai/sarvam-1",
    "sarvamai/sarvam-30b",
]


def measure(tok, lines: list[str]) -> dict:
    text = "\n".join(lines)
    n_words = len(text.split())
    n_chars = len(text)
    n_bytes = len(text.encode("utf-8"))
    ids = []
    for ln in lines:
        ids.extend(tok.encode(ln, add_special_tokens=False))
    n_tok = len(ids)
    # partial UTF-8 tokens
    partial = 0
    cnt = Counter(ids)
    for tid, c in cnt.items():
        s = tok.decode([tid])
        if "\ufffd" in s:
            partial += c
    types = Counter(mayek_words(text))
    top = [w for w, _ in types.most_common(2000)]
    single = sum(1 for w in top if len(tok.encode(" " + w, add_special_tokens=False)) == 1)
    return {
        "tok_per_word": n_tok / max(1, n_words),
        "bytes_per_tok": n_bytes / max(1, n_tok),
        "chars_per_tok": n_chars / max(1, n_tok),
        "single_tok_top2000_pct": 100 * single / max(1, len(top)),
        "partial_utf8_tok_pct": 100 * partial / max(1, n_tok),
        "vocab_size": len(tok),
        "n_tokens": n_tok,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True, help="text file, one Mayek sentence per line")
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    ap.add_argument("--extra", nargs="*", default=[], help="local tokenizer dirs to include")
    ap.add_argument("--out", default="results/fertility.md")
    args = ap.parse_args()
    from transformers import AutoTokenizer

    lines = [ln.strip() for ln in open(args.sample, encoding="utf-8") if ln.strip()]
    rows = []
    for name in list(args.models) + list(args.extra):
        try:
            tok = AutoTokenizer.from_pretrained(name, trust_remote_code=False)
        except Exception as e:  # gated / missing
            print(f"skip {name}: {type(e).__name__}: {str(e)[:120]}", file=sys.stderr)
            continue
        m = measure(tok, lines)
        m["model"] = name
        rows.append(m)
        print(json.dumps(m), flush=True)
    rows.sort(key=lambda r: r["tok_per_word"])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(f"# Tokenizer fertility on native Meetei Mayek\n\nSample: {len(lines)} lines, "
                f"{sum(len(l.split()) for l in lines)} words.\n\n")
        f.write("| tokenizer | vocab | tok/word | chars/tok | bytes/tok | top-2000 words as 1 token | partial-UTF-8 tokens |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|\n")
        for r in rows:
            f.write(f"| {r['model']} | {r['vocab_size']:,} | {r['tok_per_word']:.2f} | {r['chars_per_tok']:.2f} | "
                    f"{r['bytes_per_tok']:.2f} | {r['single_tok_top2000_pct']:.1f}% | {r['partial_utf8_tok_pct']:.1f}% |\n")
    with open(args.out.replace(".md", ".json"), "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
