"""Generate Meetei Mayek text from a Track B model (qualitative check).

Usage:
  python -m trackb.sample --run $MM_DATA/runs/final16k --data $MM_DATA/tok/qwen35-mayek16k-v2 \
      --prompt "ꯃꯅꯤꯄꯨꯔ" --n 3
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trackb.score import load_scorer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--prompt", nargs="*", default=["ꯃꯅꯤꯄꯨꯔ", "ꯏꯝꯐꯥꯜ, ꯑꯣꯛꯇꯣꯕꯔ ꯱꯲:", "ꯃꯤꯇꯩꯂꯣꯟ"])
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--max-new", type=int, default=60)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    model, rust, to_compact = load_scorer(args.run, args.data)
    from_compact = {c: o for o, c in to_compact.items()}
    for p in args.prompt:
        ids = [0] + [to_compact.get(i, 1) for i in rust.encode(p, add_special_tokens=False).ids]
        for _ in range(args.n):
            out = model.generate(torch.tensor([ids]), max_new=args.max_new, temperature=args.temperature,
                                 top_k=args.top_k, eos_id=0)[0].tolist()
            text = rust.decode([from_compact[c] for c in out[1:] if c in from_compact])
            print(f"[{p}] {text}\n", flush=True)


if __name__ == "__main__":
    main()
