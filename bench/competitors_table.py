"""Head-to-head tables from results/bench_competitors.jsonl (bits-per-byte) and
results/mayekbench.jsonl (topic + translation), as markdown on stdout.

    python -m bench.competitors_table > results/competitors_tables.md

Bits-per-byte (lower is better) is comparable across tokenizers.  For each model and test set the
latest row wins; rows with a non-default --prefix are ignored unless no default row exists.
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BPB_SETS = ["smol", "flores-devtest", "native-test"]
MT_SETS = ["flores", "smol", "in22gen", "in22conv", "bpcc"]


def _rows(name):
    p = os.path.join(ROOT, "results", name)
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


def bpb_table() -> str:
    best: dict[tuple[str, str], float] = {}
    for r in _rows("bench_competitors.jsonl"):
        if r.get("docs") != 400 or r.get("prefix"):
            continue
        best[(r["model"], r["data"])] = r["bpb"]
    models = sorted({m for m, _ in best}, key=lambda m: best.get((m, "smol"), 9))
    out = ["| model | " + " | ".join(BPB_SETS) + " |", "|---|" + "---|" * len(BPB_SETS)]
    for m in models:
        out.append(f"| {m} | " + " | ".join(f"{best[(m, d)]:.3f}" if (m, d) in best else "–" for d in BPB_SETS) + " |")
    return "\n".join(out)


def mt_table(limit=200) -> str:
    latest = {}
    for r in _rows("mayekbench.jsonl"):
        if r.get("limit") == limit:
            latest[r["model"]] = r
    out = []
    for direction in ("en2mni", "mni2en"):
        out += [f"\n**{direction}** (chrF, {limit} sentences per set; *translit* = Bengali-script output converted to Mayek)\n",
                "| model | sib acc | " + " | ".join(MT_SETS) + " |", "|---|---|" + "---|" * len(MT_SETS)]
        for m, r in sorted(latest.items(), key=lambda kv: -kv[1].get(f"mt_{direction}_flores_chrf", 0)):
            cells = []
            for s in MT_SETS:
                v = r.get(f"mt_{direction}_{s}_chrf")
                t = r.get(f"mt_{direction}_{s}_chrf_translit")
                cells.append("–" if v is None else f"{v:.1f}" + (f" ({t:.1f} translit)" if t is not None else ""))
            sib = r.get("sib_acc")
            out.append(f"| {m} | {'–' if sib is None else f'{sib:.3f}'} | " + " | ".join(cells) + " |")
    return "\n".join(out)


if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    print("### Language modelling: bits per byte, 400 documents per set (lower is better)\n")
    print(bpb_table())
    print("\n### Topic classification and translation\n")
    print(mt_table(limit))
