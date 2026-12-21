"""How each source spells the word endings -ꯗ/-ꯗꯥ, -ꯕ/-ꯕꯥ, -ꯒ/-ꯒꯥ and -ꯅ/-ꯅꯥ (locative, nominaliser,
comitative, agentive): counts of words that end in the bare consonant vs the consonant + ꯥ.

  python -m bench.final_aa TRANSLIT_DIR [--native-dir NATIVE_DIR] [--out results/final_aa.json]

TRANSLIT_DIR holds the corpus/test translit-*.parquet files of the mayek-llm-data dataset (the transliterated
part of the pretraining text), NATIVE_DIR its corpus/train native-*.parquet files (text written directly in
Mayek, from the web). Professional Mayek (BPCC, IN22, SMOL, FLORES+ dev) is read from $MM_DATA, the chat SFT
data and v4's MayekQA answers from this repository."""
import argparse
import collections
import glob
import gzip
import json
import os
import re

import pandas as pd

MM = os.environ.get("MM_DATA", "/home/user/mm_data")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORD = re.compile(r"[\uABC0-\uABED]+")
ENDS = ("ꯗ", "ꯕ", "ꯒ", "ꯅ")


def count(texts) -> dict:
    c = collections.Counter()
    for t in texts:
        for w in WORD.findall(t):
            for e in ENDS:
                if len(w) > 2 and w.endswith(e + "ꯥ"):
                    c[e + "ꯥ"] += 1
                elif len(w) > 1 and w.endswith(e):
                    c[e] += 1
    return {e: {"bare": c[e], "with_aa": c[e + "ꯥ"], "with_aa_pct": round(100 * c[e + "ꯥ"] / max(1, c[e] + c[e + "ꯥ"]), 1)}
            for e in ENDS}


def lines(path):
    with open(path, encoding="utf-8") as f:
        yield from f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("translit_dir")
    ap.add_argument("--native-dir", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ev = os.path.join(MM, "eval_sets")
    src = {
        "transliterated pretraining text (corpus/test)":
            (t for f in sorted(glob.glob(os.path.join(a.translit_dir, "translit-*.parquet"))) for t in pd.read_parquet(f).text),
        "BPCC train (professional)": (json.loads(l)["mni"] for l in lines(os.path.join(MM, "parallel", "bpcc_train.jsonl"))),
        "IN22 Gen + Conv": (l for n in ("in22_gen", "in22_conv") for l in lines(os.path.join(ev, f"{n}_mni_mtei.txt"))),
        "SMOL": lines(os.path.join(ev, "smolsent_mni_mtei.txt")),
        "FLORES+ dev (professional translation)": lines(os.path.join(ev, "flores_dev_mni_mtei.txt")),
        "FLORES+ devtest (transliterated from mni_Beng)": lines(os.path.join(ev, "flores_devtest_mni_mtei.txt")),
        "chat SFT data (IndicTrans2)": (m["content"] for l in gzip.open(os.path.join(ROOT, "data_pipeline", "chat", "chat_mni.jsonl.gz"), "rt",
                                                                       encoding="utf-8") for m in json.loads(l)["mni"]),
        "v4's MayekQA answers": (json.loads(l)["answer"] for l in lines(os.path.join(ROOT, "results", "mayekqa_v4_q4.scored.jsonl"))),
    }
    if a.native_dir:
        for f in sorted(glob.glob(os.path.join(a.native_dir, "native-*.parquet"))):
            src[f"native web text: {os.path.basename(f)[7:-8]}"] = pd.read_parquet(f).text
    res = {name: count(texts) for name, texts in src.items()}
    print("| source | " + " | ".join(f"{e} : {e}ꯥ" for e in ENDS) + " |")
    print("|---|" + "---:|" * len(ENDS))
    for name, r in res.items():
        print(f"| {name} | " + " | ".join(f"{r[e]['bare']} : {r[e]['with_aa']}" for e in ENDS) + " |")
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
