"""English <-> Meetei Mayek parallel data from BPCC (ai4bharat; human translations into Meetei Mayek).

BPCC mni_Mtei subsets (gated dataset ai4bharat/BPCC; accept its terms on Hugging Face first):
  bpcc-seed-latest, bpcc-seed-v2, bpcc-seed-v1 (= wiki), daily   BPCC-Human, CC-BY-4.0
  ilci                                                            existing seed corpus, CC0
Pairs are deduplicated on the English side (the newest release wins), cleaned, decontaminated
against every evaluation set (Mayek and English word 8-grams, plus exact English sentences), and
split 99/0.5/0.5 by a hash of the English sentence.

Outputs:
  $MM_DATA/corpus/{train,val,test}/parallel-bpcc.parquet   documents of ~16 consecutive pairs in mixed
                                                           layouts (line-interleaved either direction,
                                                           labelled, or paragraph-parallel), for CPT
  $MM_DATA/parallel/bpcc_{train,val,test}.jsonl            the pairs themselves (MT SFT and evaluation)

Usage:  python -m data_pipeline.build_parallel
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_pipeline.build_corpus import eval_ngrams  # noqa: E402
from mayek import script as S  # noqa: E402

MM = os.environ.get("MM_DATA", "/home/user/mm_data")
RAW = os.path.join(MM, "raw", "ai4bharat__BPCC")
SUBSETS = [  # priority order: first occurrence of an English sentence wins
    ("bpcc-seed-latest/mni_Mtei.tsv", "bpcc_h", "cc-by-4.0"),
    ("bpcc-seed-v2/mni_Mtei.tsv", "bpcc_h", "cc-by-4.0"),
    ("bpcc-seed-v1/mni_Mtei.tsv", "bpcc_h", "cc-by-4.0"),
    ("daily/mni_Mtei.tsv", "bpcc_h_daily", "cc-by-4.0"),
    ("ilci/mni_Mtei.tsv", "bpcc_ilci", "cc0-1.0"),
]
PIPELINE_VERSION = "parallel-v1"
PAIRS_PER_DOC = 16
LABEL_EN, LABEL_MNI = "English", "ꯃꯤꯇꯩꯂꯣꯟ"


def _norm_en(s: str) -> str:
    return " ".join(s.split())


def split_of(en: str) -> str:
    h = int(hashlib.md5(_norm_en(en).lower().encode()).hexdigest()[:8], 16) % 1000
    return "val" if h < 5 else ("test" if h < 10 else "train")


def english_eval_ngrams(n: int = 8):
    grams, sents = set(), set()
    for f in glob.glob(os.path.join(MM, "bench", "*.jsonl")):
        for r in map(json.loads, open(f, encoding="utf-8")):
            for k in ("en", "context_en"):
                t = r.get(k)
                if not t:
                    continue
                sents.add(_norm_en(t).lower())
                w = re.findall(r"[a-z0-9']+", t.lower())
                for i in range(len(w) - n + 1):
                    grams.add(" ".join(w[i:i + n]))
    return grams, sents


def load_pairs():
    csv.field_size_limit(10**9)
    seen, pairs = set(), []
    for rel, src, lic in SUBSETS:
        path = os.path.join(RAW, rel)
        if not os.path.exists(path):
            print("missing", rel)
            continue
        for r in csv.DictReader(open(path, encoding="utf-8"), delimiter="\t"):
            en, mn = (r.get("src") or "").strip(), S.normalize((r.get("tgt") or "").strip())
            if r.get("src_lang", "eng_Latn") != "eng_Latn":
                en, mn = mn, en
            key = _norm_en(en).lower()
            if not en or not mn or key in seen:
                continue
            seen.add(key)
            pairs.append({"en": _norm_en(en), "mni": " ".join(mn.split()), "source": src, "license": lic, "subset": rel.split("/")[0]})
    return pairs


def make_doc(pairs, rng) -> str:
    style = rng.randrange(4)
    if style == 0:
        return "\n".join(f"{p['en']}\n{p['mni']}" for p in pairs)
    if style == 1:
        return "\n".join(f"{p['mni']}\n{p['en']}" for p in pairs)
    if style == 2:
        a, b = (LABEL_EN, LABEL_MNI) if rng.random() < 0.5 else (LABEL_MNI, LABEL_EN)
        get = {LABEL_EN: "en", LABEL_MNI: "mni"}
        return "\n\n".join(f"{a}: {p[get[a]]}\n{b}: {p[get[b]]}" for p in pairs)
    first, second = ("en", "mni") if rng.random() < 0.5 else ("mni", "en")
    return " ".join(p[first] for p in pairs) + "\n\n" + " ".join(p[second] for p in pairs)


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq

    pairs = load_pairs()
    print("pairs after dedup:", len(pairs))
    mgrams = eval_ngrams()
    egrams, esents = english_eval_ngrams()
    print(f"decontamination: {len(mgrams)} Mayek 8-grams, {len(egrams)} English 8-grams, {len(esents)} English sentences")
    kept, stats = {"train": [], "val": [], "test": []}, {"dropped_contaminated": 0, "dropped_short_or_script": 0}
    for p in pairs:
        if len(p["en"]) < 8 or len(p["mni"]) < 6 or S.mayek_purity(p["mni"]) < 0.6:
            stats["dropped_short_or_script"] += 1
            continue
        mw = S.mayek_words(p["mni"])
        ew = re.findall(r"[a-z0-9']+", p["en"].lower())
        if (p["en"].lower() in esents or any(" ".join(mw[i:i + 8]) in mgrams for i in range(len(mw) - 7))
                or any(" ".join(ew[i:i + 8]) in egrams for i in range(len(ew) - 7))):
            stats["dropped_contaminated"] += 1
            continue
        kept[split_of(p["en"])].append(p)
    out_pairs = os.path.join(MM, "parallel")
    os.makedirs(out_pairs, exist_ok=True)
    rng = random.Random(0)
    for sp, ps in kept.items():
        with open(os.path.join(out_pairs, f"bpcc_{sp}.jsonl"), "w", encoding="utf-8") as f:
            for i, p in enumerate(ps):
                f.write(json.dumps(dict(p, id=f"bpcc-{sp}-{i}"), ensure_ascii=False) + "\n")
        rows = []
        for j in range(0, len(ps), PAIRS_PER_DOC):
            chunk = ps[j:j + PAIRS_PER_DOC]
            text = make_doc(chunk, rng)
            lic = "cc-by-4.0" if any(p["license"] == "cc-by-4.0" for p in chunk) else "cc0-1.0"
            rows.append({"id": f"bpcc/{sp}-{j // PAIRS_PER_DOC}", "text": text, "source": "bpcc", "category": "parallel",
                         "license": lic, "n_chars": len(text), "pipeline": PIPELINE_VERSION})
        d = os.path.join(MM, "corpus", sp)
        os.makedirs(d, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), os.path.join(d, "parallel-bpcc.parquet"), compression="zstd")
        mchars = sum(len(p["mni"]) for p in ps)
        stats[f"{sp}_pairs"], stats[f"{sp}_docs"], stats[f"{sp}_mni_chars"] = len(ps), len(rows), mchars
    print(stats)
    json.dump(stats, open(os.path.join(out_pairs, "bpcc_stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
