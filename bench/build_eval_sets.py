"""Build MayekBench evaluation sets from public Manipuri benchmarks (Bengali script -> Meetei Mayek).

Sources (all openly downloadable):
  FLORES-200 en<->mni (via google/IndicGenBench_flores_in, CC-BY-SA-4.0): dev 997 / devtest 1012
  SIB-200 mni_Beng topic classification (Davlan/sib200, CC-BY-SA-4.0): 701 / 99 / 204
  XorQA-In mni (google/IndicGenBench_xorqa_in): Manipuri questions over English passages
  SMOL smolsent en<->mni-Mtei (google/smol, CC-BY-4.0): 863 pairs written natively in Mayek (gold)
  IN22-Gen / IN22-Conv en<->mni_Mtei (ai4bharat, gated, CC-BY-4.0): 1024 / 1503 expert translations
    written in Mayek (gold), when downloaded to $MM_DATA/raw/ai4bharat__IN22/{gen,conv}/

The Manipuri side is published in Bengali script; it is converted with the same repair +
transliteration pipeline as the corpus (*silver* Mayek, field `mni_mtei_silver`).  When the gated
openlanguagedata/flores_plus is downloaded, FLORES and SIB-200 (whose sentences are FLORES
sentences) get **gold** human Meetei Mayek in `mni_mtei`, matched by the English sentence:
devtest is a manual transliteration of mni_Beng, dev an independent translation (IndicTrans2 team).

Also writes plain-text copies to $MM_DATA/eval_sets/ so corpus building decontaminates against them.

Output: $MM_DATA/bench/{flores_dev,flores_devtest,sib200_*,xorqa_dev,xorqa_test,smol,in22_gen,in22_conv}.jsonl
"""
from __future__ import annotations

import ast
import csv
import json
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mayek.beng_repair import AuRestorer, repair  # noqa: E402
from mayek.charlm import CharNgramLM  # noqa: E402
from mayek.translit import Transliterator  # noqa: E402

MM = os.environ.get("MM_DATA", "/home/user/mm_data")
RAW = os.path.join(MM, "raw", "benchmarks")
OUT = os.path.join(MM, "bench")
EVS = os.path.join(MM, "eval_sets")


def make_converter():
    work = os.path.join(MM, "work")
    lex = pickle.load(open(os.path.join(work, "translit_lexicon.pkl"), "rb"))
    lm = CharNgramLM.load(os.path.join(work, "translit_charlm.pkl"))
    tr = Transliterator(lexicon=lex, charlm=lm, charlm_margin=1.0)
    au = AuRestorer(pickle.load(open(os.path.join(work, "au_lexicon.pkl"), "rb")))

    def convert(text: str) -> str:
        r = repair(text)
        if "ৌ" not in r:
            r = au(r)
        return tr(r)

    return convert


def _examples(path):
    d = json.load(open(path))
    return d["examples"] if isinstance(d, dict) and "examples" in d else d


def write_jsonl(name, rows):
    with open(os.path.join(OUT, f"{name}.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(rows))


def flores_plus_gold():
    """English sentence -> gold mni_Mtei from FLORES+ (dev + devtest), if downloaded."""
    root = os.path.join(MM, "raw", "openlanguagedata__flores_plus")
    gold = {}
    for split in ("dev", "devtest"):
        pe, pm = (os.path.join(root, split, f"{l}.jsonl") for l in ("eng_Latn", "mni_Mtei"))
        if not (os.path.exists(pe) and os.path.exists(pm)):
            continue
        en = {r["id"]: r["text"] for r in map(json.loads, open(pe, encoding="utf-8"))}
        mt = {r["id"]: r["text"] for r in map(json.loads, open(pm, encoding="utf-8"))}
        for k, e in en.items():
            if k in mt:
                gold[" ".join(e.split())] = mt[k]
    return gold


def _en_words(t: str) -> list[str]:
    import re

    return re.findall(r"[a-z0-9']+", t.lower())


def bpcc_overlap(rows: list[dict], n: int = 8) -> set[str]:
    """Ids of rows whose English sentence (or one of its word 8-grams) is in the BPCC train split.
    build_parallel.py drops such pairs when it is re-run after this script; until then the overlapping
    benchmark items are left out instead."""
    p = os.path.join(MM, "parallel", "bpcc_train.jsonl")
    if not os.path.exists(p):
        return set()
    sents, grams = set(), set()
    for r in map(json.loads, open(p, encoding="utf-8")):
        w = _en_words(r["en"])
        sents.add(" ".join(w))
        grams.update(" ".join(w[i:i + n]) for i in range(len(w) - n + 1))
    hit = set()
    for r in rows:
        w = _en_words(r["en"])
        if " ".join(w) in sents or any(" ".join(w[i:i + n]) in grams for i in range(len(w) - n + 1)):
            hit.add(r["id"])
    return hit


def in22() -> dict:
    """IN22-Gen / IN22-Conv (gold Mayek); returns the plain Mayek lines per set for decontamination
    (all items, also those left out of the benchmark because they overlap BPCC train)."""
    import pyarrow.parquet as pq

    plain = {}
    for name in ("gen", "conv"):
        p = os.path.join(MM, "raw", "ai4bharat__IN22", name, "data", "train-00000-of-00001.parquet")
        if not os.path.exists(p):
            continue
        t = pq.read_table(p).to_pylist()
        rows = [{"id": f"in22{name}-{i}", "en": r["eng_Latn"], "mni_mtei": r["mni_Mtei"], "domain": r.get("domain")}
                for i, r in enumerate(t)]
        plain[f"in22_{name}"] = [r["mni_mtei"] for r in rows]
        hit = bpcc_overlap(rows)
        write_jsonl(f"in22_{name}", [r for r in rows if r["id"] not in hit])
        print(f"  in22_{name}: {len(rows) - len(hit)} of {len(rows)} (left out, English in BPCC train: {len(hit)})")
    return plain


def write_plain(plain: dict):
    for name, lines in plain.items():
        with open(os.path.join(EVS, f"{name}_mni_mtei.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(l.replace("\n", " ") for l in lines) + "\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(EVS, exist_ok=True)
    conv = make_converter()
    gold = flores_plus_gold()
    print("FLORES+ gold sentences:", len(gold))
    plain = {}

    # FLORES (the xx->en file has the Manipuri side as source, en as target)
    for split, fn in (("dev", "flores_mni_en_dev.json"), ("devtest", "flores_mni_en_test.json")):
        rows = []
        for i, e in enumerate(_examples(os.path.join(RAW, fn))):
            silver = conv(e["source"])
            g = gold.get(" ".join(e["target"].split()))
            rows.append({"id": f"flores-{split}-{i}", "en": e["target"], "mni_beng": e["source"],
                         "mni_mtei": g or silver, "mni_mtei_silver": silver, "gold": g is not None})
        write_jsonl(f"flores_{split}", rows)
        print(f"  flores_{split}: {sum(r['gold'] for r in rows)}/{len(rows)} gold")
        plain[f"flores_{split}"] = [r["mni_mtei"] for r in rows] + [r["mni_mtei_silver"] for r in rows]

    # SIB-200 (FLORES sentences with topic labels)
    for split in ("train", "dev", "test"):
        def read(lang):
            with open(os.path.join(RAW, "data", lang, f"{split}.tsv"), encoding="utf-8") as f:
                return {r["index_id"]: r for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)}
        mni, eng = read("mni_Beng"), read("eng_Latn")
        rows = []
        for k, r in mni.items():
            en = eng.get(k, {}).get("text", "")
            silver = conv(r["text"].strip())
            g = gold.get(" ".join(en.split()))
            rows.append({"id": f"sib-{split}-{k}", "category": r["category"], "en": en, "mni_beng": r["text"].strip(),
                         "mni_mtei": g or silver, "mni_mtei_silver": silver, "gold": g is not None})
        write_jsonl(f"sib200_{split}", rows)
        print(f"  sib200_{split}: {sum(r['gold'] for r in rows)}/{len(rows)} gold")
        plain[f"sib200_{split}"] = [r["mni_mtei"] for r in rows] + [r["mni_mtei_silver"] for r in rows]

    # XorQA-In: Manipuri question, English passage, answer in English and (translated) Manipuri
    for split, fn in (("dev", "xorqa_mni_dev.json"), ("test", "xorqa_mni_test.json")):
        rows = []
        for i, e in enumerate(_examples(os.path.join(RAW, fn))):
            ta = e.get("translated_answers")
            ta = ast.literal_eval(ta) if isinstance(ta, str) else ta  # stored as a Python literal string
            an = e.get("answers")
            an = ast.literal_eval(an) if isinstance(an, str) else an
            rows.append({"id": f"xorqa-{split}-{i}", "context_en": e["context"], "question_beng": e["question"],
                         "question_mtei": conv(e["question"]), "answer_en": [a["text"] for a in an],
                         "answer_mtei": [conv(a["text"]) for a in ta]})
        write_jsonl(f"xorqa_{split}", rows)
        plain[f"xorqa_{split}"] = [r["question_mtei"] for r in rows]

    # SMOL: gold Mayek (no conversion)
    smol = os.path.join(MM, "raw", "google__smol", "smolsent", "en_mni-Mtei.jsonl")
    if os.path.exists(smol):
        rows = [{"id": f"smol-{r['id']}", "en": r["src"], "mni_mtei": r["trg"]}
                for r in map(json.loads, open(smol, encoding="utf-8"))]
        write_jsonl("smol", rows)

    plain.update(in22())
    write_plain(plain)


if __name__ == "__main__":
    main()
