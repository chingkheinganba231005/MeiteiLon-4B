"""Build the cleaned, tagged Meetei Mayek corpus.

Pipeline per document
  Bengali-script sources : legacy-font repair -> AU restoration (lexicon) -> transliteration
                           (rules + professional-Mayek lexicon + char n-gram reranking)
  all sources            : Mayek normalization -> line filter (Mayek purity, min words, junk) ->
                           cross-corpus exact line dedup -> eval decontamination -> doc filter
Splits: a deterministic hash of (source, doc_id) puts ~0.5% of each source's documents into
``val`` and ~0.5% into ``test`` (held out for bits-per-byte evaluation, reported per category).

Output: $MM_DATA/corpus/{split}/{category}-{source}.parquet with columns
  id, text, source, category, license, n_chars, pipeline
and $MM_DATA/corpus/stats.json.

Usage:  python -m data_pipeline.build_corpus [--sources a b ...] [--workers 4]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import re
import sys
import time
from collections import Counter
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_pipeline.sources import BY_NAME, SOURCES  # noqa: E402
from mayek import script as S  # noqa: E402
from mayek.beng_repair import AuRestorer, has_font_garbage, repair  # noqa: E402
from mayek.charlm import CharNgramLM  # noqa: E402
from mayek.translit import Transliterator  # noqa: E402

PIPELINE_VERSION = "corpus-v3"
MM = os.environ.get("MM_DATA", "/home/user/mm_data")
OUT = os.path.join(MM, "corpus")
WORK = os.path.join(MM, "work")


def split_of(source: str, doc_id: str) -> str:
    h = int(hashlib.md5(f"{source}|{doc_id}".encode()).hexdigest()[:8], 16) % 1000
    return "val" if h < 5 else ("test" if h < 10 else "train")


# ----------------------------------------------------------------------------- line filters
_URL = re.compile(r"https?://\S+|www\.\S+")
_PIPES = re.compile(r"(\s*\|\s*){2,}")


def clean_line(line: str) -> str | None:
    line = _PIPES.sub(" | ", line).strip(" |")
    if not line:
        return None
    words = S.mayek_words(line)
    if len(words) < 2:
        return None
    prof = S.script_profile(line)
    if prof.get("Mtei", 0.0) < 0.6:
        return None
    # mostly-URL or mostly-digits lines
    if len(_URL.sub("", line)) < 0.5 * len(line):
        return None
    return line


def clean_doc(text: str) -> str:
    text = S.normalize(text)
    out = []
    for ln in text.split("\n"):
        c = clean_line(ln)
        if c:
            out.append(c)
    return "\n".join(out)


# ----------------------------------------------------------------------------- workers
_G = {}


def _init_worker(lex_path, lm_path, au_path):
    with open(lex_path, "rb") as f:
        lex = pickle.load(f)
    lm = CharNgramLM.load(lm_path)
    _G["tr"] = Transliterator(lexicon=lex, charlm=lm, charlm_margin=1.0)
    with open(au_path, "rb") as f:
        _G["au"] = AuRestorer(pickle.load(f))


def _process_beng(item):
    doc_id, text = item
    lines_out = []
    for ln in text.split("\n"):
        r = repair(ln)
        if has_font_garbage(r):
            continue
        if "ৌ" not in r:
            r = _G["au"](r)
        lines_out.append(_G["tr"](r))
    return doc_id, clean_doc("\n".join(lines_out))


def _process_mtei(item):
    doc_id, text = item
    return doc_id, clean_doc(text)


# ----------------------------------------------------------------------------- resources
def build_resources(force: bool = False):
    """Transliteration lexicon + char LM, and the clean-Bengali AU lexicon.

    The lexicon that reranks spelling choices comes from BPCC's human translations into Meetei
    Mayek (train split, written by professional translators; data_pipeline/build_parallel.py must
    run first). Web "native" Mayek is not used for this: much of it follows naive Bengali->Mayek
    conversion (ꯃꯇꯃꯗꯥ, ꯐꯥꯑꯣꯕꯥ), while BPCC, SMOL and FLORES+ dev, three independent professional
    sources, agree on one convention (ꯃꯇꯝꯗ, ꯑꯃ, ꯍꯥꯏꯅ). Measured in results/translit_lexicon_source.json.
    Falls back to native train documents if BPCC has not been built.
    """
    os.makedirs(WORK, exist_ok=True)
    lex_p, lm_p, au_p = (os.path.join(WORK, n) for n in ("translit_lexicon.pkl", "translit_charlm.pkl", "au_lexicon.pkl"))
    if not force and all(os.path.exists(p) for p in (lex_p, lm_p, au_p)):
        return lex_p, lm_p, au_p
    t0 = time.time()
    lex = Counter()
    bp = os.path.join(MM, "parallel", "bpcc_train.jsonl")
    if os.path.exists(bp):
        for line in open(bp, encoding="utf-8"):
            lex.update(S.mayek_words(S.normalize(json.loads(line)["mni"])))
    else:
        print("WARNING: no BPCC Mayek; transliteration lexicon falls back to native web text", flush=True)
        for s in SOURCES:
            if s.category != "native" or s.noncommercial:
                continue
            for did, text in s.loader():
                if text and split_of(s.name, did) == "train":
                    lex.update(S.mayek_words(S.normalize(text)))
    with open(lex_p, "wb") as f:
        pickle.dump(lex, f)
    CharNgramLM(6).fit(lex).save(lm_p)
    au = Counter()
    for s in SOURCES:
        if s.script != "Beng":
            continue
        for _, text in s.loader():
            if text and "ৌ" in text:
                au.update(re.findall("[\u0980-\u09FF]+", repair(text)))
    with open(au_p, "wb") as f:
        pickle.dump(au, f)
    print(f"resources: lexicon {len(lex)} types, AU lexicon {len(au)} types ({time.time()-t0:.0f}s)", flush=True)
    return lex_p, lm_p, au_p


def eval_ngrams(n: int = 8) -> set:
    """Word n-grams of every evaluation text (decontamination)."""
    grams = set()
    ev_dir = os.path.join(MM, "eval_sets")
    if not os.path.isdir(ev_dir):
        return grams
    for fn in os.listdir(ev_dir):
        with open(os.path.join(ev_dir, fn), encoding="utf-8") as f:
            for line in f:
                w = S.mayek_words(S.normalize(line))
                for i in range(len(w) - n + 1):
                    grams.add(" ".join(w[i:i + n]))
    return grams


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--include-nc", action="store_true", help="also process non-commercial sources (tagged)")
    ap.add_argument("--force-resources", action="store_true")
    args = ap.parse_args()
    import pyarrow as pa
    import pyarrow.parquet as pq

    lex_p, lm_p, au_p = build_resources(args.force_resources)
    contam = eval_ngrams()
    print(f"decontamination n-grams: {len(contam)}", flush=True)

    # order matters for dedup: native first, then smaller curated sources, big corpus last
    order = [s for s in SOURCES if s.category == "native"] + [s for s in SOURCES if s.category != "native"]
    if args.sources:
        order = [BY_NAME[n] for n in args.sources]
    seen: set[int] = set()
    stats = {}
    pool = Pool(args.workers, initializer=_init_worker, initargs=(lex_p, lm_p, au_p))
    for src in order:
        if src.noncommercial and not args.include_nc:
            print(f"skip {src.name} (non-commercial license {src.license})")
            continue
        t0 = time.time()
        fn = _process_beng if src.script == "Beng" else _process_mtei
        rows = {"train": [], "val": [], "test": []}
        st = Counter()
        it = ((d, t) for d, t in src.loader() if t)
        for doc_id, text in pool.imap(fn, it, chunksize=256):
            st["docs_in"] += 1
            if not text:
                st["docs_empty"] += 1
                continue
            kept = []
            for ln in text.split("\n"):
                key = hash(re.sub(r"\s+", " ", ln).strip())
                if len(ln) >= 20:
                    if key in seen:
                        st["lines_dup"] += 1
                        continue
                    seen.add(key)
                w = S.mayek_words(ln)
                if contam and any(" ".join(w[i:i + 8]) in contam for i in range(len(w) - 7)):
                    st["lines_contaminated"] += 1
                    continue
                kept.append(ln)
            text = "\n".join(kept)
            if sum(1 for ch in text if S.is_mayek(ch)) < 30:
                st["docs_short"] += 1
                continue
            sp = split_of(src.name, doc_id)
            rows[sp].append({"id": f"{src.name}/{doc_id}", "text": text, "source": src.name, "category": src.category,
                             "license": src.license, "n_chars": len(text), "pipeline": PIPELINE_VERSION})
            st["docs_out"] += 1
            st[f"chars_{sp}"] += len(text)
        for sp, rs in rows.items():
            if not rs:
                continue
            d = os.path.join(OUT, sp)
            os.makedirs(d, exist_ok=True)
            pq.write_table(pa.Table.from_pylist(rs), os.path.join(d, f"{src.category}-{src.name}.parquet"), compression="zstd")
        stats[src.name] = {"category": src.category, "license": src.license, **st, "seconds": round(time.time() - t0)}
        print(src.name, dict(stats[src.name]), flush=True)
    pool.close()
    os.makedirs(OUT, exist_ok=True)
    prev = {}
    sp = os.path.join(OUT, "stats.json")
    if os.path.exists(sp):
        prev = json.load(open(sp))
    prev.update(stats)
    json.dump(prev, open(sp, "w"), indent=1)


if __name__ == "__main__":
    main()
