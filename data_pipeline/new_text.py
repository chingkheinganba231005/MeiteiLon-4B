"""How much new text a candidate source would add to pretraining corpus v3.

Each candidate goes through build_corpus's own steps (for Bengali script: font repair, AU restoration
and transliteration; then the line filters, exact line dedup, decontamination and the short-document
filter) after every corpus v3 source, so a line counts as new only if corpus v3 does not already hold
it. Each candidate is measured against corpus v3 alone. To show that the transliteration matches the
one corpus v3 was built with, HPLT 2.0 is transliterated with the same resources first and its lines
are looked up among corpus v3's HPLT 2.0 lines.

Candidates, under $MM_DATA/raw/:

    hplt3_mni_beng   HPLT__HPLT3.0/mni_Beng/*.jsonl.zst, from
                     wget -O - https://data.hplt-project.org/three/sorted/mni_Beng.map | wget -nd -P DIR -i -
    glotcc_mni_beng  cis-lmu__GlotCC-V1/v1.0/mni-Beng/*.parquet
    glotcc_mni_mtei  cis-lmu__GlotCC-V1/v1.0/mni-Mtei/*.parquet

It also needs what build_corpus needs (parallel/bpcc_train.jsonl, eval_sets/) and, for the check,
raw/HPLT__HPLT2.0_cleaned/mni_Beng/*.parquet. The AU lexicon is built from whichever Bengali-script
sources are present under raw/. CORPUS holds corpus v3's corpus/{train,val,test}/*.parquet, as in the
data repo. HPLT 3.0 needs `pip install zstandard`.

    python data_pipeline/new_text.py CORPUS results/new_text.json [--docs DIR]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import os
import re
import sys
from collections import Counter
from multiprocessing import Pool
from urllib.parse import urlparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_pipeline import build_corpus as B  # noqa: E402
from data_pipeline.sources import BY_NAME, RAW  # noqa: E402
from mayek import script as S  # noqa: E402


def line_key(ln: str) -> int:
    """build_corpus's dedup key (whitespace collapsed), as a hash that does not change between runs."""
    return int.from_bytes(hashlib.blake2b(re.sub(r"\s+", " ", ln).strip().encode(), digest_size=8).digest(), "little")


def corpus_keys(corpus: str) -> dict[str, set[int]]:
    """Keys of corpus v3's lines of 20 characters or more, by source."""
    import pyarrow.parquet as pq

    by_src: dict[str, set[int]] = {}
    for f in sorted(glob.glob(os.path.join(corpus, "corpus", "*", "*.parquet"))):
        ks = by_src.setdefault(os.path.basename(f).split("-", 1)[1][: -len(".parquet")], set())
        for text in pq.read_table(f, columns=["text"]).column("text").to_pylist():
            ks.update(line_key(ln) for ln in text.split("\n") if len(ln) >= 20)
    return by_src


def _hplt3():
    """(doc_id, text, url, quality bin); HPLT 3.0 files are named by their quality bin, 5 to 10."""
    import zstandard

    for f in sorted(glob.glob(os.path.join(RAW, "HPLT__HPLT3.0/mni_Beng/*.jsonl.zst"))):
        with open(f, "rb") as fh:
            for i, line in enumerate(io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8")):
                d = json.loads(line)
                yield f"{os.path.basename(f)}:{i}", d["text"], d.get("u", ""), os.path.basename(f).split("_")[0]


def _glotcc(script: str):
    import pyarrow.parquet as pq

    for f in sorted(glob.glob(os.path.join(RAW, f"cis-lmu__GlotCC-V1/v1.0/mni-{script}/*.parquet"))):
        t = pq.read_table(f, columns=["content", "warc-target-uri"]).to_pydict()
        for i, (text, url) in enumerate(zip(t["content"], t["warc-target-uri"])):
            yield f"{os.path.basename(f)}:{i}", text, url, None


CANDIDATES = {
    "hplt3_mni_beng": ("Beng", _hplt3),
    "glotcc_mni_beng": ("Beng", lambda: _glotcc("Beng")),
    "glotcc_mni_mtei": ("Mtei", lambda: _glotcc("Mtei")),
}


def count_new(processed, by_src: dict[str, set[int]], contam: set, meta: dict) -> tuple[dict, list]:
    """build_corpus's per-document loop on (doc_id, processed text) pairs, after every corpus v3 source.

    meta[doc_id] gives the raw text's length ("chars"), its "host" and "url", and its quality "bin" or
    None. Returns the counts (chars_in: raw text; chars_filtered: the text after the line filters, and
    for Bengali script after transliteration) and the documents that keep at least 30 Mayek letters. A
    line of 20 characters or more that corpus v3 or an earlier document holds is dropped and its
    characters credited to the source that holds it ("itself" for a repeat inside the candidate).
    """
    seen = set().union(*by_src.values()) if by_src else set()
    st, dup_by, bins, hosts, docs = Counter(), Counter(), {}, Counter(), []
    for did, text in processed:
        m = meta[did]
        cs = [st]
        if m["bin"] is not None:
            cs.append(bins.setdefault(m["bin"], Counter()))
        for c in cs:
            c["docs_in"] += 1
            c["chars_in"] += m["chars"]
        if not text:
            st["docs_empty"] += 1
            continue
        st["chars_filtered"] += len(text)
        kept = []
        for ln in text.split("\n"):
            if len(ln) >= 20:
                k = line_key(ln)
                if k in seen:
                    for c in cs:
                        c["chars_dup"] += len(ln)
                    dup_by[next((s for s, ks in by_src.items() if k in ks), "itself")] += len(ln)
                    continue
                seen.add(k)
            w = S.mayek_words(ln)
            if contam and any(" ".join(w[i:i + 8]) in contam for i in range(len(w) - 7)):
                st["lines_contaminated"] += 1
                continue
            kept.append(ln)
        out = "\n".join(kept)
        if sum(1 for ch in out if S.is_mayek(ch)) < 30:
            st["docs_short"] += 1
            continue
        for c in cs:
            c["docs_out"] += 1
            c["chars_out"] += len(out)
        hosts[m["host"]] += len(out)
        docs.append({"id": did, "url": m["url"], "text": out})
    res = dict(st)
    if bins:
        res["by_quality_bin"] = {k: dict(v) for k, v in sorted(bins.items(), key=lambda kv: int(kv[0]))}
    res["dup_chars_by_source"] = dict(dup_by.most_common())
    res["new_chars_by_site"] = dict(hosts.most_common(12))
    return res, docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("out")
    ap.add_argument("--only", nargs="*", choices=sorted(CANDIDATES), help="candidates to measure (default: all)")
    ap.add_argument("--docs", help="also write each candidate's new documents to DIR/<candidate>.jsonl")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    resources = B.build_resources()
    contam = B.eval_ngrams()
    by_src = corpus_keys(args.corpus)
    pool = Pool(args.workers, initializer=B._init_worker, initargs=resources)

    mine = set()
    for _, text in pool.imap(B._process_beng, ((d, t) for d, t in BY_NAME["hplt2"].loader() if t), chunksize=64):
        mine.update(line_key(ln) for ln in text.split("\n") if len(ln) >= 20)
    ref = by_src.get("hplt2", set())
    res = {"hplt2_check": {"corpus_v3_hplt2_lines": len(ref), "reproduced": len(ref & mine)},
           "corpus_v3_lines_keyed": sum(map(len, by_src.values()))}
    print(f"HPLT 2.0 lines reproduced: {len(ref & mine)} of {len(ref)}", flush=True)

    for name in args.only or CANDIDATES:
        script, loader = CANDIDATES[name]
        meta, items = {}, []
        for did, text, url, qbin in loader():
            meta[did] = {"url": url, "host": urlparse(url).netloc.lower().removeprefix("www."), "bin": qbin,
                         "chars": len(text or "")}
            items.append((did, text or ""))
        fn = B._process_beng if script == "Beng" else B._process_mtei
        r, docs = count_new(pool.imap(fn, items, chunksize=64), by_src, contam, meta)
        res[name] = r
        print(f"{name}: {r.get('docs_in', 0)} docs, {r.get('chars_in', 0)} chars; after the line filters "
              f"{r.get('chars_filtered', 0)}, of which corpus v3 holds {r.get('chars_dup', 0)}; "
              f"new {r.get('chars_out', 0)} chars in {r.get('docs_out', 0)} docs", flush=True)
        if args.docs:
            os.makedirs(args.docs, exist_ok=True)
            with open(os.path.join(args.docs, f"{name}.jsonl"), "w", encoding="utf-8") as f:
                f.writelines(json.dumps(d, ensure_ascii=False) + "\n" for d in docs)
    pool.close()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(res, open(args.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
