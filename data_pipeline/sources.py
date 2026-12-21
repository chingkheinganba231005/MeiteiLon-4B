"""Registry of Manipuri text sources.

Every source declares
  category  native   - written in Meetei Mayek by people
            translit - Bengali-script Manipuri converted by our pipeline (mayek.translit)
            mt       - machine-translated into Mayek by a third party (low trust)
  license   SPDX-like string; ``nc`` licenses are excluded from permissive releases
  script    script of the raw text (Mtei / Beng)

Loaders yield (doc_id, text).  Raw files live under $MM_DATA/raw (see data_pipeline/download.py).
"""
from __future__ import annotations

import bz2
import glob
import gzip
import json
import os
import re
from dataclasses import dataclass
from typing import Callable, Iterator

RAW = os.path.join(os.environ.get("MM_DATA", "/home/user/mm_data"), "raw")


@dataclass
class Source:
    name: str
    category: str
    script: str
    license: str
    loader: Callable[[], Iterator[tuple[str, str]]]
    note: str = ""

    @property
    def noncommercial(self) -> bool:
        return "nc" in self.license.lower()


def _parquet_rows(pattern: str, col: str = "text", filt=None):
    import pyarrow.parquet as pq

    for f in sorted(glob.glob(os.path.join(RAW, pattern), recursive=True)):
        t = pq.read_table(f)
        cols = t.column_names
        data = t.to_pydict()
        for i in range(t.num_rows):
            row = {c: data[c][i] for c in cols}
            if filt and not filt(row):
                continue
            yield f"{os.path.basename(f)}:{i}", row[col]


def _jsonl_gz(pattern: str, col: str = "text"):
    for f in sorted(glob.glob(os.path.join(RAW, pattern), recursive=True)):
        op = gzip.open if f.endswith(".gz") else open
        with op(f, "rt", encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                yield f"{os.path.basename(f)}:{i}", json.loads(line).get(col, "")


def _lines(path: str, min_len: int = 1):
    with open(os.path.join(RAW, path), encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            line = line.strip()
            if len(line) >= min_len:
                yield f"L{i}", line


# --- Wikipedia (MediaWiki XML dump) -------------------------------------------
_WIKI_DROP = re.compile(r"^(\{\||\|\}|\||!|\[\[(Category|File|Image|ꯆꯥꯡꯂꯣꯟ|ꯐꯥꯏꯜ):)", re.I)


def _wiki_dump(path: str):
    import mwparserfromhell as mwp

    with bz2.open(os.path.join(RAW, path), "rt", encoding="utf-8") as fh:
        title, ns, buf, in_text = None, None, [], False
        for line in fh:
            if "<title>" in line:
                title = re.sub(r".*<title>(.*)</title>.*", r"\1", line.strip())
            elif "<ns>" in line:
                ns = re.sub(r".*<ns>(.*)</ns>.*", r"\1", line.strip())
            if "<text" in line:
                in_text = True
                buf = [re.sub(r".*<text[^>]*>", "", line)]
                if "</text>" in line:
                    in_text = False
                    buf[-1] = buf[-1].split("</text>")[0]
            elif in_text:
                if "</text>" in line:
                    buf.append(line.split("</text>")[0])
                    in_text = False
                else:
                    buf.append(line)
            if not in_text and buf and ns == "0":
                raw = "".join(buf)
                buf = []
                if raw.lstrip().lower().startswith("#redirect") or "#ꯔꯤꯗꯥꯏꯔꯦꯛꯇ" in raw[:50]:
                    continue
                import html

                raw = html.unescape(raw)
                try:
                    text = mwp.parse(raw).strip_code(normalize=True, collapse=True)
                except Exception:
                    continue
                lines = [ln.strip() for ln in text.split("\n")]
                lines = [ln for ln in lines if ln and not _WIKI_DROP.match(ln)]
                text = "\n".join(lines)
                if len(text) > 50:
                    yield title, text
            elif not in_text:
                buf = []


def _manipurigpt_v11(script: str):
    return _parquet_rows(
        "nanskong__ManipuriGPT-Corpus-v1.1/data/*.parquet",
        filt=lambda r: r.get("language_script") == f"mni-{script}" and r.get("unit") != "word",
    )


def _manipurigpt_v10(script_name: str):
    return _parquet_rows(
        "nanskong__ManipuriGPT-Corpus-v1.0/**/*.parquet", filt=lambda r: r.get("script") == script_name
    )


SOURCES: list[Source] = [
    # ---------------- native Meetei Mayek ----------------
    Source("indiccorp_v2", "native", "Mtei", "cc0-1.0", lambda: _lines("ai4bharat__IndicCorpV2/data/mni.txt", 10),
           "AI4Bharat IndicCorp v2 (news/web), native Mayek"),
    Source("mniwiki_2026_12", "native", "Mtei", "cc-by-sa-4.0", lambda: _wiki_dump("mniwiki_dump/mniwiki-latest-pages-articles.xml.bz2"),
           "Manipuri Wikipedia, Dec 2026 dump"),
    Source("mniwiktionary_2026_12", "native", "Mtei", "cc-by-sa-4.0", lambda: _wiki_dump("mniwiki_dump/mniwiktionary-latest-pages-articles.xml.bz2"),
           "Manipuri Wiktionary, Dec 2026 dump"),
    Source("fineweb2_mni_mtei", "native", "Mtei", "odc-by-1.0", lambda: _parquet_rows("HuggingFaceFW__fineweb-2/data/mni_Mtei/*/*.parquet"),
           "FineWeb-2 kept split"),
    Source("fineweb2_mni_mtei_removed", "native", "Mtei", "odc-by-1.0", lambda: _parquet_rows("HuggingFaceFW__fineweb-2/data/mni_Mtei_removed/*/*.parquet"),
           "FineWeb-2 documents removed by its filters; re-filtered here"),
    Source("manipurigpt_v11_mtei", "native", "Mtei", "mixed-nc", lambda: _manipurigpt_v11("Mtei"),
           "ManipuriGPT-Corpus v1.1 (passages; provenance partly unknown)"),
    Source("manipurigpt_v10_mtei", "native", "Mtei", "cc-by-nc-4.0", lambda: _manipurigpt_v10("meitei"),
           "ManipuriGPT-Corpus v1.0 Mayek rows; unknown provenance, partly machine-transliterated"),
    # ---------------- Bengali script -> transliterated ----------------
    Source("mwirelabs", "translit", "Beng", "cc-by-sa-4.0", lambda: _parquet_rows("MWirelabs__meitei-monolingual-corpus/data/*.parquet"),
           "MWire Labs Meitei monolingual corpus (Bengali script, 1.77M sentences)"),
    Source("sangraha_verified", "translit", "Beng", "cc-by-4.0", lambda: _parquet_rows("ai4bharat__sangraha/verified/mni/*.parquet"),
           "AI4Bharat Sangraha verified mni"),
    Source("madlad400", "translit", "Beng", "odc-by-1.0", lambda: _jsonl_gz("allenai__MADLAD-400/data*/mni/*clean*.jsonl.gz"),
           "MADLAD-400 mni clean (v1 + v1.5)"),
    Source("madlad400_noisy", "translit", "Beng", "odc-by-1.0", lambda: _jsonl_gz("allenai__MADLAD-400/data/mni/mni_noisy_0000.jsonl.gz"),
           "MADLAD-400 mni noisy"),
    Source("hplt2", "translit", "Beng", "cc0-1.0", lambda: _parquet_rows("HPLT__HPLT2.0_cleaned/mni_Beng/*.parquet"),
           "HPLT v2 cleaned mni_Beng"),
    Source("fineweb2_mni_beng", "translit", "Beng", "odc-by-1.0", lambda: _parquet_rows("HuggingFaceFW__fineweb-2/data/mni_Beng/*/*.parquet"),
           "FineWeb-2 mni_Beng"),
    Source("manipurigpt_v11_beng", "translit", "Beng", "mixed-nc", lambda: _manipurigpt_v11("Beng")),
    # Manipuri side of a mined PIB/PMI en-mni corpus: the pairs are often misaligned (3 of 8 sampled),
    # so only the Manipuri sentences are used, as monolingual text (government press releases)
    Source("joyson117_pib", "translit", "Beng", "mit", lambda: _jsonl_gz("joyson117__english-manipuri-parallel-corpus/pib_pmi/*.jsonl", col="Manipuri"),
           "joyson117 English-Manipuri PIB/PMI corpus, Manipuri side only (gated)"),
    # set1 (high quality) and set2 (medium); set3 is glyph-converted text the card itself calls low quality
    Source("joyson117_mono", "translit", "Beng", "mit", lambda: _jsonl_gz("joyson117__manipuri-monolingual-corpus/set[12]/*.json"),
           "joyson117 monolingual corpus, sets 1-2 (gated)"),
]

BY_NAME = {s.name: s for s in SOURCES}
