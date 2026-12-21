"""Bilingual bridge documents: Manipuri Wikipedia articles paired with their English counterparts.

For every *train-split* article of the Manipuri Wikipedia dump that has an English interlanguage
link, the English lead section is fetched with the MediaWiki API and the two are joined into one
document (Mayek first or English first, at random).  Such comparable-document pairs teach the model
that the two languages describe the same things, which helps carry its English knowledge into
Mayek.  Both sides are CC-BY-SA (Wikipedia).

Output: $MM_DATA/corpus/train/bridge-wiki.parquet (category "bridge"); training/pretokenize.py
turns it into the "bridge" stream.

Usage:  python -m data_pipeline.build_bridge
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_pipeline.build_corpus import clean_doc, split_of  # noqa: E402
from data_pipeline.sources import SOURCES  # noqa: E402

MM = os.environ.get("MM_DATA", "/home/user/mm_data")
UA = {"User-Agent": "MayekLLM-data-builder/0.1 (research; low request rate)"}
CACHE = os.path.join(MM, "cache", "bridge_api.json")


def api(host, params, cache):
    q = urllib.parse.urlencode({**params, "format": "json", "formatversion": "2"})
    url = f"https://{host}/w/api.php?{q}"
    if url in cache:
        return cache[url]
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                data = json.load(r)
            cache[url] = data
            time.sleep(0.2)
            return data
        except Exception as e:  # transient network errors
            print("api retry", attempt, type(e).__name__, flush=True)
            time.sleep(2 ** attempt)
    return {}


def main():
    src = next(s for s in SOURCES if s.name == "mniwiki_2026_12")
    arts = {}
    for title, text in src.loader():
        if not text or split_of(src.name, title) != "train":
            continue
        t = clean_doc(text)
        if len(t) >= 200:
            arts[title] = t
    print("train articles", len(arts), flush=True)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    titles = sorted(arts)
    links = {}
    for i in range(0, len(titles), 50):
        d = api("mni.wikipedia.org", {"action": "query", "prop": "langlinks", "lllang": "en", "lllimit": "max",
                                      "titles": "|".join(titles[i:i + 50])}, cache)
        for p in d.get("query", {}).get("pages", []):
            ll = p.get("langlinks")
            if ll:
                links[p["title"]] = ll[0]["title"]
    print("with English link", len(links), flush=True)
    en_titles = sorted(set(links.values()))
    extracts = {}
    for i in range(0, len(en_titles), 20):
        d = api("en.wikipedia.org", {"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1,
                                     "exlimit": 20, "redirects": 1, "titles": "|".join(en_titles[i:i + 20])}, cache)
        q = d.get("query", {})
        norm = {n["to"]: n["from"] for n in q.get("normalized", []) + q.get("redirects", [])}
        for p in q.get("pages", []):
            ex = (p.get("extract") or "").strip()
            if ex:
                extracts[norm.get(p["title"], p["title"])] = ex
                extracts[p["title"]] = ex
        if i % 400 == 0:
            json.dump(cache, open(CACHE, "w"))
    json.dump(cache, open(CACHE, "w"))
    rng = random.Random(0)
    rows = []
    for mt, et in links.items():
        en = extracts.get(et)
        mni = arts.get(mt) or arts.get(mt.replace(" ", "_"))
        if not en or not mni or len(en) < 100:
            continue
        mni, en = mni[:3000], en[:3000]
        text = f"{mni}\n\nEnglish ({et}):\n{en}" if rng.random() < 0.5 else f"English ({et}):\n{en}\n\nꯃꯤꯇꯩꯂꯣꯟ:\n{mni}"
        rows.append({"id": f"bridge-{mt}", "text": text, "source": "bridge_wiki", "category": "bridge",
                     "license": "cc-by-sa-4.0", "n_chars": len(text), "pipeline": "bridge-v1"})
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = os.path.join(MM, "corpus", "train", "bridge-wiki.parquet")
    pq.write_table(pa.Table.from_pylist(rows), out)
    print(f"bridge docs {len(rows)}, chars {sum(r['n_chars'] for r in rows):,} -> {out}")


if __name__ == "__main__":
    main()
