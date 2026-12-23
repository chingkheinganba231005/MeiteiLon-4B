"""Read the filled-in sentence sheet into ways.json: one entry per sentence with its English, the native
speaker's ways (Meitei Mayek), which are marked formal or rare, and the split (train / held-out / test).
  python sheets/ingest_ways.py FILLED.xlsx OUT.json
Rows marked "skip" with no ways, empty rows and the grey example row are left out. For A-K, a sentence with
3+ ways keeps its last casual way back for testing, passing over forms the seed already trains on
(data_pipeline/chat_seed.py); T rows (MayekQA questions) are test-only. Ways are normalized as all Mayek
text is (NFC, no zero-width characters). data_pipeline/ways.py turns the file into training rows and test
items."""
import json
import re
import sys
from pathlib import Path

from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from data_pipeline.ways import form, seed_forms  # noqa: E402
from mayek import script as S  # noqa: E402

KEY = json.load(open(HERE / "sheet_key.json", encoding="utf-8"))
MAYEK = re.compile(r"[\uABC0-\uABFF]")
MARK = re.compile(r"ways?\s*([\d,\sand&]+)\s*(?:is|are)?\s*(formal|rare|barely used|old)", re.I)


def marks(note: str) -> dict:
    """{way number: "formal"/"rare"} from notes like "Way 3 formal", "way 2 and 4 rare"."""
    out = {}
    for m in MARK.finditer(note or ""):
        for n in re.findall(r"\d", m.group(1)):
            out[int(n)] = "formal" if m.group(2).lower() == "formal" else "rare"
    return out


def read(path, known=frozenset()):
    ws = load_workbook(path, data_only=True)["Sentences"]
    out = []
    for row in ws.iter_rows(min_row=3, values_only=True):
        row = list(row[:10]) + [None] * (10 - len(row[:10]))
        no, sec, en, cells, note = row[0], row[1], row[2], row[3:9], row[9]
        if not no or no == "Example":
            continue
        note = str(note or "").strip()
        cells = [(i, S.normalize(str(w))) for i, w in enumerate(cells, 1) if w is not None and str(w).strip()]
        if "skip" in note.lower() and not cells:
            continue
        bad = [w for _, w in cells if not MAYEK.search(w)]
        cells = [(i, w) for i, w in cells if MAYEK.search(w)]
        if not cells:
            continue
        m = marks(note)   # by column: "Way 3" is the third Way column even if Way 2 is empty
        meaning = en if en and not str(en).startswith("(") else MARK.sub("", note).strip(" ,;.-")
        out.append({"no": no, "section": sec, "en": meaning,
                    "ways": [{"text": w, "style": m.get(i, "casual")} for i, w in cells],
                    "note": note, "not_mayek": bad, "mayekqa_id": KEY["test_key"].get(no)})
    for x in out:
        if x["no"].startswith("T"):
            x["split"] = "test"
            for w in x["ways"]:
                w["split"] = "test"
            continue
        x["split"] = "train"
        casual = [i for i, w in enumerate(x["ways"]) if w["style"] == "casual" and form(w["text"]) not in known]
        for i, w in enumerate(x["ways"]):
            w["split"] = "heldout" if len(x["ways"]) >= 3 and casual and i == casual[-1] else "train"
    return out


if __name__ == "__main__":
    rows = read(sys.argv[1], seed_forms())
    json.dump(rows, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    n_ways = sum(len(x["ways"]) for x in rows)
    held = sum(w["split"] == "heldout" for x in rows for w in x["ways"])
    print(f"{len(rows)} sentences, {n_ways} ways; held out {held}; test {sum(x['split'] == 'test' for x in rows)};"
          f" not Mayek: {sum(len(x['not_mayek']) for x in rows)}")
