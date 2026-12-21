"""Read the filled-in sheet into ways.json: one entry per sentence with its English, the native speaker's
ways (Meitei Mayek), which are marked formal or rare, and the split (train / held-out / test).
  python ingest_ways.py FILLED.xlsx OUT.json
Rows marked "skip", empty rows and the grey example row are left out. For A-K, a sentence with 3+ ways keeps
its last casual way back for testing; T rows (MayekQA questions) are test-only."""
import json, re, sys
from pathlib import Path

from openpyxl import load_workbook

KEY = json.load(open(Path(__file__).resolve().parent / "sheet_key.json", encoding="utf-8"))
MAYEK = re.compile(r"[\uABC0-\uABFF]")


def marks(note: str) -> dict:
    """{way number: "formal"/"rare"} from notes like "Way 3 formal", "way 2 and 4 rare"."""
    out = {}
    for m in re.finditer(r"ways?\s*([\d,\sand&]+)\s*(?:is|are)?\s*(formal|rare|barely used|old)", note or "", re.I):
        for n in re.findall(r"\d", m.group(1)):
            out[int(n)] = "formal" if m.group(2).lower() == "formal" else "rare"
    return out


def read(path):
    ws = load_workbook(path, data_only=True)["Sentences"]
    out = []
    for row in ws.iter_rows(min_row=3, values_only=True):
        no, sec, en, *ways = row[:10]
        note = ways.pop() if len(ways) == 7 else None
        if not no or no == "Example":
            continue
        note = str(note or "").strip()
        ways = [str(w).strip() for w in ways if w and str(w).strip()]
        if "skip" in note.lower() and not ways:
            continue
        bad = [w for w in ways if not MAYEK.search(w)]
        ways = [w for w in ways if MAYEK.search(w)]
        if not ways:
            continue
        m = marks(note)
        out.append({"no": no, "section": sec, "en": en if en and not str(en).startswith("(") else note,
                    "ways": [{"text": w, "style": m.get(i, "casual")} for i, w in enumerate(ways, 1)],
                    "note": note, "not_mayek": bad, "mayekqa_id": KEY["test_key"].get(no)})
    for x in out:
        if x["no"].startswith("T"):
            x["split"] = "test"
        else:
            casual = [i for i, w in enumerate(x["ways"]) if w["style"] == "casual"]
            for i, w in enumerate(x["ways"]):
                w["split"] = "heldout" if len(x["ways"]) >= 3 and casual and i == casual[-1] else "train"
            x["split"] = "train"
    return out


if __name__ == "__main__":
    rows = read(sys.argv[1])
    json.dump(rows, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    n_ways = sum(len(x["ways"]) for x in rows)
    print(f"{len(rows)} sentences, {n_ways} ways; test {sum(x['split'] == 'test' for x in rows)};"
          f" not Mayek: {sum(len(x['not_mayek']) for x in rows)}")
