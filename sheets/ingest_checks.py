"""Read the filled-in check sheets into one JSON file the data builders can use.
  python sheets/ingest_checks.py OUT.json [--seed FILE] [--chat FILE] [--spelling FILE] [--phrases FILE]

seed      manipuri_seed_check.xlsx: for each trained row, the rating, the native speaker's version and another
          way. "replace" maps the trained Mayek text to the text to train on instead (their version if given,
          else nothing for a row marked wrong, which then drops out); "extra" lists other ways to add as rows.
chat      manipuri_chat_check.xlsx: ratings and versions for 50 machine-translated chats, with each row's
          pool_id so the chat pool can be fixed and the share of broken translations estimated.
spelling  manipuri_spelling_check.xlsx: sentence ratings and corrections, plus the answers to the final-ꯥ
          questions (W01-W16), summed into a ruling for the transliterator.
phrases   manipuri_phrase_check.xlsx: stock phrases of the translated chats; "fixes" says, for each way the
          machine wrote a phrase, what goes in its place in every chat (data_pipeline/phrases.py).
The grey example rows are skipped. Text that is not Meitei Mayek in a Mayek column is listed under
"not_mayek" and not used."""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from data_pipeline.phrases import fixes_from_checks  # noqa: E402

MAYEK = re.compile(r"[\uABC0-\uABFF]")


def cell(v) -> str:
    return str(v).strip() if v is not None else ""


def mayek(v, bad: list) -> str:
    s = cell(v)
    if s and not MAYEK.search(s):
        bad.append(s)
        return ""
    return s


def rows(path, sheet):
    ws = load_workbook(path, data_only=True)[sheet]
    for r in ws.iter_rows(min_row=2, values_only=True):
        no = cell(r[0])
        if no and no != "Example" and no != "No.":
            yield no, r


def seed(path):
    key = {x["no"]: x for x in json.load(open(HERE / "seed_key.json", encoding="utf-8"))}
    out, bad = [], []
    for no, r in rows(path, "Rows"):
        k = key.get(no)
        if not k:
            continue
        rating = cell(r[5]).lower()
        mine, other = mayek(r[6], bad), mayek(r[7], bad)
        if not (rating or mine or other):
            continue
        out.append({"no": no, "part": k["part"], "kind": k["kind"], "en": k["en"], "trained": k["mni"], "rating": rating or None,
                    "native": mine or None, "another": other or None, "note": cell(r[8]) or None})
    replace, extra = {}, []
    for x in out:
        if x["native"] and x["native"] != x["trained"]:
            replace[x["trained"]] = x["native"]
        elif x["rating"] == "wrong":
            replace[x["trained"]] = None
        if x["another"]:
            extra.append({"en": x["en"].replace("  (another way to ask)", ""), "kind": x["kind"],
                          "part": x["part"], "mni": x["another"], "no": x["no"]})
    return {"rows": out, "replace": replace, "extra": extra, "not_mayek": bad,
            "ratings": dict(Counter(x["rating"] or "unrated" for x in out))}


def chat(path):
    key = {x["no"]: x["pool_id"] for x in json.load(open(HERE / "check_key.json", encoding="utf-8"))["chat"]}
    out, bad = [], []
    for no, r in rows(path, "Chats"):
        if no not in key:
            continue
        qr, ar = cell(r[4]).lower(), cell(r[7]).lower()
        q, a = mayek(r[5], bad), mayek(r[8], bad)
        if not (qr or ar or q or a):
            continue
        out.append({"no": no, "pool_id": key[no], "q_rating": qr or None, "q_native": q or None,
                    "a_rating": ar or None, "a_native": a or None, "note": cell(r[9]) or None})
    return {"rows": out, "not_mayek": bad,
            "q_ratings": dict(Counter(x["q_rating"] or "unrated" for x in out)),
            "a_ratings": dict(Counter(x["a_rating"] or "unrated" for x in out))}


def spelling(path):
    ck = json.load(open(HERE / "check_key.json", encoding="utf-8"))
    skey = {x["no"]: x for x in ck["spelling"]}
    wkey = {x["no"]: x for x in ck["spelling_questions"]}
    sents, words, bad = [], [], []
    for no, r in rows(path, "Sentences"):
        if no not in skey:
            continue
        rating, fixed = cell(r[2]).lower(), mayek(r[3], bad)
        if rating or fixed:
            sents.append({"no": no, "source": skey[no]["source"], "id": skey[no]["id"], "text": skey[no]["text"],
                          "rating": rating or None, "corrected": fixed or None, "note": cell(r[4]) or None})
    for no, r in rows(path, "Spelling questions"):
        if no not in wkey:
            continue
        pick = cell(r[3]).lower()
        if pick:
            words.append({**wkey[no], "pick": pick, "note": cell(r[4]) or None})
    picks = Counter(w["pick"] for w in words)
    # The transliterator keeps the final ꯥ after ꯗ, ꯕ, ꯒ; the hand-typed sources drop it. Only a clear
    # majority for "without" (with "both are fine" not counted against it) says to drop it.
    ruling = None
    if words:
        ruling = ("drop final ꯥ" if picks["without ꯥ"] > picks["with ꯥ"]
                  else "keep final ꯥ" if picks["with ꯥ"] > picks["without ꯥ"] else "either")
    by_source = {}
    for s in sents:
        by_source.setdefault(s["source"], Counter())[s["rating"] or "unrated"] += 1
    return {"sentences": sents, "words": words, "not_mayek": bad, "final_aa": ruling, "picks": dict(picks),
            "ratings_by_source": {k: dict(v) for k, v in by_source.items()}}


def phrases(path):
    key = {x["no"]: x for x in json.load(open(HERE / "phrase_key.json", encoding="utf-8"))}
    out, bad = [], []
    wb = load_workbook(path, data_only=True)
    for tab in sorted({x["tab"] for x in key.values()}):
        if tab not in wb.sheetnames:
            continue
        for r in wb[tab].iter_rows(min_row=2, values_only=True):
            k = key.get(cell(r[0]))
            if not k:
                continue
            rating = cell(r[7]).lower()
            mine, other = mayek(r[8], bad), mayek(r[9], bad)
            if not (rating or mine or other):
                continue
            out.append({**{f: k[f] for f in ("no", "group", "where", "en", "mni", "chats")}, "rating": rating or None,
                        "native": mine or None, "another": other or None, "note": cell(r[10]) or None})
    return {"rows": out, "fixes": fixes_from_checks(out), "not_mayek": bad,
            "ratings": dict(Counter(x["rating"] or "unrated" for x in out))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seed")
    ap.add_argument("--chat")
    ap.add_argument("--spelling")
    ap.add_argument("--phrases")
    a = ap.parse_args()
    res = {}
    if a.seed:
        res["seed"] = seed(a.seed)
        s = res["seed"]
        print(f"seed: {len(s['rows'])} rows filled {s['ratings']}; {len(s['replace'])} to replace,"
              f" {len(s['extra'])} extra ways")
    if a.chat:
        res["chat"] = chat(a.chat)
        c = res["chat"]
        print(f"chat: {len(c['rows'])} rows; questions {c['q_ratings']}; answers {c['a_ratings']}")
    if a.spelling:
        res["spelling"] = spelling(a.spelling)
        s = res["spelling"]
        print(f"spelling: {len(s['sentences'])} sentences, {len(s['words'])} words {s['picks']};"
              f" final ꯥ: {s['final_aa']}")
    if a.phrases:
        res["phrases"] = phrases(a.phrases)
        p = res["phrases"]
        print(f"phrases: {len(p['rows'])} rows filled {p['ratings']}; {len(p['fixes'])} fixes,"
              f" {sum(not f['to'] for f in p['fixes'])} of them leaving the phrase out")
    for k, v in res.items():
        if v["not_mayek"]:
            print(f"{k}: {len(v['not_mayek'])} entries not in Meitei Mayek, left out")
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
