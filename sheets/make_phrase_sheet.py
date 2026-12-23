"""manipuri_phrase_check.xlsx: the stock phrases of the machine-translated chats (data_pipeline/phrases.py), each
with the ways IndicTrans2 wrote it in Mayek, how many chats use each, and an example. A native speaker's
version goes into every chat with that phrase (sheets/ingest_checks.py --phrases, then build_chat --native).
The key (where each row came from) goes to phrase_key.json. Same rows every time.
  python sheets/make_phrase_sheet.py"""
import gzip
import json
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from data_pipeline import phrases as PH  # noqa: E402
from data_pipeline.build_chat import fix_no_turns  # noqa: E402

MIN_GROUP, MIN_FORM = 5, 3   # chats: a phrase is on the sheet if 5 chats have it, a way of writing it if 3 do
WHERE = {"whole": "a sentence by itself", "opener": "starting a sentence", "line": "a line of a letter"}
RATINGS = ["good", "unnatural", "wrong", "not said in Manipuri"]

with gzip.open(HERE.parent / "data_pipeline" / "chat" / "chat_mni.jsonl.gz", "rt", encoding="utf-8") as f:
    pool = [json.loads(line) for line in f]
# the grey example row: "No, ..." as the machine wrote it, ꯅꯠꯇ꯭ꯔꯒ (or), before build_chat's fix_no gave ꯅꯠꯇꯦ (no)
no_or = PH.scan(pool, [(None, "opener", ("No",))])[0]["ꯅꯠꯇ꯭ꯔꯒ"]
NO_CHATS = len({r["id"] for r, _, _ in no_or})
NO_EN, NO_MNI = min(((s.en_text, s.mni_text) for _, _, s in no_or), key=lambda t: (abs(len(t[0]) - 55), t))
fix_no_turns(pool)
found = PH.scan(pool)


def shown_en(where, sites):
    """The English as it was written, most common first: "Sure!", "Sure, ...", "Sincerely,"."""
    counts = {}
    for _, _, s in sites:
        t = s.en_text.strip() if where == "whole" else s.en + (", ..." if where == "opener" else ",")
        counts[t] = counts.get(t, 0) + 1
    return " / ".join(sorted(counts, key=lambda t: (-counts[t], t))[:2])


def example(sites):
    """One place the phrase is used: its line (the sentence, for a sentence opener), about 100 characters."""
    best = None
    for r, k, s in sites:
        en = r["messages"][k]["content"].split("\n")[s.line].strip()
        mn = r["mni"][k]["content"].split("\n")[s.line].strip()
        if s.where == "opener":
            en, mn = s.en_text, s.mni_text
        elif s.where == "line":
            lines = r["messages"][k]["content"].split("\n"), r["mni"][k]["content"].split("\n")
            en, mn = ("\n".join(x[max(0, s.line - 1):s.line + 2]).strip() for x in lines)
        score = (len(en) > 220, abs(len(en) - 100))
        if best is None or score < best[0]:
            best = (score, en, mn)
    return best[1], best[2]


rows = {PH.CASUAL: [], PH.LINKING: []}
for gi, (tab, where, ens) in enumerate(PH.GROUPS):
    forms = found.get(gi, {})
    chats = {r["id"] for v in forms.values() for r, _, _ in v}
    if len(chats) < MIN_GROUP:
        continue
    by_chats = sorted(forms.items(), key=lambda kv: (-len({r["id"] for r, _, _ in kv[1]}), kv[0]))
    for mni, sites in by_chats:
        n = len({r["id"] for r, _, _ in sites})
        if n < MIN_FORM:
            continue
        ex_en, ex_mn = example(sites)
        rows[tab].append({"group": gi, "where": where, "en": sorted({s.en for _, _, s in sites}, key=ens.index),
                          "shown": shown_en(where, sites), "mni": mni, "chats": n, "ex_en": ex_en, "ex_mni": ex_mn,
                          "ids": sorted({r["id"] for r, _, _ in sites})})
for tab, prefix in ((PH.CASUAL, "C"), (PH.LINKING, "L")):
    for i, x in enumerate(rows[tab], 1):
        x["no"] = f"{prefix}{i:03d}"
touched = {i for xs in rows.values() for x in xs for i in x["ids"]}

F = "Arial"
thin = Side(style="thin", color="BFBFBF")
box = Border(left=thin, right=thin, top=thin, bottom=thin)
wrap = Alignment(wrap_text=True, vertical="top")
wb = Workbook()
ws = wb.active
ws.title = "Read me"
n_casual, n_linking = len(rows[PH.CASUAL]), len(rows[PH.LINKING])
for r, (t, bold) in enumerate([
        ("Phrase check: stock phrases in the translated chats", True), ("", False),
        ("The chat data was machine-translated from English one line at a time, and the machine writes a stock "
         "phrase the same way every time, so one bad choice repeats in many chats: \"You're welcome!\" became "
         "ꯅꯍꯥꯛꯄꯨ ꯍꯌꯦꯡ! (you, tomorrow!) and \"Of course, ...\" opens with ꯑꯗꯨꯝ ꯑꯣꯏꯅꯃꯛ (however). Each row is one "
         "phrase and one way the machine wrote it, with the number of chats that use it. Your version goes into "
         f"every one of them: {len(touched):,} of the {len(pool):,} chats have a phrase from this sheet.", False),
        ("", False),
        ("Some of these are English habits that Manipuri does not have (good morning, a letter's \"Sincerely,\"). "
         "For those pick \"not said in Manipuri\" and write in \"Your version\" what a Manipuri speaker would say "
         "in that place; leave it empty if they would say nothing, and the phrase is left out of those chats.", False),
        ("", False),
        ("How to fill it in", True),
        ("• Read the Manipuri, and the example to see where it is used. Pick in \"How is it?\": good / unnatural / "
         "wrong / not said in Manipuri.", False),
        ("• For unnatural or wrong, write how you would say it in \"Your version\". When the same English has "
         "several rows, writing your version once is enough: rows you mark wrong without a version take it.", False),
        ("• If there is another good way to say it, add it in \"Another way\": the two are used in turn.", False),
        (f"• Tab \"{PH.CASUAL}\" first ({n_casual} rows, about half an hour). Tab \"{PH.LINKING}\" ({n_linking} "
         "rows) has words like however and for example, most of them probably fine: about 15 minutes.", False),
        ("", False),
        ("What happens to your answers: your versions replace the machine's in the 4B's training data.", False)], 1):
    c = ws.cell(row=r, column=1, value=t)
    c.font = Font(name=F, size=14 if r == 1 else 11, bold=bold)
    c.alignment = wrap
ws.column_dimensions["A"].width = 120

HDR = ["No.", "Where", "English (meaning)", "Manipuri (as trained)", "Chats", "Example: English",
       "Example: Manipuri (as trained)", "How is it?", "Your version", "Another way", "Note"]
EXAMPLE = ["Example", "starting a sentence", "No, ...", "ꯅꯠꯇ꯭ꯔꯒ", NO_CHATS, NO_EN, NO_MNI, "wrong", "ꯅꯠꯇꯦ", None,
           "ꯅꯠꯇ꯭ꯔꯒ means \"or\""]
for tab in (PH.CASUAL, PH.LINKING):
    ws = wb.create_sheet(tab)
    for j, h in enumerate(HDR, 1):
        c = ws.cell(row=1, column=j, value=h)
        c.font = Font(name=F, bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1F3864")
        c.alignment, c.border = wrap, box
    for j, v in enumerate(EXAMPLE, 1):
        c = ws.cell(row=2, column=j, value=v)
        c.font = Font(name=F, italic=True, color="595959", size=12)
        c.fill = PatternFill("solid", fgColor="E7E6E6")
        c.alignment, c.border = wrap, box
    for i, x in enumerate(rows[tab], 3):
        vals = [x["no"], WHERE[x["where"]], x["shown"], x["mni"], x["chats"], x["ex_en"], x["ex_mni"],
                None, None, None, None]
        for j, v in enumerate(vals, 1):
            c = ws.cell(row=i, column=j, value=v)
            c.font = Font(name=F, size=12)
            c.alignment, c.border = wrap, box
            if j >= 8:
                c.fill = PatternFill("solid", fgColor="FFF7CC")
    for k, w in enumerate([8, 14, 26, 30, 7, 40, 44, 14, 30, 26, 22]):
        ws.column_dimensions[chr(65 + k)].width = w
    ws.freeze_panes = "A3"
    dv = DataValidation(type="list", formula1='"' + ",".join(RATINGS) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"H3:H{len(rows[tab]) + 2}")
wb.save(HERE / "manipuri_phrase_check.xlsx")
json.dump([{k: x[k] for k in ("no", "group", "where", "en", "mni", "chats")} | {"tab": tab}
           for tab in rows for x in rows[tab]],
          open(HERE / "phrase_key.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"{n_casual} casual and {n_linking} linking rows; {len(touched)} of {len(pool)} chats have one")
