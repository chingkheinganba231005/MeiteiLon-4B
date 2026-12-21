"""manipuri_seed_check.xlsx: the hand-picked chat rows the model learns about itself from (who it is, who made
it, what it cannot do, small talk, short dialogues), as they go into training. They are repeated in every SFT
mixture, so the model learns them word for word, mistakes included. Most were machine-translated
(IndicTrans2); the native question forms and a few answers were written here.
  python sheets/make_seed_sheet.py"""
import json
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from data_pipeline import chat_seed as CS  # noqa: E402

it2 = json.load(open(HERE.parent / "data_pipeline" / "chat" / "seed_it2.json", encoding="utf-8"))


def mni(s):
    return CS.OVERRIDES.get(s) or CS.fix_mni(it2[s])


PART = {"identity": "About the assistant", "who_am_i": "About the user", "limits": "What it cannot do",
        "smalltalk": "Small talk"}
rows, seen = [], set()


def add(part, kind, en, mm, source):
    if mm not in seen:
        seen.add(mm)
        rows.append((part, kind, en, mm, source))


for name, groups in CS.SETS:
    if name not in PART:
        continue
    for qs, ans in groups:
        for q in qs:
            add(PART[name], "question", q, mni(q), "written here" if q in CS.OVERRIDES else "machine-translated")
        for n in CS.NATIVE_Q.get(qs[0], []):
            add(PART[name], "question", qs[0] + "  (another way to ask)", n, "written here")
        for a in ans:
            add(PART[name], "answer", a, mni(a), "written here" if a in CS.OVERRIDES else "machine-translated")
for d in CS.DIALOGS:
    for u, a in d:
        for kind, t in (("user says", u), ("answer", a)):
            t = t.replace("{NAME}", CS.DIALOG_NAME).replace("{PLACE}", CS.DIALOG_PLACE)
            add("Short dialogue", kind, t, mni(t), "written here" if t in CS.OVERRIDES else "machine-translated")

F = "Arial"
thin = Side(style="thin", color="BFBFBF")
box = Border(left=thin, right=thin, top=thin, bottom=thin)
wrap = Alignment(wrap_text=True, vertical="top")
wb = Workbook()
ws = wb.active
ws.title = "Read me"
for r, (t, bold) in enumerate([
        ("Chat check: what the model says about itself", True), ("", False),
        ("These are the rows the model learns who it is from, what it cannot do, and how to make small talk. "
         "Every training run repeats them, so the model learns them word for word, mistakes included "
         "(ꯅꯪꯅꯤ ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ was one of them). Most were machine-translated from the English.", False), ("", False),
        ("How to fill it in (about an hour)", True),
        ("• Read the Manipuri. Pick in \"How is it?\": good / unnatural / wrong.", False),
        ("• For unnatural or wrong, write how you would say it in \"Your version\", casually, with the same meaning.", False),
        ("• If you would also say it another way, add it in \"Another way\": the model learns every way you give.", False),
        ("• The English is there only to show what was meant.", False), ("", False),
        ("What happens to your answers: your versions replace the machine translations in the 4B's training data.", False)], 1):
    c = ws.cell(row=r, column=1, value=t)
    c.font = Font(name=F, size=14 if r == 1 else 11, bold=bold)
    c.alignment = wrap
ws.column_dimensions["A"].width = 120

ws = wb.create_sheet("Rows")
hdr = ["No.", "Part", "Kind", "English (meaning)", "Manipuri (as trained)", "How is it?", "Your version", "Another way", "Note"]
for j, h in enumerate(hdr, 1):
    c = ws.cell(row=1, column=j, value=h)
    c.font = Font(name=F, bold=True, color="FFFFFF")
    c.fill = PatternFill("solid", fgColor="1F3864")
    c.alignment, c.border = wrap, box
ex = ["Example", "About the assistant", "question", "What is your name?", "ꯅꯪꯅꯤ ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ?", "wrong",
      "ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ?", "ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯩ ꯀꯧꯒꯦ?", "ꯅꯪꯅꯤ is wrong here"]
for j, v in enumerate(ex, 1):
    c = ws.cell(row=2, column=j, value=v)
    c.font = Font(name=F, italic=True, color="595959", size=12)
    c.fill = PatternFill("solid", fgColor="E7E6E6")
    c.alignment, c.border = wrap, box
for i, (part, kind, en, mm, _) in enumerate(rows, 1):
    for j, v in enumerate([f"R{i:03d}", part, kind, en, mm, None, None, None, None], 1):
        c = ws.cell(row=i + 2, column=j, value=v)
        c.font = Font(name=F, size=12)
        c.alignment, c.border = wrap, box
        if j >= 6:
            c.fill = PatternFill("solid", fgColor="FFF7CC")
for k, w in enumerate([8, 18, 11, 40, 50, 14, 50, 40, 24]):
    ws.column_dimensions[chr(65 + k)].width = w
ws.freeze_panes = "A3"
dv = DataValidation(type="list", formula1='"good,unnatural,wrong"', allow_blank=True)
ws.add_data_validation(dv)
dv.add(f"F3:F{len(rows) + 2}")
wb.save(HERE / "manipuri_seed_check.xlsx")
json.dump([{"no": f"R{i:03d}", "part": p, "kind": k, "en": e, "mni": m, "source": s} for i, (p, k, e, m, s) in enumerate(rows, 1)],
          open(HERE / "seed_key.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(len(rows), "rows;", sum(r[4] == "written here" for r in rows), "written here")
