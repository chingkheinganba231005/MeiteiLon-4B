"""Two native-speaker check sheets for the 4B data:
  manipuri_spelling_check.xlsx  80 sentences of machine-transliterated text (Bengali script -> Meitei Mayek),
                                46% of the pretraining data, plus spelling-convention questions
  manipuri_chat_check.xlsx      50 machine-translated chat questions and answers (IndicTrans2), the SFT chat data
Keys (where each row came from) go to check_key.json.
  python sheets/make_check_sheets.py TRANSLIT_DIR
TRANSLIT_DIR holds the corpus/test translit-*.parquet files of the mayek-llm-data dataset; BPCC is read from
$MM_DATA/parallel/bpcc_train.jsonl."""
import collections, gzip, json, os, random, re, sys
from pathlib import Path
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from data_pipeline.build_chat import _pool_messages, pool_ok  # noqa: E402

W = str(HERE) + "/"
DL = sys.argv[1].rstrip("/") + "/"
BPCC = os.path.join(os.environ.get("MM_DATA", "/home/user/mm_data"), "parallel", "bpcc_train.jsonl")
rng = random.Random(7)
F = "Arial"
thin = Side(style="thin", color="BFBFBF")
box = Border(left=thin, right=thin, top=thin, bottom=thin)
yellow = PatternFill("solid", fgColor="FFF7CC")
head = PatternFill("solid", fgColor="1F3864")
grey = PatternFill("solid", fgColor="E7E6E6")
wrap = Alignment(wrap_text=True, vertical="top")
MAYEK = re.compile(r"[\uABC0-\uABFF]")


def readme(wb, lines):
    ws = wb.active
    ws.title = "Read me"
    for r, (t, bold) in enumerate(lines, 1):
        c = ws.cell(row=r, column=1, value=t)
        c.font = Font(name=F, size=14 if r == 1 else 11, bold=bold)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 120


def table(ws, hdr, widths, rows, fill_cols, example=None):
    for j, h in enumerate(hdr, 1):
        c = ws.cell(row=1, column=j, value=h)
        c.font = Font(name=F, bold=True, color="FFFFFF")
        c.fill = head
        c.alignment = wrap
        c.border = box
    start = 2
    if example:
        for j, v in enumerate(example, 1):
            c = ws.cell(row=2, column=j, value=v)
            c.font = Font(name=F, italic=True, color="595959", size=12)
            c.fill = grey
            c.alignment = wrap
            c.border = box
        start = 3
    for i, row in enumerate(rows, start):
        for j, v in enumerate(row, 1):
            c = ws.cell(row=i, column=j, value=v)
            c.font = Font(name=F, size=12)
            c.alignment = wrap
            c.border = box
            if j in fill_cols:
                c.fill = yellow
    for k, w in enumerate(widths):
        ws.column_dimensions[chr(65 + k)].width = w
    ws.freeze_panes = ws.cell(row=start, column=1)
    return start, start + len(rows) - 1


def dropdown(ws, col, first, last, options):
    dv = DataValidation(type="list", formula1='"' + ",".join(options) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"{col}{first}:{col}{last}")


# ------------------------------------------------------------------ spelling check (transliterated text)
def sentences(text):
    for s in re.split(r"(?<=[꯫?!])\s+|\n+", text):
        s = s.strip()
        if 40 <= len(s) <= 200 and len(MAYEK.findall(s)) >= 0.8 * len(re.sub(r"[\s\d꯰-꯹.,:;()\-/'\"?!꯫]", "", s) or "x"):
            yield s


quota = {"translit-mwirelabs": 44, "translit-joyson117_mono": 24, "translit-joyson117_pib": 8, "translit-sangraha_verified": 4}
spell, key_spell = [], []
for f, n in quota.items():
    d = pd.read_parquet(DL + f + ".parquet")
    pool = [(s, i) for i, t in zip(d.id, d.text) for s in sentences(t)]
    rng.shuffle(pool)
    seen = set()
    for s, i in pool:
        if s in seen:
            continue
        seen.add(s)
        spell.append(s)
        key_spell.append({"source": f, "id": i})
        if len(seen) == n:
            break
order = list(range(len(spell)))
rng.shuffle(order)
spell = [spell[i] for i in order]
key_spell = [key_spell[i] for i in order]

# convention questions: words the transliterated text writes with a final ꯥ where human Mayek (BPCC) mostly drops it
bp = collections.Counter()
for l in open(BPCC, encoding="utf-8"):
    bp.update(re.findall(r"[\uABC0-\uABED]+", json.loads(l)["mni"]))
tl = collections.Counter()
for f in quota:
    for t in pd.read_parquet(DL + f + ".parquet").text:
        tl.update(re.findall(r"[\uABC0-\uABED]+", t))
pairs = []
for w, n in tl.most_common(4000):
    if w.endswith("ꯥ") and len(w) >= 3 and bp[w[:-1]] >= 20 and bp[w[:-1]] >= 5 * max(1, bp[w]) and tl[w] >= 3 * max(1, tl[w[:-1]]):
        pairs.append((w, w[:-1]))
pairs = pairs[:16]

wb = Workbook()
readme(wb, [
    ("Spelling check: machine-transliterated Manipuri", True),
    ("", False),
    ("Almost half of what the next model reads while it learns Manipuri was written in Bengali script and turned into Meitei Mayek by a program. "
     "If the program makes the same mistake again and again, the model learns that mistake. You are the only one who can tell.", False),
    ("", False),
    ("Sheet \"Sentences\" (80 rows, about an hour)", True),
    ("• Read each sentence. In \"How is it?\" pick: good / small mistakes / many mistakes / not Manipuri.", False),
    ("• For small or many mistakes: write the sentence the way it should be spelt in \"Corrected\". Copying the sentence and fixing only the wrong words is fine.", False),
    ("• Spelling only. Do not change the words or the style; names and English loanwords spelt in a way people accept are fine.", False),
    ("• The text is news and government writing, so the sentences are formal. That is expected.", False),
    ("• Ignore a final ꯥ on endings such as ꯗꯥ, ꯕꯥ, ꯒꯥ (ꯑꯁꯤꯗꯥ, ꯑꯣꯏꯕꯥ). The program writes it on almost every such word, and the second sheet asks about it "
     "separately. Mark only the other mistakes.", False),
    ("", False),
    ("Sheet \"Spelling questions\" (16 rows, 5 minutes)", True),
    ("• Each row is one word written two ways: with a final ꯥ (as the program writes it) and without. Pick which you would write, "
     "or \"both are fine\".", False),
    ("• Why it matters: about 1 word in 6 of the transliterated text ends this way, and the chat data, the translations and the model's own "
     "answers all write it without the ꯥ. If you write it without, I change the transliterated text to match before the 4B is trained.", False),
    ("", False),
    ("What happens to your answers: the mistakes you mark show which rules of the program are wrong. I fix the rules and transliterate all of the "
     "text again before the 4B is trained. Nothing you write is used as training text directly.", False),
])
ws = wb.create_sheet("Sentences")
ex = ["Example", "ꯑꯩꯍꯥꯛꯅ ꯌꯨꯝꯗ ꯆꯠꯂꯤ꯫", "small mistakes", "ꯑꯩꯍꯥꯛ ꯌꯨꯝꯗ ꯆꯠꯂꯤ꯫", "ꯑꯩꯍꯥꯛꯅ → ꯑꯩꯍꯥꯛ"]
first, last = table(ws, ["No.", "Sentence (written by the program)", "How is it?", "Corrected (only if there are mistakes)", "Note"],
                    [8, 60, 18, 60, 30], [[f"S{i:02d}", s, None, None, None] for i, s in enumerate(spell, 1)], {3, 4, 5}, ex)
dropdown(ws, "C", first, last, ["good", "small mistakes", "many mistakes", "not Manipuri"])
ws2 = wb.create_sheet("Spelling questions")
f2, l2 = table(ws2, ["No.", "Written with ꯥ", "Written without ꯥ", "Which do you write?", "Note"], [8, 26, 26, 22, 40],
               [[f"W{i:02d}", a, b, None, None] for i, (a, b) in enumerate(pairs, 1)], {4, 5})
dropdown(ws2, "D", f2, l2, ["with ꯥ", "without ꯥ", "both are fine"])
wb.save(W + "manipuri_spelling_check.xlsx")

# ------------------------------------------------------------------ chat check (machine-translated SFT chats)
items = [json.loads(l) for l in open(REPO / "bench" / "mayekqa.jsonl", encoding="utf-8")]
held = {x.get("q_en", "").lower() for x in items}
pool = [json.loads(l) for l in gzip.open(REPO / "data_pipeline" / "chat" / "chat_mni.jsonl.gz", "rt", encoding="utf-8")]
cand = []
for r in pool:
    if not pool_ok(r) or len(r["messages"]) != 2 or r["messages"][0]["content"].lower() in held:
        continue
    (qe, ae), (qm, am) = [x["content"] for x in r["messages"]], [x["content"] for x in _pool_messages(r)]
    if 15 <= len(qm) <= 120 and 20 <= len(am) <= 280 and "\n" not in qe + ae:
        cand.append((r["id"], qe, ae, qm, am))
chat = rng.sample(cand, 50)
wb = Workbook()
readme(wb, [
    ("Chat check: machine-translated questions and answers", True),
    ("", False),
    ("Most of the conversations the chat model learns from were written in English and translated into Meitei Mayek by a translation program "
     "(IndicTrans2). If the translations sound unnatural, the model learns to talk unnaturally. This sheet tells me how good they are.", False),
    ("", False),
    ("How to fill it in (50 rows, about an hour)", True),
    ("• The English question and answer are there only so you know what was meant.", False),
    ("• Rate the Manipuri question and the Manipuri answer: natural / understandable but unnatural / wrong meaning / broken.", False),
    ("• If it is not natural, write how a Manipuri speaker would say it, casually, in the \"Your version\" column. Keep the same meaning.", False),
    ("• Skip rows you do not want to do. Every rated row helps.", False),
    ("", False),
    ("What happens to your answers: the ratings decide whether the 4B learns from these translations as they are, from fewer of them, or "
     "from a better source. Your rewritten versions become training examples, and some are kept back to test the model.", False),
])
ws = wb.create_sheet("Chats")
first, last = table(ws, ["No.", "English question", "English answer", "Manipuri question (machine)", "Question rating",
                         "Your version of the question", "Manipuri answer (machine)", "Answer rating", "Your version of the answer", "Note"],
                    [7, 30, 36, 34, 18, 34, 44, 18, 44, 22],
                    [[f"C{i:02d}", qe, ae, qm, None, None, am, None, None, None] for i, (_, qe, ae, qm, am) in enumerate(chat, 1)],
                    {5, 6, 8, 9, 10})
opts = ["natural", "understandable but unnatural", "wrong meaning", "broken"]
dropdown(ws, "E", first, last, opts)
dropdown(ws, "H", first, last, opts)
wb.save(W + "manipuri_chat_check.xlsx")
json.dump({"spelling": [{"no": f"S{i:02d}", **k, "text": s} for i, (k, s) in enumerate(zip(key_spell, spell), 1)],
           "spelling_questions": [{"no": f"W{i:02d}", "with": a, "without": b, "translit_count": tl[a], "bpcc_with": bp[a], "bpcc_without": bp[b]}
                                  for i, (a, b) in enumerate(pairs, 1)],
           "chat": [{"no": f"C{i:02d}", "pool_id": c[0]} for i, c in enumerate(chat, 1)]},
          open(W + "check_key.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(len(spell), "sentences;", len(pairs), "spelling questions;", len(chat), "chats")
for a, b in pairs:
    print(a, tl[a], "|", b, tl[b], "| bpcc", bp[a], bp[b])
