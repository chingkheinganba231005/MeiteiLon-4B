import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

SECTIONS = {
 "A": ("Question words: who, what, where, when, why, how, which", ["Who is that man?", "Who told you?", "Whose bag is this?",
       "What is this?", "What are you eating?", "What did he say?", "What should I do now?", "Where is my phone?",
       "Where are you going?", "Where did you buy this?", "Where are you from?", "When will you come?", "When did you arrive?",
       "When does the shop open?", "Why are you late?", "Why didn't you call me?", "Why is the baby crying?",
       "How did you come here?", "How do you make this?", "How much does this cost?", "How many brothers and sisters do you have?",
       "How long will it take?", "Which one do you like?", "Which way should I go?"]),
 "B": ("Yes/no questions and checking", ["Have you eaten?", "Are you at home?", "Is he your brother?", "Did you sleep well?",
       "Will you come tomorrow?", "Can you hear me?", "Do you know him?", "Is it true?", "It's hot today, isn't it?",
       "You're coming too, right?", "Is the food ready?", "Did it rain yesterday?"]),
 "C": ("Talking to the assistant", ["What is your name?", "Who are you?", "Who made you?", "What can you do?",
       "Are you a person or a machine?", "Can you speak Manipuri?", "Can you help me?", "Do you remember what I said?",
       "Are you ChatGPT?", "Who am I?"]),
 "D": ("Time and tense", ["I am eating now.", "I ate rice.", "I will go tomorrow.", "I have already finished.",
       "I go to school every day.", "He was sleeping when I came.", "We were playing football.", "She has gone to the market.",
       "I am going to cook.", "It will rain in the evening.", "I used to live in Imphal.", "I haven't eaten yet.",
       "He came back yesterday.", "They are still working."]),
 "E": ("Saying no", ["I don't know.", "I didn't go.", "Don't go there.", "It is not here.", "I can't come today.",
       "He doesn't eat meat.", "There is no water.", "I don't want it.", "Nobody came.", "That's not what I meant."]),
 "F": ("Asking someone to do something", ["Tell me.", "Please tell me.", "Can you tell me about Manipur?", "Tell me a story.",
       "Give me some water.", "Come here.", "Let's go.", "Wait a minute.", "Explain this to me.", "Write a short poem about rain.",
       "Translate this into English.", "Say it again.", "Speak slowly.", "Help me write a letter.", "Let me think.", "Don't forget."]),
 "G": ("Can, want, need, should, must", ["I can swim.", "Can you cook?", "I want to eat fish.", "What do you want?", "I need money.",
       "You should rest.", "I have to go now.", "May I ask you something?", "You don't have to come.",
       "I would like to learn English.", "I couldn't sleep last night.", "You must study hard."]),
 "H": ("Joining ideas: if, because, but, so, comparing", ["If it rains, I won't go.", "If you are free, come to my house.",
       "I didn't go because I was sick.", "I am tired but I have to work.", "It was late, so I went home.",
       "This is bigger than that.", "Who is the tallest in your family?", "He runs faster than me.",
       "I like tea more than coffee.", "The boy who came yesterday is my cousin.", "I think he is right.",
       "He said he would come.", "When I was young, I lived in a village.", "After eating, we went out."]),
 "I": ("Feelings and everyday talk", ["I'm hungry.", "I'm tired.", "I'm bored.", "I'm feeling sad today.", "I'm very happy today.",
       "Are you angry with me?", "What happened?", "Don't worry.", "I miss you.", "Thank you.", "I'm sorry.", "It's very cold today."]),
 "J": ("Follow-ups in a conversation", ["Why?", "Are you sure?", "What do you mean?", "Then what happened?", "What about you?",
       "Tell me more.", "That is wrong.", "Okay.", "I don't understand.", "Really?"]),
}
OWN = 15   # blank rows for the speaker's own everyday phrases
TEST_IDS = ["general-000", "general-002", "general-012", "general-015", "general-018", "general-024", "general-026", "general-027",
            "general-030", "general-034", "general-037", "general-039", "general-043", "general-046", "general-050", "general-051",
            "general-062", "general-071", "general-072", "general-086", "general-087", "general-091",
            "manipur-000", "manipur-001", "manipur-003", "manipur-007", "manipur-009", "manipur-013", "manipur-015", "manipur-016"]
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
qa = {json.loads(l)["id"]: json.loads(l) for l in open(REPO / "bench" / "mayekqa.jsonl", encoding="utf-8")}

rows, key = [], {}
for s, (title, items) in SECTIONS.items():
    for i, en in enumerate(items, 1):
        rows.append((f"{s}{i:02d}", title, en))
for i in range(1, OWN + 1):
    rows.append((f"K{i:02d}", "Your own everyday phrases", None))
for i, qid in enumerate(TEST_IDS, 1):
    rows.append((f"T{i:02d}", "Test questions (only used to check the model)", qa[qid]["q_en"]))
    key[f"T{i:02d}"] = qid
N = len(rows)
assert len({r[2] for r in rows if r[2]}) == N - OWN

F = "Arial"
thin = Side(style="thin", color="BFBFBF")
box = Border(left=thin, right=thin, top=thin, bottom=thin)
fill_in = PatternFill("solid", fgColor="FFF7CC")
head = PatternFill("solid", fgColor="1F3864")
grey = PatternFill("solid", fgColor="E7E6E6")
wrap = Alignment(wrap_text=True, vertical="top")

wb = Workbook()
rd = wb.active
rd.title = "Read me"
lines = [
    ("Manipuri ways of saying things: fill-in sheet", Font(name=F, size=14, bold=True)),
    ("", None),
    ("This sheet is about how Manipuri sentences are built and how people really talk: word order, endings, casual and formal forms. It is not about vocabulary.", None),
    ("", None),
    ("How to fill it in", Font(name=F, size=11, bold=True)),
    ("• Write in the yellow cells only, in Meitei Mayek. One way per cell; use as many Way columns as there are real ways.", None),
    ("• Casual everyday forms first, the way you would say it to a friend. Then other forms people use.", None),
    ("• The words do not matter. If a word is unknown or odd, use any word: what matters is how the sentence is built.", None),
    ("• If an English sentence is not something a Manipuri speaker would say, write \"skip\" in Note, or write what people do say in that situation.", None),
    ("• In Note, mark a way that is formal or rare (for example \"Way 3 formal\").", None),
    ("• Section K is yours: everyday Manipuri phrases with no English twin. Write the phrase in Way 1 (other forms in Way 2 onwards) and its meaning in English in Note.", None),
    ("• You can stop at any point and send what you have. Every finished row helps.", None),
    ("", None),
    ("Example", Font(name=F, size=11, bold=True)),
    ("Row 2 of the \"Sentences\" sheet (grey) is an example built from your own message: \"Where are you?\"", None),
    ("", None),
    ("What happens to your answers", Font(name=F, size=11, bold=True)),
    ("• Sections A to K: most of your ways go into the next model's training data, and one or two are kept back to test it on forms it never saw.", None),
    ("• The test questions (T01 to T30) are never used for training. They check whether the model understands every way of asking a question whose answer it has to know.", None),
]
for r, (t, f) in enumerate(lines, 1):
    c = rd.cell(row=r, column=1, value=t)
    c.font = f or Font(name=F, size=11)
    c.alignment = Alignment(wrap_text=True, vertical="top")
rd.column_dimensions["A"].width = 120

ws = wb.create_sheet("Sentences")
hdr = ["No.", "Section", "English", "Way 1", "Way 2", "Way 3", "Way 4", "Way 5", "Way 6", "Note"]
for j, h in enumerate(hdr, 1):
    c = ws.cell(row=1, column=j, value=h)
    c.font = Font(name=F, bold=True, color="FFFFFF")
    c.fill = head
    c.alignment = Alignment(vertical="center")
    c.border = box
ex = ["Example", "Example (from your message)", "Where are you?", "ꯅꯪ ꯀꯗꯥꯏꯗ ꯂꯩꯒꯦ?", "ꯅꯪ ꯀꯗꯥꯏꯗ ꯂꯩꯔꯤꯒꯦ?",
      "ꯅꯍꯥꯛ ꯀꯗꯥꯏꯗ ꯂꯩꯔꯤꯕꯅꯣ?", None, None, None, "Way 3 formal"]
for j, v in enumerate(ex, 1):
    c = ws.cell(row=2, column=j, value=v)
    c.font = Font(name=F, italic=True, color="595959")
    c.fill = grey
    c.alignment = wrap
    c.border = box
for i, (no, sec, en) in enumerate(rows, 3):
    for j, v in enumerate([no, sec, en if en else "(meaning goes in Note)"], 1):
        c = ws.cell(row=i, column=j, value=v)
        c.font = Font(name=F, bold=(j == 3 and bool(en)), italic=(j == 3 and not en), color=None if en or j != 3 else "808080")
        c.alignment = wrap
        c.border = box
    for j in range(4, 11):
        c = ws.cell(row=i, column=j)
        c.fill = fill_in
        c.font = Font(name=F, size=12)
        c.alignment = wrap
        c.border = box
for col, w in zip("ABCDEFGHIJ", [9, 24, 44, 28, 28, 28, 28, 28, 28, 22]):
    ws.column_dimensions[col].width = w
ws.freeze_panes = "D3"
ws.row_dimensions[1].height = 20
out = HERE / "manipuri_sentences_fill_in.xlsx"
wb.save(out)
json.dump({"rows": rows, "test_key": key}, open(HERE / "sheet_key.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(out, len(rows))
