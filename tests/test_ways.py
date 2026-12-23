"""The sentence sheet (sheets/ingest_ways.py, data_pipeline/ways.py, build_chat --ways): which ways are
trained, which are kept back to test the model, and where each goes."""
import json
import os
import random
import subprocess
import sys

import pytest

from data_pipeline import build_chat as B
from data_pipeline import ways as W

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = json.load(open(os.path.join(ROOT, "sheets", "sheet_key.json"), encoding="utf-8"))
# placeholder ways (a letter and a number word); C01's are forms the seed already has (chat_seed.NATIVE_Q)
ROWS = [
    ["A01", "A", "Who is that man?", "ꯀ ꯑꯃ?", None, "ꯀ ꯑꯅꯤ?", "ꯀ ꯑꯍꯨꯝ?", None, None, "Way 3 formal"],
    ["A02", "A", "Who told you?", "ꯈ ꯑꯃ?", "ꯈ ꯑꯅꯤ?", None, None, None, None, None],
    ["A03", "A", "Whose bag is this?", None, None, None, None, None, None, "skip"],
    ["C01", "C", "What is your name?", "ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯩ ꯀꯧꯒꯦ?", "ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ?", "ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ",
     None, None, None, None],
    ["C05", "C", "Are you a person or a machine?", "ꯉ ꯑꯃ?", None, None, None, None, None, None],
    ["E02", "E", "I didn't go.", "ꯆ ꯑꯃ꯫", "I did not go", None, None, None, None, None],
    ["K01", "K", "(meaning goes in Note)", "ꯊ ꯑꯃ?", "ꯊ ꯑꯅꯤ?", "ꯊ ꯑꯍꯨꯝ?", None, None, None,
     "Have you eaten? (a greeting); way 2 rare"],
    ["T01", "T", "q", "ꯇ ꯑꯃ?", "ꯇ\u200c ꯑꯅꯤ?", None, None, None, None, None],
]


@pytest.fixture
def ways(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    wb.active.title = "Read me"
    ws = wb.create_sheet("Sentences")
    ws.append(["No.", "Section", "English", "Way 1", "Way 2", "Way 3", "Way 4", "Way 5", "Way 6", "Note"])
    ws.append(["Example", "Example", "Where are you?", "ꯅꯪ ꯀꯗꯥꯏꯗ ꯂꯩꯒꯦ?", None, None, None, None, None, None])
    for r in ROWS:
        ws.append(r)
    wb.save(tmp_path / "filled.xlsx")
    subprocess.run([sys.executable, os.path.join(ROOT, "sheets", "ingest_ways.py"), str(tmp_path / "filled.xlsx"),
                    str(tmp_path / "ways.json")], check=True, capture_output=True)
    return W.load(str(tmp_path / "ways.json"))


def test_sheet_ingest(ways):
    by = {x["no"]: x for x in ways}
    assert set(by) == {"A01", "A02", "C01", "C05", "E02", "K01", "T01"}   # skipped and example rows left out
    # Way 2 is empty, and "Way 3 formal" still names the third column
    assert [(w["style"], w["split"]) for w in by["A01"]["ways"]] == [("casual", "train"), ("formal", "train"),
                                                                     ("casual", "heldout")]
    assert all(w["split"] == "train" for w in by["A02"]["ways"])   # two ways: none kept back
    assert all(w["split"] == "train" for w in by["C01"]["ways"])   # the seed has them all: none kept back
    assert by["E02"]["not_mayek"] == ["I did not go"] and len(by["E02"]["ways"]) == 1
    assert by["K01"]["en"] == "Have you eaten? (a greeting)"
    assert [(w["style"], w["split"]) for w in by["K01"]["ways"]] == [("casual", "train"), ("rare", "train"),
                                                                     ("casual", "heldout")]
    assert by["T01"]["split"] == "test" and by["T01"]["mayekqa_id"] == KEY["test_key"]["T01"]
    assert by["T01"]["ways"][1]["text"] == "ꯇ ꯑꯅꯤ?"   # normalized: no zero-width characters


def test_ways_training_rows(ways):
    pairs = W.train_pairs(ways)
    held = W.test_forms(ways)
    assert held == {W.form(t) for t in ("ꯀ ꯑꯍꯨꯝ", "ꯊ ꯑꯍꯨꯝ", "ꯇ ꯑꯃ", "ꯇ ꯑꯅꯤ")}
    assert not {W.form(t) for _, _, src, tgt in pairs for t in (src, tgt)} & held
    assert ("A01-w1-m2e", "mt_mni2en", "ꯀ ꯑꯅꯤ?", "Who is that man?") in pairs
    written = {tgt for _, task, _, tgt in pairs if task == "mt_en2mni"}
    assert "ꯀ ꯑꯃ?" in written and not {"ꯀ ꯑꯅꯤ?", "ꯊ ꯑꯅꯤ?"} & written   # formal and rare ways are only read
    rows = B.ways_rows(ways, 3, random.Random(0))
    assert len(rows) == 3 * len(pairs) and {r["source"] for r in rows} == {"native_ways"}
    assert not any(B.has_test_way(r, held) for r in rows)
    for text in ("ꯇ ꯑꯃ", "Translate into English:\n\nꯀ ꯑꯍꯨꯝ꯫"):
        assert B.has_test_way(B.row("x", "chat_mni", "x", "chat", [{"role": "user", "content": text}], "ꯑ꯫"), held)
    assert B.has_test_way(B.row("x", "chat_mni", "x", "chat", [{"role": "user", "content": "ꯑ?"}], "ꯊ ꯑꯍꯨꯝ?"), held)


def test_ways_as_seed_questions(ways):
    extra = W.seed_extra(ways)
    assert set(extra) == {"What is your name?", "Are you a machine?"}
    assert extra["Are you a machine?"] == ["ꯉ ꯑꯃ?"]
    it2 = json.load(open(os.path.join(ROOT, "data_pipeline", "chat", "seed_it2.json"), encoding="utf-8"))
    native = B.load_native(None)
    native["extra"].update(extra)
    asked = {B.user_text(r["prompt"]) for r in B.seed_rows(it2, reps=1, native=native)}
    assert "ꯉ ꯑꯃ?" in asked and "ꯉ ꯑꯃ?" not in {B.user_text(r["prompt"]) for r in B.seed_rows(it2, reps=1)}


def test_ways_test_items(ways):
    with open(os.path.join(ROOT, "bench", "mayekqa.jsonl"), encoding="utf-8") as f:
        mayekqa = {x["id"]: x for x in map(json.loads, f)}
    native, mq = W.bench(ways, mayekqa)
    assert {x["no"] for x in native} == {"A01", "K01"} and len(native) == 6
    assert sorted(x["mni"] for x in native if x["split"] == "heldout") == ["ꯀ ꯑꯍꯨꯝ?", "ꯊ ꯑꯍꯨꯝ?"]
    qid = KEY["test_key"]["T01"]
    assert [x["q_mni"] for x in mq] == ["ꯇ ꯑꯃ?", "ꯇ ꯑꯅꯤ?"]
    assert all(x["of"] == qid and x["kind"] == "native" and x["gold_en"] == mayekqa[qid]["gold_en"] for x in mq)
