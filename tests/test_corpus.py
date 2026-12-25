import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_pipeline.new_text import count_new, line_key  # noqa: E402
from mayek.script import mayek_words  # noqa: E402

A = "ꯃꯅꯤꯄꯨꯔ ꯑꯁꯤ ꯏꯟꯗꯤꯌꯥꯒꯤ ꯂꯩꯕꯥꯛ ꯑꯃꯅꯤ꯫"
B = "ꯄ꯭ꯔꯙꯥꯟ ꯃꯟꯠꯔꯤꯅꯥ ꯉꯁꯤ ꯑꯅꯧꯕ ꯊꯧꯔꯝ ꯑꯃ ꯍꯧꯗꯣꯀꯈꯤ꯫"
C = "ꯏꯝꯐꯥꯜ ꯑꯁꯤ ꯃꯅꯤꯄꯨꯔꯒꯤ ꯀꯦꯄꯤꯇꯦꯜ ꯁꯍꯔꯅꯤ ꯑꯃꯁꯨꯡ ꯃꯤ ꯌꯥꯝꯅ ꯂꯩ꯫"
D = "ꯂꯣꯀꯇꯥꯛ ꯄꯥꯠ ꯑꯁꯤ ꯃꯅꯤꯄꯨꯔꯒꯤ ꯈ꯭ꯕꯥꯏꯗꯒꯤ ꯆꯥꯎꯕ ꯏꯁꯤꯡ ꯄꯨꯈ꯭ꯔꯤꯅꯤ꯫"
E = "ꯑꯩ ꯌꯨꯝꯗ ꯆꯠꯂꯤ ꯑꯃꯁꯨꯡ ꯃꯍꯥꯛ ꯁ꯭ꯀꯨꯜꯗ ꯆꯠꯂꯤ ꯍꯥꯌꯅ ꯍꯥꯏꯔꯤ꯫"


def test_line_key():
    assert line_key("ꯑꯁꯤ  ꯂꯩꯕꯥꯛ ") == line_key("ꯑꯁꯤ ꯂꯩꯕꯥꯛ")
    assert line_key(A) != line_key(B)


def test_count_new():
    assert min(map(len, (A, B, C, D))) >= 20
    by_src = {"hplt2": {line_key(A)}, "joyson117_pib": {line_key(B)}}
    docs = [("5_1:0", f"{A}\n{C}"),        # A is in corpus v3, C is new
            ("5_1:1", f"{C}\n   \n{B}"),   # C again, B in corpus v3: nothing left
            ("9_1:0", ""),                 # nothing survived the line filters
            ("9_1:1", f"ꯍꯧꯖꯤꯛ\n{D}\n{E}")]  # a short line, a new line, a test-set line
    meta = {d: {"url": f"https://site{d[0]}.in/{d}", "host": f"site{d[0]}.in", "bin": d.split("_")[0], "chars": len(t)}
            for d, t in docs}
    res, out = count_new(docs, by_src, {" ".join(mayek_words(E)[:8])}, meta)
    assert [d["id"] for d in out] == ["5_1:0", "9_1:1"]
    assert out[0]["text"] == C and out[1]["text"] == f"ꯍꯧꯖꯤꯛ\n{D}"
    assert res["dup_chars_by_source"] == {"hplt2": len(A), "itself": len(C), "joyson117_pib": len(B)}
    assert res["chars_dup"] == len(A) + len(B) + len(C)
    assert (res["docs_in"], res["docs_out"], res["docs_short"], res["docs_empty"]) == (4, 2, 1, 1)
    assert res["lines_contaminated"] == 1
    assert res["chars_filtered"] == sum(len(t) for _, t in docs)
    assert res["chars_out"] == len(C) + len(f"ꯍꯧꯖꯤꯛ\n{D}")
    assert res["by_quality_bin"]["5"]["docs_out"] == 1 and res["by_quality_bin"]["9"]["docs_in"] == 2
    assert res["new_chars_by_site"] == {"site9.in": len(f"ꯍꯧꯖꯤꯛ\n{D}"), "site5.in": len(C)}
