from data_pipeline.glossary import mine, sounds_like

FILL_EN = ["yesterday", "today", "often", "again", "later", "early"]
FILL_MNI = ["ꯉꯔꯥꯡ", "ꯉꯁꯤ", "ꯌꯥꯝꯅ", "ꯑꯃꯨꯛ", "ꯃꯇꯨꯡ", "ꯑꯉꯅꯕ"]


def test_sounds_like():
    assert sounds_like("Paris", "ꯄꯦꯔꯤꯁ") == 1.0
    assert sounds_like("Chittagong", "ꯆꯤꯠꯇꯥꯒꯣꯡ") == 1.0
    assert sounds_like("George", "ꯖꯣꯔꯖ") == 1.0
    assert sounds_like("Santos", "ꯔꯣꯕꯤꯟꯍꯣ") == 0.0
    assert sounds_like("Coverdale", "ꯀꯚꯔꯗꯦꯜ") > sounds_like("Coverdale", "ꯀꯚꯔꯗꯦꯜꯅ")


def test_names_keep_their_own_spelling():
    pairs = [{"en": f"We went to Puerto Rico {e}.", "mni": f"{m} ꯄ꯭ꯌꯨꯔꯇꯣ ꯔꯤꯀꯣ"} for e, m in zip(FILL_EN, FILL_MNI)]
    pairs += [{"en": f"Then Coverdale won {e}.", "mni": f"{m} ꯀꯚꯔꯗꯦꯜꯅ ꯃꯥꯏꯄꯥꯛꯈꯤ"} for e, m in zip(FILL_EN, FILL_MNI)]
    plain = {x["en"]: x["mni"] for x in mine(pairs)}
    heard = {x["en"]: x["mni"] for x in mine(pairs, sound=True)}
    # by overlap alone both halves of the name get the shorter word, and the case ending stays on
    assert plain["Puerto"] == plain["Rico"] == "ꯔꯤꯀꯣ"
    assert plain["Coverdale"] == "ꯀꯚꯔꯗꯦꯜꯅ"
    assert heard["Puerto"] == "ꯄ꯭ꯌꯨꯔꯇꯣ" and heard["Rico"] == "ꯔꯤꯀꯣ"
    assert heard["Coverdale"] == "ꯀꯚꯔꯗꯦꯜ"


def test_ties_do_not_depend_on_set_order():
    """Two candidates with the same Dice once went to whichever a set gave first, so two builds of the same data
    drilled rāgams as ꯔꯥꯒꯝꯁꯤꯡ or as ꯁꯛꯀꯗꯕꯅꯤ. The one in more of the word's sentences wins; an exact tie (two
    spellings of antivirus) goes the same way under every hash seed."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path
    fill = ["red", "blue", "green", "black", "white", "brown", "pink"]
    other = ["ꯑꯃꯣꯝ", "ꯑꯉꯧꯕ", "ꯑꯁꯪꯕ", "ꯑꯃꯨꯕ", "ꯑꯉꯧꯕꯥ", "ꯑꯔꯥꯡꯕ", "ꯑꯃꯣꯝꯕ"]
    # ꯔꯥꯒꯝꯁꯤꯡ: in 6 of ragams' 7 sentences and 7 others (Dice 12/20); ꯁꯛꯀꯗꯕꯅꯤ: in 3 of them only (6/10)
    pairs = [{"en": f"The ragams were {fill[i]}.",
              "mni": " ".join(w for w, on in (("ꯔꯥꯒꯝꯁꯤꯡ", i < 6), ("ꯁꯛꯀꯗꯕꯅꯤ", i >= 4), (other[i], True)) if on)}
             for i in range(7)]
    pairs += [{"en": f"Song {w}.", "mni": f"ꯔꯥꯒꯝꯁꯤꯡ {m}ꯂꯩ"} for w, m in zip(["one", "two", "six", "ten", "old", "new", "far"],
                                                                     other)]
    pairs += [{"en": f"An antivirus {fill[i]}.", "mni": f"{'ꯑꯦꯟꯇꯤꯕꯥꯏꯔꯁ' if i < 3 else 'ꯑꯦꯟꯇꯤꯚꯥꯏꯔꯁ'} {other[i]}ꯅꯥꯏ"}
              for i in range(6)]
    code = ("import json, sys; from data_pipeline.glossary import mine; "
            "print(json.dumps({x['en']: x['mni'] for x in mine(json.load(sys.stdin))}, ensure_ascii=False))")
    got = [json.loads(subprocess.run([sys.executable, "-c", code], input=json.dumps(pairs), capture_output=True,
                                     text=True, check=True, cwd=Path(__file__).resolve().parents[1],
                                     env={**os.environ, "PYTHONHASHSEED": str(seed)}).stdout)
           for seed in range(8)]
    assert {g["ragams"] for g in got} == {"ꯔꯥꯒꯝꯁꯤꯡ"}
    assert len({g["antivirus"] for g in got}) == 1


def test_drill_every_word_dose_times():
    from data_pipeline.glossary import drill
    entries = [{"en": f"word{i}", "mni": "ꯋꯥꯍꯩ" + "ꯀ" * i} for i in range(19)]
    rows = drill(entries, dose=3, per_row=8)
    assert len(rows) == 3 * 3                     # 19 words: rows of 8, 8 and 3, three times
    seen = {}
    for q, a in rows:
        qs, as_ = q.split("\n\n", 1)[1].split("\n"), a.split("\n")
        assert len(qs) == len(as_) <= 8
        for n, (x, y) in enumerate(zip(qs, as_), 1):
            en, mni = x.split(". ", 1)[1], y.split(". ", 1)[1]
            assert x.startswith(f"{n}. ") and y.startswith(f"{n}. ")
            assert mni == "ꯋꯥꯍꯩ" + "ꯀ" * int(en[4:])   # the answer is the word's own Mayek, nothing else
            seen[en] = seen.get(en, 0) + 1
    assert set(seen.values()) == {3} and len(seen) == 19
    assert drill(entries, dose=3) == rows           # the same rows every time


def test_well_formed():
    from data_pipeline.glossary import well_formed
    assert well_formed("ꯃꯥꯂꯦꯝ") and well_formed("ꯐꯤꯜ꯭ꯝ") and well_formed("ꯄꯦꯔꯤꯁ")
    assert not well_formed("ꯃꯥꯜꯦꯝ") and not well_formed("ꯗꯤꯐꯦꯟꯦꯁꯃꯦꯟ")
