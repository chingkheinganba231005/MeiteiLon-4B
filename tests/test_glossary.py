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
