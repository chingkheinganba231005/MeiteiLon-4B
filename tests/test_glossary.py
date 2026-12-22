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
