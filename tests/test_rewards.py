from training.rewards import correctness_reward, extract_answer, format_reward, mayek_reward


def test_extract_boxed_and_mayek_digits():
    c = "ꯃꯁꯤ ꯑꯁꯤ ꯴꯸ + ꯲꯴ ꯑꯣꯏ\n</think>\n\nꯄꯥꯎꯈꯨꯝ: \\boxed{꯷꯲}<|im_end|>"
    assert extract_answer(c) == "72"
    assert extract_answer("x\n</think>\n\nꯄꯨꯝꯅꯃꯛ ꯷꯲ ꯑꯣꯏ꯫") == "72"
    assert extract_answer("no answer here") is None


def test_correctness():
    comps = ["r\n</think>\n\n\\boxed{꯷꯲}", "r\n</think>\n\n\\boxed{71}", "r\n</think>\n\n\\boxed{\\frac{1}{2}}"]
    assert correctness_reward(None, comps, answer=["72", "72", "0.5"]) == [1.0, 0.0, 1.0]


def test_format_and_language():
    good = "ꯃꯁꯤ ꯑꯁꯤ ꯑꯣꯏ\n</think>\n\nꯄꯥꯎꯈꯨꯝ ꯑꯁꯤ \\boxed{꯷꯲}"
    eng = "This is easy\n</think>\n\nThe answer is \\boxed{72}"
    assert format_reward(None, [good, "unfinished thinking"]) == [0.1, 0.0]
    m = mayek_reward(None, [good, eng])
    assert m[0] > 0.19 and m[1] == 0.0


def test_translation_checks():
    from data_pipeline.translate_llm import check, numbers_preserved

    src = "Natalia sold 48 clips in April and half as many in May."
    assert numbers_preserved(src, "ꯅꯥꯇꯥꯂꯤꯌꯥꯅꯥ ꯑꯦꯞꯔꯤꯂꯗꯥ ꯀ꯭ꯂꯤꯞ ꯴꯸ ꯌꯣꯜꯂꯝꯃꯤ꯫")
    assert not numbers_preserved(src, "ꯅꯥꯇꯥꯂꯤꯌꯥꯅꯥ ꯀ꯭ꯂꯤꯞ ꯌꯣꯜꯂꯝꯃꯤ꯫")
    assert not check(src, "Natalia sold 48 clips.")  # not Mayek
    assert check(src, "ꯅꯥꯇꯥꯂꯤꯌꯥꯅ ꯑꯦꯞꯔꯤꯂꯗ ꯀ꯭ꯂꯤꯞ 48 ꯌꯣꯜꯂꯝꯃꯤ ꯑꯃꯁꯨꯡ ꯃꯦꯗ ꯃꯗꯨꯒꯤ ꯃꯈꯥꯏ ꯌꯣꯜꯂꯝꯃꯤ꯫")
    assert not check(src, "ꯅꯥꯇꯥꯂꯤꯌꯥꯅ ꯑꯦꯞꯔꯤꯂꯗ ꯀ꯭ꯂꯤꯞ 48 ꯌꯣꯜꯂꯝꯃꯤ꯫")  # "half as many in May" dropped


def test_numbers_preserved_by_value_and_words():
    from data_pipeline.translate_llm import numbers_preserved

    assert numbers_preserved("costs $1.50 each", "ꯗꯣꯂꯔ 1.5")
    assert numbers_preserved("from 1:00 PM to 5:00 PM", "ꯄꯨꯡ 1ꯗꯒꯤ ꯄꯨꯡ 5")
    assert numbers_preserved("1,250,000 people", "ꯃꯤ 1250000")
    assert numbers_preserved("has 4 times as many sheep", "ꯁꯔꯨꯛ ꯃꯔꯤ ꯍꯦꯟꯅ")
    assert numbers_preserved("3 sprints 3 times", "ꯑꯍꯨꯝꯔꯛ ꯁ꯭ꯄ꯭ꯔꯤꯟꯠ 3")
    assert not numbers_preserved("5 lamps", "ꯃꯉꯥꯜ")  # ꯃꯉꯥꯜ (light) is not ꯃꯉꯥ (five)
    assert not numbers_preserved("1 apple", "ꯁꯦꯝ ꯑꯃ")  # ꯑꯃ is also the article
    assert not numbers_preserved("4 times", "ꯃꯔꯤ ꯍꯦꯟꯅ", words=False)
    assert not numbers_preserved("only 4/5 bloomed", "ꯁꯔꯨꯛ ꯃꯔꯤ ꯊꯣꯛꯄꯒꯤ ꯃꯉꯥ")  # fractions need digits
    assert numbers_preserved("only 4/5 bloomed", "4/5")
    assert numbers_preserved("about 3.5/7 of it", "꯳.꯵/꯷")   # a decimal before the slash is one number
    assert numbers_preserved("3.5/7 and 5", "3.5/7 ꯑꯃꯁꯨꯡ 5")
    assert not numbers_preserved("3.5/7 and 5", "3.5/7")


def test_quantity_words_preserved():
    from data_pipeline.translate_llm import quantity_words_preserved as q

    assert q("half as many male lions", "ꯅꯨꯄꯥ ꯁꯥꯃꯨꯒꯤ ꯃꯈꯥꯏ")
    assert not q("half as many male lions", "ꯅꯨꯄꯥ ꯁꯥꯃꯨꯒꯤ ꯁꯔꯨꯛ ꯑꯍꯨꯝ ꯊꯣꯛꯄꯒꯤ ꯑꯃ")  # half -> a third
    assert not q("Zack's locker is half as big", "ꯖꯦꯛꯀꯤ ꯂꯣꯀꯔ ꯑꯁꯤ ꯃꯥꯟꯅꯅ ꯆꯥꯎꯏ")  # half dropped
    assert q("3 quarters of the novels", "ꯅꯣꯕꯦꯜꯒꯤ ꯁꯔꯨꯛ ꯃꯔꯤ ꯊꯣꯛꯄꯒꯤ ꯑꯍꯨꯝ")
    assert not q("2 of the 3 shirts", "ꯁꯔꯨꯛ ꯃꯔꯤ ꯊꯣꯛꯄꯒꯤ ꯑꯅꯤ")  # fraction not in the source
    assert q("40 percent of them", "ꯁꯔꯨꯛ ꯇꯔꯥ ꯊꯣꯛꯄꯒꯤ ꯃꯔꯤ")
