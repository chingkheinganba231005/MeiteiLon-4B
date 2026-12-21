from data_pipeline.translate_it2 import degenerate, postprocess, split_sentences


def test_split_keeps_abbreviations():
    t = "In Mr. Smith's class, 5 students passed. Dr. Lee gave 3 tests! How many? J. K. Rowling wrote 7 books."
    assert split_sentences(t) == ["In Mr. Smith's class, 5 students passed.", "Dr. Lee gave 3 tests!",
                                  "How many?", "J. K. Rowling wrote 7 books."]


def test_split_paragraphs_and_numbers():
    assert split_sentences("It costs $2.50 each. 3 boxes.\nTotal?") == ["It costs $2.50 each.", "3 boxes.", "Total?"]


def test_postprocess():
    assert postprocess("ꯀ ꯭ ꯂꯥꯁ ꯑꯃ ꯫") == "ꯀ꯭ꯂꯥꯁ ꯑꯃ꯫"
    assert postprocess("ꯑꯗꯨ ꯀꯌꯥꯅꯣ?......................") == "ꯑꯗꯨ ꯀꯌꯥꯅꯣ?"
    assert postprocess("ꯀꯌꯥ ꯂꯩꯕꯒꯦ?------------- -") == "ꯀꯌꯥ ꯂꯩꯕꯒꯦ?"
    assert postprocess("ꯑꯗꯨ 2.5 ꯀꯌꯥ...") == "ꯑꯗꯨ 2.5 ꯀꯌꯥ..."


def test_degenerate():
    assert degenerate("Dr.", "ꯗꯣꯛꯇꯔ " + "ꯁ꯭ꯇꯦꯠꯁ " * 12)
    assert not degenerate("She has 17 green beans.", "ꯃꯍꯥꯛꯀꯤ ꯒ꯭ꯔꯤꯟ ꯕꯤꯟ 17 ꯂꯩ꯫")
