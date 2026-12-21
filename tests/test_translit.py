import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mayek.script import mayek_graphemes, mayek_purity, normalize, to_ascii_digits  # noqa: E402
from mayek.translit import beng_to_mayek  # noqa: E402

PAIRS = {
    "মণিপুর": "ꯃꯅꯤꯄꯨꯔ",
    "মীতৈলোন": "ꯃꯤꯇꯩꯂꯣꯟ",  # final n -> lonsum
    "ইরাং": "ꯏꯔꯥꯡ",  # ng after vowel sign -> NGOU LONSUM
    "কংলৈপাক": "ꯀꯪꯂꯩꯄꯥꯛ",  # ng after inherent vowel -> NUNG
    "লৈবাক": "ꯂꯩꯕꯥꯛ",
    "অমসুং": "ꯑꯃꯁꯨꯡ",
    "মহাক্না": "ꯃꯍꯥꯛꯅꯥ",  # hasanta coda
    "প্রদেশ": "ꯄ꯭ꯔꯗꯦꯁ",  # word-initial onset cluster
    "খুন্তাক্লবা": "ꯈꯨꯟꯇꯥꯛꯂꯕꯥ",
    "থাগৎচৌ": "ꯊꯥꯒꯠꯆꯧ",  # khanda ta
    "সরকার": "ꯁꯔꯀꯥꯔ",
    "মহাক্কী": "ꯃꯍꯥꯛꯀꯤ",
    "লাক্রগা": "ꯂꯥꯛꯔꯒꯥ",  # coda + r onset in native words
}


def test_word_pairs():
    for b, m in PAIRS.items():
        assert beng_to_mayek(b) == m, (b, beng_to_mayek(b), m)


def test_sentence_and_digits():
    out = beng_to_mayek("মতম ২০২৪ দা।")
    assert out == "ꯃꯇꯝ ꯲꯰꯲꯴ ꯗꯥ꯫"
    assert to_ascii_digits(out) == "ꯃꯇꯝ 2024 ꯗꯥ꯫"


def test_purity_and_graphemes():
    assert mayek_purity("ꯃꯤꯇꯩꯂꯣꯟ abc") == 7 / 10
    assert mayek_graphemes("ꯃꯤꯇꯩꯂꯣꯟ") == ["ꯃꯤ", "ꯇꯩ", "ꯂꯣꯟ"]
    assert mayek_graphemes("ꯄ꯭ꯔꯗꯦꯁ") == ["ꯄ꯭ꯔ", "ꯗꯦꯁ"] or mayek_graphemes("ꯄ꯭ꯔꯗꯦꯁ") == ["ꯄ꯭ꯔ", "ꯗꯦ", "ꯁ"]


def test_normalize():
    assert normalize("ꯑꯁꯤ  ꯅꯤ।") == "ꯑꯁꯤ ꯅꯤ꯫"


def test_legacy_repair():
    from mayek.beng_repair import AuRestorer, repair

    assert repair("মoিপুরগী") == "মণিপুরগী"
    assert repair("প্রসিদেঃট") == "প্রসিদেন্ট"
    assert repair("পে্রস") == "প্রেস"
    assert repair("পাiর্ি") == "পার্টি"
    assert repair("অার") == "আর"
    from collections import Counter

    au = AuRestorer(Counter({"থৌরম": 100, "মতেং": 50}))
    assert au("থেরম মতেং") == "থৌরম মতেং"


def test_ya_glide():
    assert beng_to_mayek("মায়থিবা") == "ꯃꯥꯏꯊꯤꯕꯥ"
    assert beng_to_mayek("য়াম্না") == "ꯌꯥꯝꯅꯥ"


def test_orthography_normalization():
    from mayek.orthography import normalize_orthography as n

    assert n("ꯑꯣꯢꯕ") == n("ꯑꯣꯏꯕꯥ") == "ꯑꯣꯏꯕ"
    assert n("ꯃꯍꯥꯛꯅꯥ ꯆꯠꯂꯤ꯫") == n("ꯃꯍꯥꯛꯅ ꯆꯠꯂꯤ꯫")
    assert n("ꯃꯥ") == "ꯃꯥ"  # short words untouched
    assert n("ꯃꯅꯤꯄꯨꯔ") == "ꯃꯅꯤꯄꯨꯔ"
