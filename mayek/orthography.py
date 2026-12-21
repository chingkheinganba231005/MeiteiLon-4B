"""Orthographic normalization for *evaluation* (never applied to training data).

Native Meetei Mayek writing mixes two conventions (measured on ~1M native words):
  * ꯢ (I LONSUM) vs ꯏ (full I) after a vowel:            ꯑꯣꯢꯕ  ~ ꯑꯣꯏꯕ
  * final -ꯥ (AA) written or omitted on common suffixes:  ꯃꯍꯥꯛꯅꯥ ~ ꯃꯍꯥꯛꯅ,  ꯑꯣꯏꯕꯥ ~ ꯑꯣꯏꯕ
A model writing either convention is correct, so MayekBench reports chrF both raw and after mapping
hypothesis and reference to one canonical form with `normalize_orthography`.
"""
from __future__ import annotations

import re

from mayek.script import normalize

I_LONSUM, I_FULL, AA = "\uabe2", "\uabcf", "\uabe5"
# suffix consonants whose final -AA is optional in practice: -ꯕꯥ -ꯅꯥ -ꯗꯥ -ꯒꯥ -ꯂꯥ -ꯔꯥ -ꯃꯥ -ꯇꯥ -ꯀꯥ
_SUFFIX_C = "\uabd5\uabc5\uabd7\uabd2\uabc2\uabd4\uabc3\uabc7\uabc0"
_FINAL_AA = re.compile(f"(?<=[\uabc0-\uabe2])([{_SUFFIX_C}]){AA}(?=$|[^\uabc0-\uabed])")
_WORD = re.compile("[\uabc0-\uabed]+")


def normalize_orthography(text: str) -> str:
    text = normalize(text)
    text = text.replace(I_LONSUM, I_FULL)

    def fix(m):
        w = m.group(0)
        if len(w) >= 3:  # leave short words (e.g. ꯃꯥ) alone
            w = _FINAL_AA.sub(r"\1", w)
        return w

    return _WORD.sub(fix, text)
