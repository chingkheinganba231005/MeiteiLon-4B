"""Meetei Mayek -> Latin letters by sound: ꯑꯜꯕꯔ꯭ꯠ ꯑꯥꯢꯟꯁ꯭ꯇꯥꯢꯟ -> albart aainstaain.

For teaching a model what Mayek letters sound like, so it can read a name it has never seen (the pilot
names test: v4 read ꯍꯦꯕ꯭ꯔꯣꯟ, Hebron, as "hello"). One fixed spelling per letter, not the many spellings
people use for Manipuri names in English:

  consonants   ꯀ k  ꯁ s  ꯂ l  ꯃ m  ꯄ p  ꯅ n  ꯆ ch  ꯇ t  ꯈ kh  ꯉ ng  ꯊ th  ꯋ w  ꯌ y  ꯍ h  ꯐ ph
               ꯒ g  ꯓ jh  ꯔ r  ꯕ b  ꯖ j  ꯗ d  ꯘ gh  ꯙ dh  ꯚ bh; each carries "a" unless a vowel
               sign or ꯭ (apun iyek) follows
  vowels       ꯑ a  ꯏ i  ꯎ u; signs ꯥ aa  ꯤ i  ꯨ u  ꯦ e  ꯣ o  ꯩ ei  ꯧ ou; ꯪ ng
  lonsum       ꯛ k  ꯜ l  ꯝ m  ꯞ p  ꯟ n  ꯠ t  ꯡ ng  ꯢ i
  other        ꯫ ., Mayek digits as 0-9, the tone mark ꯬ dropped; "ngng" (ꯡꯉ) written once

Anything that is not Mayek is kept as it is.
"""
from __future__ import annotations

import re

CONS = dict(zip("ꯀꯁꯂꯃꯄꯅꯆꯇꯈꯉꯊꯋꯌꯍꯐꯒꯓꯔꯕꯖꯗꯘꯙꯚ",
                ["k", "s", "l", "m", "p", "n", "ch", "t", "kh", "ng", "th", "w", "y", "h", "ph",
                 "g", "jh", "r", "b", "j", "d", "gh", "dh", "bh"]))
# Meetei Mayek Extensions (rare: Sanskrit and Bengali loans)
CONS.update(zip("\uAAE2\uAAE3\uAAE4\uAAE5\uAAE6\uAAE7\uAAE8\uAAE9\uAAEA", ["ch", "ny", "t", "th", "d", "dh", "n", "sh", "sh"]))
VOWEL_LETTER = {"ꯑ": "a", "ꯏ": "i", "ꯎ": "u", "\uAAE0": "e", "\uAAE1": "o"}
SIGN = {"ꯥ": "aa", "ꯤ": "i", "ꯨ": "u", "ꯦ": "e", "ꯣ": "o", "ꯩ": "ei", "ꯧ": "ou",
        "\uAAEB": "i", "\uAAEC": "u", "\uAAED": "aai", "\uAAEE": "au", "\uAAEF": "aau"}
LONSUM = dict(zip("ꯛꯜꯝꯞꯟꯠꯡꯢ", ["k", "l", "m", "p", "n", "t", "ng", "i"]))
OTHER = {"ꯪ": "ng", "꯫": ".", "꯬": "", "\uAAF5": "h", **{chr(0xABF0 + i): str(i) for i in range(10)}}
VIRAMA = {"꯭", "\uAAF6"}


def romanize(text: str) -> str:
    out, n, i = [], len(text), 0
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if c in CONS or c == "ꯑ":
            out.append(CONS.get(c, ""))
            if nxt in SIGN:
                out.append(SIGN[nxt])
                i += 1
            elif nxt in VIRAMA:
                i += 1
            else:
                out.append("a")
        elif c in VOWEL_LETTER:
            out.append(VOWEL_LETTER[c])
            if nxt in SIGN:  # rare: a sign on ꯏ or ꯎ
                out.append(SIGN[nxt])
                i += 1
        elif c in SIGN:  # a stray sign
            out.append(SIGN[c])
        elif c in LONSUM:
            out.append(LONSUM[c])
        elif c in OTHER:
            out.append(OTHER[c])
        elif c not in VIRAMA:
            out.append(c)
        i += 1
    return re.sub("ngng", "ng", "".join(out))
