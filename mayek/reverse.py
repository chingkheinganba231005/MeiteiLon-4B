"""Meetei Mayek -> Bengali-script Manipuri, written the way Bengali-script Manipuri is normally spelled.

Used only for evaluation: native Mayek -> Bengali (this module) -> Mayek (mayek/translit.py) is a
round trip whose character error rate measures how well the transliterator resolves the decisions
Bengali script leaves implicit (coda vs. onset, lonsum vs. apun, ꯏ vs. ꯢ, NUNG vs. NGOU LONSUM)
against *native* spellings.  Bengali distinguishes letters Mayek merges, so a canonical choice is
made (ꯁ -> স, ꯤ -> ি, ...); the forward direction maps all variants back to the same Mayek letter.

Conventions (as in printed Bengali-script Manipuri):
  * lonsum at the end of a word -> bare consonant (লৈবাক), except ꯠ -> ৎ, ꯡ -> ং, ꯢ -> ই
  * lonsum inside a word -> consonant + hasanta (লাক্রগা), except ꯠ -> ৎ, ꯡ -> ং, ꯢ -> ই
  * APUN IYEK -> hasanta (conjunct); NUNG -> anusvara
  * a word-final full consonant that has a lonsum form -> consonant + া (ꯑꯃ -> অমা), since a bare
    final consonant reads as a lonsum
"""
from __future__ import annotations

from . import script as S

CONS = {
    S.KOK: "ক", S.SAM: "স", S.LAI: "ল", S.MIT: "ম", S.PA: "প", S.NA: "ন", S.CHIL: "চ", S.TIL: "ত",
    S.KHOU: "খ", S.NGOU: "ঙ", S.THOU: "থ", S.WAI: "ৱ", S.YANG: "য়", S.HUK: "হ", S.PHAM: "ফ",
    S.GOK: "গ", S.JHAM: "ঝ", S.RAI: "র", S.BA: "ব", S.JIL: "জ", S.DIL: "দ", S.GHOU: "ঘ", S.DHOU: "ধ",
    S.BHAM: "ভ",
}
VSIGN = {S.ANAP: "া", S.INAP: "ি", S.UNAP: "ু", S.YENAP: "ে", S.CHEINAP: "ৈ", S.ONAP: "ো", S.SOUNAP: "ৌ"}
INDEP_AFTER_ATIYA = {S.ANAP: "আ", S.INAP: "ই", S.UNAP: "উ", S.YENAP: "এ", S.CHEINAP: "ঐ", S.ONAP: "ও", S.SOUNAP: "ঔ"}
LONSUM_SPECIAL = {S.TIL_L: "ৎ", S.NGOU_L: "ং", S.I_L: "ই"}
FINAL_AA = set(S.TO_LONSUM)  # consonants with a lonsum form: ꯀ ꯂ ꯃ ꯄ ꯅ ꯇ ꯉ (and ꯏ handled above)
DIGITS = {chr(0xABF0 + i): chr(0x09E6 + i) for i in range(10)}


def _word(w: str, hasanta: bool = True) -> str:
    out, i, n = [], 0, len(w)
    while i < n:
        ch = w[i]
        nxt = w[i + 1] if i + 1 < n else ""
        if ch == S.ATIYA:
            if nxt in INDEP_AFTER_ATIYA:
                out.append(INDEP_AFTER_ATIYA[nxt])
                i += 2
                continue
            out.append("অ")
        elif ch == S.I_:
            out.append("ই")
        elif ch == S.UN:
            out.append("উ")
        elif ch in CONS:
            out.append(CONS[ch])
            # a word-final full consonant that could have been a lonsum carries its inherent
            # vowel; Bengali-script Manipuri writes that vowel out (ꯑꯃ -> অমা, ꯍꯥꯏꯅ -> হাইনা)
            if ch in FINAL_AA and not (nxt and S.is_mayek_letter_or_mark(nxt)):
                out.append("া")
        elif ch in VSIGN:
            out.append(VSIGN[ch])
        elif ch == S.NUNG:
            out.append("ং")
        elif ch == S.APUN_IYEK:
            out.append("্")
        elif ch in LONSUM_SPECIAL:
            out.append(LONSUM_SPECIAL[ch])
        elif ch in S.FROM_LONSUM:
            inside = bool(nxt) and S.is_mayek_letter_or_mark(nxt)  # followed by a letter, not ꯫ or a digit
            out.append(CONS[S.FROM_LONSUM[ch]] + ("্" if inside and hasanta else ""))
        elif ch in DIGITS:
            out.append(DIGITS[ch])
        elif ch == S.CHEIKHEI:
            out.append("।")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def mayek_to_beng(text: str, hasanta: bool = True) -> str:
    """hasanta=False writes word-internal lonsums as bare consonants, as most Bengali-script
    Manipuri does (থোকপা for ꯊꯣꯛꯄꯥ); the forward transliterator must then parse syllables."""
    import re

    return re.sub("[\uabc0-\uabff]+", lambda m: _word(m.group(0), hasanta), text)
