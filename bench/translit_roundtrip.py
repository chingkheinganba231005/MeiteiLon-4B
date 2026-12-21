"""Transliterator accuracy against human Mayek spellings via a round trip (no gated data needed).

The gold check against human transliteration is bench/translit_gold.py.

native Mayek --mayek/reverse.py--> Bengali-script Manipuri --mayek/translit.py--> Mayek
CER/WER compare the result with the original text.  The Bengali side is "clean" (no legacy font
damage) and spelled as Bengali-script Manipuri is normally printed (no word-internal hasanta; pass
--hasanta for the easier v1/v2 setting), so this isolates the transliterator's *decisions*: coda vs onset,
lonsum vs apun, ꯏ vs ꯢ, NUNG vs NGOU LONSUM, final consonants.  Scores are reported raw and after
orthographic normalization (mayek/orthography.py), which forgives the two coexisting conventions.

Usage:  python -m bench.translit_roundtrip [--data native-test smol] [--variants rules lexicon full]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench.lm_bpb import load_eval_docs  # noqa: E402
from mayek import script as S  # noqa: E402
from mayek.charlm import CharNgramLM  # noqa: E402
from mayek.orthography import normalize_orthography  # noqa: E402
from mayek.reverse import mayek_to_beng  # noqa: E402
from mayek.translit import Transliterator  # noqa: E402

MM = os.environ.get("MM_DATA", "/home/user/mm_data")


def make(variant):
    work = os.path.join(MM, "work")
    if variant == "rules":
        return Transliterator()
    lex = pickle.load(open(os.path.join(work, "translit_lexicon.pkl"), "rb"))
    if variant == "lexicon":
        return Transliterator(lexicon=lex)
    lm = CharNgramLM.load(os.path.join(work, "translit_charlm.pkl"))
    return Transliterator(lexicon=lex, charlm=lm, charlm_margin=1.0)


def scores(pairs):
    from rapidfuzz.distance import Levenshtein

    ce = cn = we = wn = 0
    for hyp, ref in pairs:
        ce += Levenshtein.distance(hyp, ref)
        cn += len(ref)
        hw, rw = hyp.split(), ref.split()
        we += Levenshtein.distance(hw, rw)
        wn += len(rw)
    return 100 * ce / max(1, cn), 100 * we / max(1, wn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="*", default=["native-test", "smol"])
    ap.add_argument("--variants", nargs="*", default=["rules", "lexicon", "full"])
    ap.add_argument("--max-docs", type=int, default=None)
    ap.add_argument("--out", default="results/translit_roundtrip.json")
    ap.add_argument("--hasanta", action="store_true",
                    help="write word-internal hasanta in the Bengali (easier, unrealistic; v1/v2 numbers used it)")
    args = ap.parse_args()
    res = {}
    for d in args.data:
        refs = [S.normalize(x) for x in load_eval_docs(d, args.max_docs)]
        beng = [mayek_to_beng(r, hasanta=args.hasanta) for r in refs]
        for v in args.variants:
            tr = make(v)
            hyps = [S.normalize(tr(b)) for b in beng]
            cer, wer = scores(zip(hyps, refs))
            ncer, nwer = scores((normalize_orthography(h), normalize_orthography(r)) for h, r in zip(hyps, refs))
            errs = Counter()
            for h, r in zip(hyps, refs):
                hw, rw = h.split(), r.split()
                if len(hw) == len(rw):
                    errs.update((a, b) for a, b in zip(hw, rw) if a != b)
            res[f"{d}/{v}"] = {"cer": round(cer, 2), "wer": round(wer, 2), "cer_norm": round(ncer, 2),
                               "wer_norm": round(nwer, 2), "docs": len(refs),
                               "top_errors": [f"{a} <- {b} x{n}" for (a, b), n in errs.most_common(15)]}
            print(d, v, {k: x for k, x in res[f"{d}/{v}"].items() if k != "top_errors"}, flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
