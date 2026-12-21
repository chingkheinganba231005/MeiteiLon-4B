"""Transliterator accuracy against human Meetei Mayek: FLORES+ mni_Beng -> ours vs. FLORES+ mni_Mtei.

FLORES+ devtest `mni_Mtei` is a manual transliteration of devtest `mni_Beng` (checked by a second
annotator), so it is a gold reference for Bengali -> Mayek conversion of the same wording. The
`dev` split in `mni_Mtei` was contributed separately (IndicTrans2 project); it is reported too.

The Bengali side goes through exactly the corpus pipeline (`build_corpus._process_beng` steps:
legacy-font repair, AU restoration, transliteration).

Usage:  python -m bench.translit_gold            (needs the gated openlanguagedata/flores_plus)
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench.translit_roundtrip import make, scores  # noqa: E402
from mayek import script as S  # noqa: E402
from mayek.orthography import normalize_orthography  # noqa: E402

MM = os.environ.get("MM_DATA", "/home/user/mm_data")
FLORES = os.path.join(MM, "raw", "openlanguagedata__flores_plus")


def load_pairs(split: str):
    def rd(lang):
        rows = [json.loads(l) for l in open(os.path.join(FLORES, split, f"{lang}.jsonl"), encoding="utf-8")]
        return {r["id"]: r["text"] for r in rows}
    b, m = rd("mni_Beng"), rd("mni_Mtei")
    ids = sorted(set(b) & set(m))
    return [b[i] for i in ids], [m[i] for i in ids]


def pipeline(variant):
    from mayek.beng_repair import AuRestorer, repair

    tr = make(variant)
    au = AuRestorer(pickle.load(open(os.path.join(MM, "work", "au_lexicon.pkl"), "rb")))

    def run(text):
        r = repair(text)
        if "ৌ" not in r:
            r = au(r)
        return tr(r)
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="*", default=["devtest", "dev"])
    ap.add_argument("--variants", nargs="*", default=["rules", "lexicon", "full"])
    ap.add_argument("--out", default="results/translit_gold_flores.json")
    args = ap.parse_args()
    res = {}
    for sp in args.splits:
        beng, refs = load_pairs(sp)
        refs = [S.normalize(r) for r in refs]
        for v in args.variants:
            run = pipeline(v)
            hyps = [S.normalize(run(b)) for b in beng]
            cer, wer = scores(zip(hyps, refs))
            ncer, nwer = scores((normalize_orthography(h), normalize_orthography(r)) for h, r in zip(hyps, refs))
            errs = Counter()
            for h, r in zip(hyps, refs):
                hw, rw = h.split(), r.split()
                if len(hw) == len(rw):
                    errs.update((a, b) for a, b in zip(hw, rw) if a != b)
            res[f"{sp}/{v}"] = {"cer": round(cer, 2), "wer": round(wer, 2), "cer_norm": round(ncer, 2),
                                "wer_norm": round(nwer, 2), "sentences": len(refs),
                                "top_errors": [f"{a} <- {b} x{n}" for (a, b), n in errs.most_common(25)]}
            print(sp, v, {k: x for k, x in res[f"{sp}/{v}"].items() if k != "top_errors"}, flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
