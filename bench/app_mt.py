"""Translation the way the apps run it: the app's own instruction, greedy decoding, repetition penalty 1.1.

The MayekBench translation scores (bench/run_bench.py) use single sentences. People paste whole paragraphs
into the app, so this adds a paragraph test:
  sentence   FLORES+ devtest, single sentences (rows 0..n)
  smol       SMOL, gold sentences written directly in Mayek (rows 0..n)
  paragraph  three consecutive FLORES+ devtest sentences pasted as one text (from row 500 on)
Each set runs English -> Meitei Mayek and Meitei Mayek -> English, as the app's two directions.

Reported per set and direction: chrF++ against the gold text, the share of outputs that are complete (at
least 60% of the reference length, so whole sentences were not dropped) and the share in the right script.
The training data never contains these sentences (8-gram decontamination, docs/DATA_CARD.md §4).

  python -m bench.app_mt --backend hf --model CKPT --name v4 --out results/app_mt_v4.json
  python -m bench.app_mt --backend llamacpp --url http://127.0.0.1:8080 --name v3-q4 --out results/app_mt_v3_q4.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench.mayekqa import BLOCK, complete_hf, complete_llamacpp, load_block  # noqa: E402
from mayek import script as S  # noqa: E402
from training.chat_format import render_prompt  # noqa: E402

MM = os.environ.get("MM_DATA", "/home/user/mm_data")
# deploy/web/app.js, deploy/server/app.py and apps/mobile/src/text.ts all send this instruction
LANG = {"en": "English", "mni": "Manipuri (Meetei Mayek)"}
MAX_NEW = 300   # the apps' limit for a translation


def app_instruction(src: str, tgt: str) -> str:
    return f"Translate the following {LANG[src]} text into {LANG[tgt]}. Output only the translation."


def app_prompt(text: str, src: str, tgt: str) -> str:
    return render_prompt([{"role": "user", "content": f"{app_instruction(src, tgt)}\n\n{text}"}], think=False)


def _jl(name: str) -> list[dict]:
    return [json.loads(l) for l in open(os.path.join(MM, "bench", name), encoding="utf-8")]


def test_sets(n_sent: int = 100, n_par: int = 40, par_start: int = 500) -> dict[str, list[dict]]:
    flores = _jl("flores_devtest.jsonl")
    sets = {"sentence": [{"en": r["en"], "mni": r["mni_mtei"]} for r in flores[:n_sent]],
            "smol": [{"en": r["en"], "mni": r["mni_mtei"]} for r in _jl("smol.jsonl")[:n_sent]]}
    par = []
    for i in range(par_start, min(len(flores), par_start + 3 * n_par), 3):
        g = flores[i:i + 3]
        par.append({"en": " ".join(r["en"] for r in g), "mni": " ".join(r["mni_mtei"] for r in g)})
    sets["paragraph"] = par
    return sets


def score(hyps: list[str], refs: list[str], tgt: str) -> dict:
    from sacrebleu.metrics import CHRF

    chrf = CHRF(word_order=2).corpus_score(hyps, [refs]).score
    complete = sum(len(h) >= 0.6 * len(r) for h, r in zip(hyps, refs)) / len(refs)
    if tgt == "mni":
        script = sum(S.mayek_purity(h) >= 0.8 for h in hyps) / len(hyps)
    else:
        script = sum(not any("\uABC0" <= c <= "\uABFF" for c in h) and h.strip() != "" for h in hyps) / len(hyps)
    return {"chrf": round(chrf, 1), "complete": round(100 * complete, 1), "right_script": round(100 * script, 1),
            "n": len(refs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["hf", "llamacpp"], required=True)
    ap.add_argument("--model", help="HF model path or repo (hf backend)")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="llama.cpp server (llamacpp backend)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-sent", type=int, default=100)
    ap.add_argument("--n-par", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--repeat-penalty", type=float, default=1.1, help="the apps use 1.1")
    ap.add_argument("--block", nargs="?", const=BLOCK, default=None,
                    help="block the misspelt-word tokens like the apps (default list: tokenizer/misspelt_tokens.json)")
    a = ap.parse_args()

    sets = test_sets(a.n_sent, a.n_par)
    jobs = [(name, src, tgt, r) for name, rows in sets.items() for src, tgt in (("en", "mni"), ("mni", "en"))
            for r in rows]
    prompts = [app_prompt(r[src], src, tgt) for _, src, tgt, r in jobs]
    t0 = time.time()
    if a.backend == "hf":
        hyps = complete_hf(prompts, a.model, MAX_NEW, a.batch, a.adapter, a.repeat_penalty, load_block(a.block))
    else:
        hyps = complete_llamacpp(prompts, a.url, MAX_NEW, a.repeat_penalty, load_block(a.block))
    from bench.mayekqa import misspelt
    from data_pipeline.spelling import default_speller
    speller = default_speller()
    report, samples = {}, {}
    for name in sets:
        for src, tgt in (("en", "mni"), ("mni", "en")):
            k = [i for i, (n, s, _, _) in enumerate(jobs) if n == name and s == src]
            key = f"{name}_{src}2{tgt}"
            report[key] = score([hyps[i] for i in k], [jobs[i][3][tgt] for i in k], tgt)
            if tgt == "mni":   # lonsum letters written as full consonants, ꯌ for ꯏ
                report[key].update(misspelt(speller, [hyps[i] for i in k]))
            samples[key] = [{"src": jobs[i][3][src], "out": hyps[i], "ref": jobs[i][3][tgt]} for i in k[:3]]
    name = a.name or a.model or a.url
    out = {"model": name, "repeat_penalty": a.repeat_penalty, "blocked_tokens": len(load_block(a.block) or []),
           "seconds": round(time.time() - t0), "scores": report, "samples": samples}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({name: report}, indent=1))


if __name__ == "__main__":
    main()
