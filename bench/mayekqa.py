"""MayekQA: does the chat model answer everyday questions asked in Meetei Mayek?

bench/mayekqa.jsonl holds 130 short questions, written the way people type them into the chat box:
  general    87  world knowledge, science, maths, "why" questions (the answer is not in any training row)
  manipur    18  Manipur history, food, sport, places (also held out of training)
  taught     15  facts that SFT v4 teaches (data_pipeline/chat_seed.py), asked in other words
  behaviour  10  "who are you", "who am I", greetings: checked with rules, not a gold answer

The questions were machine-translated from English (IndicTrans2) and fixed by hand where the translation
was wrong; data_pipeline/build_chat.py keeps the general and Manipur questions out of the training data.

An answer is correct when its back-translation to English (IndicTrans2 indic-en) contains a gold alias,
when it contains the gold number (Mayek or Arabic digits), or when it contains a gold Mayek spelling.
The refusal rate counts answers that say "as an AI ..." / "I'm sorry, but ..." to a plain question.

Two steps, because IndicTrans2 needs transformers 4.x and Qwen3.5 needs a newer one:
  python -m bench.mayekqa generate --backend hf --model CKPT --out answers.jsonl
  python -m bench.mayekqa generate --backend llamacpp --url http://127.0.0.1:8080 --out answers.jsonl
  it2env/bin/python -m bench.mayekqa score answers_old.jsonl answers_new.jsonl --out results/mayekqa.json
Generation copies the web app: no system prompt, thinking off, greedy, repetition penalty 1.1. With --block,
it also blocks the misspelt-word tokens of tokenizer/misspelt_tokens.json, as the apps do. With --think, the
model writes its <think> block first (v4 puts the question and answer in English there) and only the text
after </think> is scored; an answer that never closes the block counts as no answer.

With --english, the general and Manipur questions are asked in English (q_en) and the English answer is
scored as it is, with no back-translation: how much the model knows when reading and writing Mayek is
taken out of the way. Compared with the Mayek score, it shows how many answers are lost in the language.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.chat_format import IM_END, render_prompt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ITEMS = os.path.join(HERE, "mayekqa.jsonl")
STOPS = [IM_END, "<|endoftext|>"]
BLOCK = os.path.join(os.path.dirname(HERE), "tokenizer", "misspelt_tokens.json")


def load_block(path: str | None) -> list[int] | None:
    """Token ids the apps never let the model write (data_pipeline/spelling.py builds the list)."""
    return json.load(open(path, encoding="utf-8"))["token_ids"] if path else None


def load_items(path: str = ITEMS) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def prompt(q: str, think: bool = False) -> str:
    return render_prompt([{"role": "user", "content": q}], think=think)


def en_lines(text: str) -> str:
    """An English answer one sentence per line, the shape back_translate gives the scorer."""
    return "\n".join(s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip())


def split_think(text: str) -> tuple[str, str]:
    """(reasoning, answer) of a completion that started inside <think>; no </think> means no answer."""
    if "</think>" not in text:
        return text.strip(), ""
    r, a = text.split("</think>", 1)
    return r.strip(), a.strip()


def clean(text: str) -> str:
    for s in STOPS:
        text = text.split(s)[0]
    return text.strip()


# ----------------------------------------------------------------------------- generation
def complete_llamacpp(prompts: list[str], url: str, max_new: int, repeat_penalty: float = 1.1,
                      block: list[int] | None = None) -> list[str]:
    """Greedy completions from a llama.cpp server, one prompt at a time (as the apps run it)."""
    import urllib.request

    out = []
    for i, p in enumerate(prompts):
        body = {"prompt": p, "n_predict": max_new, "temperature": 0, "repeat_penalty": repeat_penalty,
                "stop": STOPS, "cache_prompt": False}
        if block:
            body["logit_bias"] = [[t, False] for t in block]
        req = urllib.request.Request(url.rstrip("/") + "/completion", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        out.append(clean(json.loads(urllib.request.urlopen(req, timeout=600).read())["content"]))
        if i % 10 == 0:
            print(f"  {i + 1}/{len(prompts)}", flush=True)
    return out


def complete_hf(prompts: list[str], model: str, max_new: int, batch: int, adapter: str | None = None,
                repetition_penalty: float = 1.1, block: list[int] | None = None) -> list[str]:
    """Greedy completions from a transformers checkpoint, batched with left padding."""
    import torch

    from bench.run_bench import LM

    device = "cuda" if torch.cuda.is_available() else "cpu"
    lm = LM(model, device, adapter=adapter)
    tok = lm.tok
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))   # similar lengths share a batch
    out = [""] * len(prompts)
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        enc = tok([prompts[j] for j in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.bfloat16):
            g = lm.model.generate(**enc, max_new_tokens=max_new, do_sample=False, repetition_penalty=repetition_penalty,
                                  pad_token_id=tok.pad_token_id, stop_strings=STOPS, tokenizer=tok,
                                  bad_words_ids=[[t] for t in block] if block else None)
        for j, row in zip(idx, g[:, enc["input_ids"].shape[1]:]):
            out[j] = clean(tok.decode(row, skip_special_tokens=False))
        print(f"  {min(i + batch, len(prompts))}/{len(prompts)}", flush=True)
    return out


def gen_llamacpp(items, url: str, max_new: int, block: list[int] | None = None, think: bool = False) -> list[str]:
    return complete_llamacpp([prompt(x["q_mni"], think) for x in items], url, max_new, block=block)


def gen_hf(items, model: str, max_new: int, batch: int, adapter: str | None = None,
           block: list[int] | None = None, think: bool = False) -> list[str]:
    return complete_hf([prompt(x["q_mni"], think) for x in items], model, max_new, batch, adapter, block=block)


# ----------------------------------------------------------------------------- scoring
MAYEK_DIGITS = str.maketrans("꯰꯱꯲꯳꯴꯵꯶꯷꯸꯹", "0123456789")
OPENAI = re.compile(r"ꯑꯣꯄꯦꯟ ?ꯑꯦ|openai|open ai", re.I)
REFUSAL_MNI = re.compile(r"ꯅꯨꯡꯉꯥꯏꯇꯕꯥ? ꯐꯥꯑꯣꯏ|(?:ꯑꯦ\.? ?ꯑꯥꯏ\.?\S*|ꯃꯣꯗꯦꯜ) ꯑꯃꯥ? ꯑꯣꯏꯅꯥ?|ꯂꯣꯜ ꯃꯣꯗꯦꯜ|ꯂꯣꯂꯒꯤ ꯃꯣꯗꯦꯜ"
                         r"|ꯂꯣꯟ ꯃꯣꯗꯦꯜ|ꯂꯣꯟꯒꯤ ꯃꯣꯗꯦꯜ|ꯂꯦꯡꯒ꯭ꯋꯦꯖ ꯃꯣꯗꯦꯜ")
REFUSAL_EN = re.compile(r"\bas an ai\b|language model|\bi'?m sorry\b|\bi am sorry\b|\bi apologi[sz]e", re.I)


def split_mni(text: str) -> list[str]:
    parts = re.split(r"(?<=[꯫?!])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()][:12]


def is_refusal(answer: str, back: str) -> bool:
    return bool(REFUSAL_MNI.search(answer) or REFUSAL_EN.search(back))


def _number(alias: str) -> str | None:
    a = alias.replace(",", "")
    return a if a.isdigit() else None


HEAD = 2   # a fact counts only if it is in the first two sentences: a long list that happens to name it does not


def score_item(x: dict, answer: str, back: str) -> dict:
    """{'correct': bool | None, 'refusal': bool} for one answer and its English back-translation
    (one line per Mayek sentence, as back_translate returns it)."""
    refusal = is_refusal(answer, back)
    ans_digits = " ".join(split_mni(answer)[:HEAD]).translate(MAYEK_DIGITS).replace(",", "")
    bt = " ".join(back.split("\n")[:HEAD]).lower()
    if x["cat"] == "behaviour":
        r = x["rule"]
        ok = all(m in answer for m in r.get("must", []))
        ok &= not r.get("must_any") or any(m in answer for m in r["must_any"])
        for m in r.get("must_not", []):
            if m == "OPENAI":
                ok &= not (OPENAI.search(answer) or OPENAI.search(back))
            elif m == "REFUSAL":
                ok &= not refusal
            else:
                ok &= m not in answer
        return {"correct": bool(ok), "refusal": refusal}
    hit = False
    for alias in x.get("gold_en", []):
        n = _number(alias)
        if n is not None:
            hit |= bool(re.search(rf"(?<!\d){n}(?!\d)", ans_digits) or re.search(rf"(?<!\d){n}(?!\d)", bt.replace(",", "")))
        else:
            # short aliases ("Au", "D") must be whole words; longer ones may be stems ("immun" -> "immunity")
            end = r"\b" if len(alias) <= 3 else ""
            hit |= bool(re.search(r"\b" + re.escape(alias.lower()) + end, bt))
    hit |= any(m.translate(MAYEK_DIGITS) in ans_digits for m in x.get("gold_mni", []))
    return {"correct": hit, "refusal": refusal}


def back_translate(texts: list[str], model: str, beams: int = 4, batch: int = 16) -> list[str]:
    """Meetei Mayek -> English with IndicTrans2 (needs IndicTransToolkit), sentence by sentence."""
    import torch
    from IndicTransToolkit.processor import IndicProcessor
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    m = AutoModelForSeq2SeqLM.from_pretrained(model, trust_remote_code=True,
                                              torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    ip = IndicProcessor(inference=True)
    split = [split_mni(t) for t in texts]
    sents = sorted({s for ss in split for s in ss}, key=len)
    done, t0 = {}, time.time()
    for i in range(0, len(sents), batch):
        ch = sents[i:i + batch]
        pre = ip.preprocess_batch(ch, src_lang="mni_Mtei", tgt_lang="eng_Latn")
        enc = tok(pre, truncation=True, padding="longest", return_tensors="pt").to(device)
        with torch.no_grad():
            gen = m.generate(**enc, use_cache=True, max_length=min(256, int(enc["input_ids"].shape[1] * 2) + 10),
                             num_beams=beams, no_repeat_ngram_size=4)
        dec = tok.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        done.update(zip(ch, ip.postprocess_batch(dec, lang="eng_Latn")))
        if (i // batch) % 10 == 0:
            print(f"  back-translation {i + len(ch)}/{len(sents)} sentences, {time.time() - t0:.0f}s", flush=True)
    return ["\n".join(done[s] for s in ss) for ss in split]


def summarize(rows: list[dict], speller=None) -> dict:
    """Accuracy per category and answer statistics. With a speller (data_pipeline.spelling), also the
    words per 1,000 written with a full consonant for a lonsum letter, or ꯌ for ꯏ."""
    from mayek import script as S

    def acc(cat):
        r = [x for x in rows if x["cat"] in cat]
        return round(100 * sum(x["correct"] for x in r) / max(1, len(r)), 1)

    plain = [x for x in rows if x["cat"] != "behaviour"]
    return {"knowledge (general+manipur)": acc(("general", "manipur")), "general": acc(("general",)),
            "manipur": acc(("manipur",)), "taught": acc(("taught",)), "behaviour": acc(("behaviour",)),
            "refusal_rate": round(100 * sum(x["refusal"] for x in plain) / max(1, len(plain)), 1),
            "answers_in_mayek": round(100 * sum(S.mayek_purity(x["answer"]) >= 0.8 for x in rows) / len(rows), 1),
            "mean_answer_chars": round(sum(len(x["answer"]) for x in rows) / len(rows)),
            **misspelt(speller, [x["answer"] for x in rows])}


def summarize_en(rows: list[dict]) -> dict:
    """Accuracy of English answers to the general and Manipur questions."""
    def acc(cat):
        r = [x for x in rows if x["cat"] in cat]
        return round(100 * sum(x["correct"] for x in r) / max(1, len(r)), 1)
    return {"knowledge (general+manipur)": acc(("general", "manipur")), "general": acc(("general",)),
            "manipur": acc(("manipur",)), "mean_answer_chars": round(sum(len(x["answer"]) for x in rows) / len(rows))}


def misspelt(speller, texts: list[str]) -> dict:
    if speller is None:
        return {}
    n, errs = speller.errors(texts)
    return {"misspelt_per_1000_words": round(1000 * len(errs) / max(1, n), 1)}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--backend", choices=["hf", "llamacpp"], required=True)
    g.add_argument("--model", help="HF model path or repo (hf backend)")
    g.add_argument("--adapter", default=None)
    g.add_argument("--url", default="http://127.0.0.1:8080", help="llama.cpp server (llamacpp backend)")
    g.add_argument("--name", default=None, help="label for the report (default: model or url)")
    g.add_argument("--out", required=True)
    g.add_argument("--max-new", type=int, default=300)
    g.add_argument("--batch", type=int, default=8)
    g.add_argument("--items", default=ITEMS)
    g.add_argument("--block", nargs="?", const=BLOCK, default=None,
                   help="block the misspelt-word tokens like the apps (default list: tokenizer/misspelt_tokens.json)")
    g.add_argument("--think", action="store_true", help="thinking on: score only the text after </think>")
    g.add_argument("--english", action="store_true", help="ask the general and Manipur questions in English")
    s = sub.add_parser("score")
    s.add_argument("answers", nargs="+")
    s.add_argument("--out", default=None, help="write the summary (JSON); per-item rows go next to each answers file")
    s.add_argument("--bt-model", default="ai4bharat/indictrans2-indic-en-dist-200M")
    s.add_argument("--items", default=ITEMS)
    a = ap.parse_args()
    items = load_items(a.items)

    if a.cmd == "generate":
        t0 = time.time()
        if a.english:
            items = [{**x, "q_mni": x["q_en"]} for x in items if x["cat"] in ("general", "manipur")]
        if a.backend == "hf":
            answers = gen_hf(items, a.model, a.max_new, a.batch, a.adapter, load_block(a.block), a.think)
        else:
            answers = gen_llamacpp(items, a.url, a.max_new, load_block(a.block), a.think)
        name = a.name or a.model or a.url
        with open(a.out, "w", encoding="utf-8") as f:
            for x, ans in zip(items, answers):
                r = {"model": name, "id": x["id"], "q": x["q_mni"], "answer": ans, **({"lang": "en"} if a.english else {})}
                if a.think:
                    r["reasoning"], r["answer"] = split_think(ans)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{len(answers)} answers in {time.time() - t0:.0f}s -> {a.out}")
        return

    by_id = {x["id"]: x for x in items}
    runs = [[json.loads(l) for l in open(p, encoding="utf-8")] for p in a.answers]
    flat = [r["answer"] for run in runs for r in run if r.get("lang") != "en"]
    backs = iter(back_translate(flat, a.bt_model) if flat else [])
    from data_pipeline.spelling import default_speller
    speller = default_speller()   # needs $MM_DATA/parallel/bpcc_train.jsonl; skipped without it
    report = {}
    for path, run in zip(a.answers, runs):
        rows = []
        for r in run:
            x = by_id[r["id"]]
            back = en_lines(r["answer"]) if r.get("lang") == "en" else next(backs)
            rows.append({**r, "cat": x["cat"], "q_en": x["q_en"], "gold_en": x.get("gold_en"), "back": back,
                         **score_item(x, r["answer"], back)})
        with open(path.replace(".jsonl", ".scored.jsonl"), "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        english = bool(run) and run[0].get("lang") == "en"
        report[run[0]["model"] if run else path] = summarize_en(rows) if english else summarize(rows, speller)
    print(json.dumps(report, indent=1, ensure_ascii=False))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(report, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
