"""MayekBench v0 task runner for Hugging Face causal LMs (base or chat), CPU or GPU.

Tasks
  sib        SIB-200 topic classification (7 classes), 5-shot, scored by label likelihood
             (acc = sum log-prob, acc_norm = log-prob per label byte)
  sib_shuffled  the same with the letters of every Mayek word in the test sentence shuffled:
             a model that really reads Mayek drops towards chance (1/7); one that guesses from
             surface statistics does not ("does it read Mayek" perturbation test)
  mt_en2mni  English -> Meetei Mayek, 4-shot (FLORES dev demos), greedy; chrF++ on
             FLORES+ devtest (gold: expert transliteration of mni_Beng; falls back to silver when
             FLORES+ is not downloaded), SMOL (gold, written in Mayek), the BPCC held-out pairs
             (human translations) and, when downloaded, IN22-Gen / IN22-Conv (gated; expert
             translations written in Mayek), raw and after orthographic normalization
             (mayek/orthography.py); script_ok = share of outputs that are mostly Meetei Mayek
  mt_mni2en  Meetei Mayek -> English, same data
  math       GSM8K translated to Mayek (data_pipeline/build_math.py), chat format with reasoning,
             accuracy of the \\boxed{} answer (chat / SFT models only)

Language modelling bits-per-byte is in bench/lm_bpb.py.

Usage:
  python -m bench.run_bench --model Qwen/Qwen3.5-2B-Base --tasks sib mt_en2mni --limit 100
  python -m bench.run_bench --model ckpt/sft/final --chat --tasks math mt_en2mni
Results are appended to results/mayekbench.jsonl.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.chat_format import render_prompt  # noqa: E402

MM = os.environ.get("MM_DATA", "/home/user/mm_data")
BENCH = os.path.join(MM, "bench")
SIB_LABELS = ["science/technology", "travel", "politics", "sports", "health", "entertainment", "geography"]


def jl(name):
    return [json.loads(l) for l in open(os.path.join(BENCH, name), encoding="utf-8")]


# prompt strings copied from model cards: name -> (format with {system} and {user}, system text)
CARD_FORMATS = {
    "mishanm": ("<|system|>{system}<|user|>{user}<|assistant|>",  # MISHANM/Manipuri_text_generation_Llama3_8B_instruct
                "You are a Manipuri language expert and linguist, with same knowledge give response in Manipuri language."),
}


class LM:
    def __init__(self, path, device, tokenizer=None, trust_remote_code=False, load_4bit=False, adapter=None):
        from transformers import AutoTokenizer

        from training.cpt import load_model

        self.tok = AutoTokenizer.from_pretrained(tokenizer or adapter or path, trust_remote_code=trust_remote_code)
        self.model = load_model(path, trust_remote_code=trust_remote_code, load_4bit=load_4bit, adapter=adapter)
        if not load_4bit:
            self.model = self.model.to(device)
        self.model.eval()
        self.device = device
        for attr in ("bos", "eos", "pad"):  # some tokenizer files omit special tokens the model config has
            tid = getattr(self.model.config, f"{attr}_token_id", None)
            tid = tid[0] if isinstance(tid, list) else tid
            if getattr(self.tok, f"{attr}_token") is None and tid is not None:
                setattr(self.tok, f"{attr}_token", self.tok.convert_ids_to_tokens(tid))
        self.native_chat = False
        self.stops = ["<|im_end|>"]
        self.mt_prompt = "default"
        self.chat_format, self.system = None, ""

    def chat(self, content: str, think: bool = False) -> str:
        """User turn -> prompt.  Our models use training/chat_format; other groups' models
        (--native-chat) use their own tokenizer's chat template, as they were trained."""
        if self.chat_format:  # a plain prompt string documented on a model card
            return self.chat_format.format(system=self.system, user=content)
        if not self.native_chat:
            return render_prompt([{"role": "user", "content": content}], think=think)
        return self.tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                            add_generation_prompt=True)

    def use_native_chat(self):
        self.native_chat = True
        self.stops = [s for s in ["<|im_end|>", "<end_of_turn>", "<|eot_id|>", "<|end_of_text|>", "</s>", "<|user|>",
                                  self.tok.eos_token] if s]

    @torch.no_grad()
    def loglik(self, context: str, continuations: list[str]) -> list[tuple[float, int]]:
        """Sum log-prob of each continuation given context.  The context is run once; each
        continuation reuses a copy of its cache, so memory stays at a few positions' logits."""
        import copy

        ctx = self.tok.encode(context, add_special_tokens=False)
        x = torch.tensor([ctx], device=self.device)
        with torch.autocast(device_type=self.device, dtype=torch.bfloat16):
            out = self.model(input_ids=x, use_cache=True, logits_to_keep=1)
        last = out.logits[0, -1:].float()
        res = []
        for c in continuations:
            ids = self.tok.encode(c, add_special_tokens=False)
            logits = last
            if len(ids) > 1:
                pkv = copy.deepcopy(out.past_key_values)
                y = torch.tensor([ids[:-1]], device=self.device)
                with torch.autocast(device_type=self.device, dtype=torch.bfloat16):
                    o2 = self.model(input_ids=y, past_key_values=pkv, use_cache=True)
                logits = torch.cat([last, o2.logits[0].float()], 0)
            lp = torch.log_softmax(logits, -1).gather(-1, torch.tensor(ids, device=self.device)[:, None])[:, 0]
            res.append((float(lp.sum()), len(ids)))
        return res

    @torch.no_grad()
    def generate(self, prompts: list[str], max_new: int, stop: list[str], batch: int = 8) -> list[str]:
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        outs = []
        for i in range(0, len(prompts), batch):
            enc = self.tok(prompts[i:i + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            with torch.autocast(device_type=self.device, dtype=torch.bfloat16):
                # stop_strings ends each row at its first stop string (base models otherwise always
                # decode max_new tokens); the text is still cut at the stop string below
                g = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=self.tok.pad_token_id,
                                        stop_strings=stop or None, tokenizer=self.tok)
            for row in g[:, enc["input_ids"].shape[1]:]:
                t = self.tok.decode(row, skip_special_tokens=False)
                for s in stop:
                    t = t.split(s)[0]
                outs.append(t.strip())
        return outs


def shuffle_words(text: str, rng) -> str:
    from mayek.script import MAYEK_WORD_RE

    def sh(m):
        c = list(m.group(0))
        rng.shuffle(c)
        return "".join(c)
    return MAYEK_WORD_RE.sub(sh, text)


def task_sib(lm: LM, limit=None, shots=5, chat=False, perturb=False):
    train, test = jl("sib200_train.jsonl"), jl("sib200_test.jsonl")[:limit]
    rng, prng = random.Random(0), random.Random(1)
    head = "Topic classification of Manipuri sentences. Topics: " + ", ".join(SIB_LABELS) + ".\n\n"
    acc = accn = 0
    for r in test:
        demos = rng.sample(train, shots)
        ctx = head + "".join(f"Sentence: {d['mni_mtei']}\nTopic: {d['category']}\n\n" for d in demos)
        sent = shuffle_words(r["mni_mtei"], prng) if perturb else r["mni_mtei"]
        ctx += f"Sentence: {sent}\nTopic:"
        if chat:
            ctx = lm.chat(ctx)
        scores = lm.loglik(ctx, [" " + l for l in SIB_LABELS])
        s = [x[0] for x in scores]
        sn = [x[0] / len(l.encode()) for x, l in zip(scores, SIB_LABELS)]
        acc += SIB_LABELS[s.index(max(s))] == r["category"]
        accn += SIB_LABELS[sn.index(max(sn))] == r["category"]
    k = "sib_shuffled" if perturb else "sib"
    return {f"{k}_acc": acc / len(test), f"{k}_acc_norm": accn / len(test), f"{k}_n": len(test)}


def _chrf(hyps, refs):
    from sacrebleu.metrics import CHRF

    return CHRF(word_order=2).corpus_score(hyps, [refs]).score


def mt_sets(limit=None):
    """(name, rows) of every MT test set; rows[:limit] is the same subset for every system."""
    sets = [("flores", jl("flores_devtest.jsonl")), ("smol", jl("smol.jsonl"))]
    bp = os.path.join(MM, "parallel", "bpcc_test.jsonl")
    if os.path.exists(bp):
        sets.append(("bpcc", [{"en": r["en"], "mni_mtei": r["mni"]} for r in map(json.loads, open(bp, encoding="utf-8"))]))
    for name in ("in22_gen", "in22_conv"):  # gated (ai4bharat/IN22-*), gold Mayek; see bench/build_eval_sets.py
        if os.path.exists(os.path.join(MM, "bench", f"{name}.jsonl")):
            sets.append((name.replace("_", ""), jl(f"{name}.jsonl")))
    return [(n, rows[:limit]) for n, rows in sets]


def mt_scores(direction: str, set_name: str, hyps: list[str], refs: list[str]) -> dict:
    res = {f"mt_{direction}_{set_name}_chrf": _chrf(hyps, refs)}
    if direction == "en2mni":
        from mayek.orthography import normalize_orthography as no
        from mayek.script import mayek_purity

        res[f"mt_{direction}_{set_name}_chrf_norm"] = _chrf([no(h) for h in hyps], [no(r) for r in refs])
        res[f"mt_{direction}_{set_name}_script_ok"] = sum(mayek_purity(h) >= 0.8 for h in hyps) / max(1, len(hyps))
        from mayek.script import dominant_script

        beng = sum(dominant_script(h) == "Beng" for h in hyps) / max(1, len(hyps))
        if beng > 0.2:  # a system that writes Manipuri in Bengali script: also score it after our
            from mayek.translit import beng_to_mayek  # Bengali->Mayek transliterator (benefit of the doubt)

            res[f"mt_{direction}_{set_name}_bengali_share"] = beng
            res[f"mt_{direction}_{set_name}_chrf_translit"] = _chrf([beng_to_mayek(h) for h in hyps], refs)
    res[f"mt_{direction}_{set_name}_n"] = len(hyps)
    res[f"mt_{direction}_{set_name}_sample"] = hyps[:2]
    return res


def task_mt(lm: LM, direction: str, limit=None, chat=False, batch=8):
    demos = sorted(jl("flores_dev.jsonl"), key=lambda r: abs(len(r["en"]) - 100))[:4]
    src_k, tgt_k = ("en", "mni_mtei") if direction == "en2mni" else ("mni_mtei", "en")
    names = {"en": "English", "mni_mtei": "Manipuri (Meetei Mayek)"}
    res = {}
    for set_name, rows in mt_sets(limit):
        if chat and lm.mt_prompt == "sarvam":  # Sarvam-Translate's documented format (model card)
            lang = "Manipuri" if tgt_k == "mni_mtei" else "English"
            prompts = [lm.tok.apply_chat_template([{"role": "system", "content": f"Translate the text below to {lang}."},
                                                   {"role": "user", "content": r[src_k]}],
                                                  tokenize=False, add_generation_prompt=True) for r in rows]
            stop = lm.stops
        elif chat:
            instr = f"Translate the following {names[src_k]} text into {names[tgt_k]}. Output only the translation."
            prompts = [lm.chat(f"{instr}\n\n{r[src_k]}") for r in rows]
            stop = lm.stops
        else:
            shot = "".join(f"{names[src_k]}: {d[src_k]}\n{names[tgt_k]}: {d[tgt_k]}\n\n" for d in demos)
            prompts = [shot + f"{names[src_k]}: {r[src_k]}\n{names[tgt_k]}:" for r in rows]
            stop = ["\n", "<|endoftext|>", "<|im_end|>"]
        max_new = 256 if tgt_k == "en" else 192  # extended tokenizers need fewer; base Qwen needs ~14 tok/word
        hyps = lm.generate(prompts, max_new, stop, batch=batch)
        res.update(mt_scores(direction, set_name, hyps, [r[tgt_k] for r in rows]))
    return res


def task_math(lm: LM, limit=None, max_new=1024, batch=8):
    from training.rewards import answers_match, extract_answer

    p = os.path.join(MM, "math", "gsm8k_mni_test.jsonl")
    if not os.path.exists(p):
        return {"math_error": "run data_pipeline/build_math.py first"}
    from data_pipeline.build_math import BOXED_INSTR

    rows = [json.loads(l) for l in open(p, encoding="utf-8")][:limit]
    prompts = [render_prompt([{"role": "user", "content": f"{r['question_mni']}\n\n{BOXED_INSTR}"}]) for r in rows]
    outs = lm.generate(prompts, max_new, ["<|im_end|>"], batch=batch)
    ok = [answers_match(extract_answer(o + "<|im_end|>"), r["answer"]) for o, r in zip(outs, rows)]
    return {"math_acc": sum(ok) / max(1, len(ok)), "math_n": len(ok)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--tasks", nargs="*", default=["sib", "sib_shuffled", "mt_en2mni", "mt_mni2en"])
    ap.add_argument("--chat", action="store_true", help="use the chat format (instruct / SFT models)")
    ap.add_argument("--native-chat", action="store_true", help="with --chat: the model's own chat template (other groups' models)")
    ap.add_argument("--chat-format", choices=sorted(CARD_FORMATS), default=None,
                    help="a prompt format documented on a model card (for models without a usable chat template)")
    ap.add_argument("--mt-prompt", choices=["default", "sarvam"], default="default",
                    help="sarvam: Sarvam-Translate's documented system prompt (with --chat --native-chat)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--trust-remote-code", action="store_true", help="needed for e.g. sarvamai/sarvam-30b")
    ap.add_argument("--load-4bit", action="store_true", help="bitsandbytes NF4 (large baselines on one GPU)")
    ap.add_argument("--adapter", default=None, help="PEFT LoRA repo to merge into --model (other groups' fine-tunes)")
    ap.add_argument("--name", default=None, help="label for the results row (default: --adapter or --model)")
    ap.add_argument("--out", default="results/mayekbench.jsonl")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lm = LM(args.model, device, args.tokenizer, args.trust_remote_code, args.load_4bit, args.adapter)
    if args.native_chat:
        lm.use_native_chat()
    lm.mt_prompt = args.mt_prompt
    if args.chat_format:
        lm.use_native_chat()  # the model's own stop tokens
        lm.chat_format, lm.system = CARD_FORMATS[args.chat_format]
    res = {"model": args.name or args.adapter or args.model, "chat": args.chat, "limit": args.limit}
    t0 = time.time()
    for t in args.tasks:
        if t in ("sib", "sib_shuffled"):
            res.update(task_sib(lm, args.limit, chat=args.chat, perturb=t == "sib_shuffled"))
        elif t in ("mt_en2mni", "mt_mni2en"):
            res.update(task_mt(lm, t[3:], args.limit, chat=args.chat, batch=args.batch))
        elif t == "math":
            res.update(task_math(lm, args.limit, batch=args.batch))
        print(json.dumps({k: v for k, v in res.items()}, ensure_ascii=False), flush=True)
    res["seconds"] = round(time.time() - t0)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
