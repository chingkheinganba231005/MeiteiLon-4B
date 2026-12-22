"""Is v4 losing words in decoding? The dose test's 415 words (dose_test.json), each translated alone, as in
pilots/eval_dose.py, under different decoding.

For 161 of the 359 words v4 got wrong in the dose test, v4 itself (bf16) gives the right spelling a higher
probability than the word it wrote. That can come from the app's settings (Q4_K_M weights, the blocked
misspelt tokens, repetition penalty 1.1) or from greedy decoding itself, which takes the likeliest next
token and can lose the likeliest word. This tells them apart.

  python pilots/eval_decoding.py server URL OUT.json   # llama.cpp: blocked tokens and penalty on and off
  python pilots/eval_decoding.py hf OUT.json [ADAPTER] # bf16 weights: greedy, and four beams
A word is right as in the dose test; "first" counts only the first Mayek word of the answer.
"""
import json
import sys

from paths import OUT, V4_HF
from data_pipeline.glossary import MNI_WORD, SUFFIXES

PROMPT = "Translate into Manipuri (Meetei Mayek):\n\n{}"
MAX_NEW = 16


def right(answer, mni, first=False):
    ws = MNI_WORD.findall(answer)[:1] if first else MNI_WORD.findall(answer)
    return any(w == mni or (w.startswith(mni) and w[len(mni):] in SUFFIXES) for w in ws)


def tally(T, answers):
    return {"right": sum(right(a, x["mni"]) for x, a in zip(T, answers)),
            "first": sum(right(a, x["mni"], True) for x, a in zip(T, answers)), "n": len(T)}


def server(url, out):
    from bench.mayekqa import BLOCK, complete_llamacpp, load_block, render_prompt
    T = json.load(open(OUT / "dose_test.json", encoding="utf-8"))
    prompts = [render_prompt([{"role": "user", "content": PROMPT.format(x["en"])}], think=False) for x in T]
    block = load_block(BLOCK)
    res, answers = {}, {}
    for name, b, rp in (("app", block, 1.1), ("no_block", None, 1.1), ("no_penalty", block, 1.0), ("neither", None, 1.0)):
        answers[name] = complete_llamacpp(prompts, url, MAX_NEW, repeat_penalty=rp, block=b)
        res[name] = tally(T, answers[name])
        print(name, res[name], flush=True)
    json.dump({"summary": res, "rows": [{"en": x["en"], "mni": x["mni"], **{k: v[i] for k, v in answers.items()}}
                                        for i, x in enumerate(T)]}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def hf(out, adapter=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from bench.mayekqa import clean, render_prompt

    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(V4_HF)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(V4_HF, dtype=torch.bfloat16)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.eval()
    end = tok.convert_tokens_to_ids("<|im_end|>")
    T = json.load(open(OUT / "dose_test.json", encoding="utf-8"))
    prompts = [render_prompt([{"role": "user", "content": PROMPT.format(x["en"])}], think=False) for x in T]
    res, answers = {}, {}
    for name, beams, batch in (("greedy", 1, 16), ("beam4", 4, 8)):
        outs = [""] * len(prompts)
        for i in range(0, len(prompts), batch):
            enc = tok(prompts[i:i + batch], return_tensors="pt", padding=True, add_special_tokens=False)
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, num_beams=beams,
                                   repetition_penalty=1.0, eos_token_id=end, pad_token_id=tok.pad_token_id)
            for j, row in enumerate(g[:, enc["input_ids"].shape[1]:]):
                outs[i + j] = clean(tok.decode(row, skip_special_tokens=False))
            print(f"  {name} {min(i + batch, len(prompts))}/{len(prompts)}", flush=True)
        answers[name] = outs
        res[name] = tally(T, outs)
        print(name, res[name], flush=True)
    json.dump({"summary": res, "rows": [{"en": x["en"], "mni": x["mni"], **{k: v[i] for k, v in answers.items()}}
                                        for i, x in enumerate(T)]}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "server":
        server(sys.argv[2], sys.argv[3])
    else:
        hf(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
