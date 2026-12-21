"""Resize a base model's embeddings for the Mayek-extended tokenizer and initialize new rows.

New token i decomposes exactly into base tokens (continued BPE), so its input embedding (and its
output embedding when untied) starts as the mean of its parts.  The output side additionally gets
a small log-frequency correction is NOT applied: mean init keeps new tokens' logits in the same
range as their parts, which is what stage-1 training expects.

Runs on CPU for ≤4B models (the 2B extended checkpoint is built here, not on the GPU).

Usage:
  python -m training.extend_model --base Qwen/Qwen3.5-2B-Base \
      --tokenizer $MM_DATA/tokenizers/Qwen3.5-2B-mayek16k --out $MM_DATA/models/qwen3.5-2b-mayek16k
"""
from __future__ import annotations

import argparse
import json
import os

import torch


def load_causal_lm(name: str, dtype=torch.bfloat16):
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(name)
    if cfg.model_type == "qwen3_5":  # multimodal checkpoint -> text-only CausalLM
        from transformers.models.qwen3_5 import Qwen3_5ForCausalLM

        return Qwen3_5ForCausalLM.from_pretrained(name, dtype=dtype)
    return AutoModelForCausalLM.from_pretrained(name, dtype=dtype)


@torch.no_grad()
def extend(model, meta: dict):
    dec = {int(k): v for k, v in meta["decomposition"].items()}
    rows = meta["new_vocab_rows"]
    emb_in = model.get_input_embeddings().weight
    old_rows, d = emb_in.shape
    tied = model.config.get_text_config().tie_word_embeddings if hasattr(model.config, "get_text_config") else model.config.tie_word_embeddings
    out_w = None if tied else model.get_output_embeddings().weight.detach().clone()
    model.resize_token_embeddings(rows, mean_resizing=False)
    emb_in = model.get_input_embeddings().weight
    # zero-init padding rows beyond the real vocab (never produced by the tokenizer)
    emb_in[old_rows:] = 0
    src = emb_in[:old_rows].float()
    for new_id, parts in dec.items():
        emb_in[new_id] = src[parts].mean(0).to(emb_in.dtype)
    if not tied:
        ow = model.get_output_embeddings().weight
        ow[old_rows:] = 0
        for new_id, parts in dec.items():
            ow[new_id] = out_w[parts].float().mean(0).to(ow.dtype)
    return model, old_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--push", default=None, help="HF repo id to push to (private)")
    args = ap.parse_args()
    from transformers import AutoTokenizer

    meta = json.load(open(os.path.join(args.tokenizer, "mayek_extension.json")))
    model = load_causal_lm(args.base)
    model, old_rows = extend(model, meta)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out, safe_serialization=True)
    tok.save_pretrained(args.out)
    json.dump({**{k: v for k, v in meta.items() if k != "decomposition"}, "old_rows": old_rows},
              open(os.path.join(args.out, "mayek_extension_info.json"), "w"), indent=1)
    print(f"saved {args.out}: rows {old_rows} -> {meta['new_vocab_rows']}")
    if args.push:
        model.push_to_hub(args.push, private=True)
        tok.push_to_hub(args.push, private=True)


if __name__ == "__main__":
    main()
