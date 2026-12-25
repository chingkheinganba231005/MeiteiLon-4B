"""Supervised fine-tuning on prompt/completion JSONL (from data_pipeline/build_sft.py), TRL SFTTrainer.

Loss is on completion tokens only.  --chunked-loss computes the LM loss in chunks (needed for
264K-row vocabularies at long sequence lengths on 40GB GPUs).

Example (A100 40GB, Qwen3.5-2B after CPT):
  python -m training.sft --model ckpt/full/final --train $MM_DATA/sft/sft_v3_nollama.jsonl \
      --val $MM_DATA/sft/sft_v3_nollama.val.jsonl --out ckpt/sft --epochs 2 --lr 1e-5 \
      --micro-batch 8 --accum 4 --max-length 2048 --chunked-loss
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.cpt import chunked_lm_loss, last_checkpoint, load_model, manifest_callback, write_manifest  # noqa: E402


def build_trainer_cls(chunked: bool):
    from trl import SFTTrainer

    if not chunked:
        return SFTTrainer

    class ChunkedSFTTrainer(SFTTrainer):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.model_accepts_loss_kwargs = False  # per-micro-batch mean; Trainer divides by accum

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            m = model.module if hasattr(model, "module") else model
            kw = {k: inputs[k] for k in ("attention_mask", "position_ids") if k in inputs}
            out = m.model(input_ids=inputs["input_ids"], use_cache=False, **kw)
            loss = chunked_lm_loss(out.last_hidden_state, m.lm_head.weight, inputs["labels"])
            return (loss, {"loss": loss}) if return_outputs else loss

    return ChunkedSFTTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--optim", default="adamw_torch_fused")
    ap.add_argument("--packing", type=int, default=0)
    ap.add_argument("--chunked-loss", action="store_true")
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--keep", type=int, default=2, help="checkpoints kept")
    ap.add_argument("--max-train-rows", type=int, default=None)
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--report-to", default="none")
    ap.add_argument("--push", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from trl import SFTConfig

    files = {"train": args.train}
    if args.val:
        files["validation"] = args.val
    ds = load_dataset("json", data_files=files)
    ds = ds.select_columns(["prompt", "completion"])
    if args.max_train_rows:
        ds["train"] = ds["train"].select(range(min(args.max_train_rows, len(ds["train"]))))
    tok = AutoTokenizer.from_pretrained(args.model)
    model = load_model(args.model, attn=args.attn)
    cfg = SFTConfig(
        output_dir=args.out, num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.micro_batch, per_device_eval_batch_size=args.micro_batch,
        gradient_accumulation_steps=args.accum, learning_rate=args.lr, lr_scheduler_type="cosine",
        warmup_steps=0.03, weight_decay=0.0, max_grad_norm=1.0, bf16=torch.cuda.is_available(),
        optim=args.optim, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, max_length=args.max_length,
        packing=bool(args.packing), completion_only_loss=True, logging_steps=10,
        eval_strategy="steps" if args.val else "no", eval_steps=args.eval_every, save_steps=args.save_every,
        save_total_limit=args.keep, report_to=args.report_to, seed=args.seed,
    )
    trainer = build_trainer_cls(args.chunked_loss)(
        model=model, args=cfg, train_dataset=ds["train"], eval_dataset=ds.get("validation"),
        processing_class=tok)
    trainer.add_callback(manifest_callback())
    last = last_checkpoint(args.out, clean=True)
    if last:
        print("resuming from", last, flush=True)
    trainer.train(resume_from_checkpoint=last)
    final = os.path.join(args.out, "final")
    trainer.save_model(final)
    tok.save_pretrained(final)
    write_manifest(final)
    if args.push:
        trainer.model.push_to_hub(args.push, private=True)
        tok.push_to_hub(args.push, private=True)


if __name__ == "__main__":
    main()
