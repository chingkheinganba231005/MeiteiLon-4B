"""Continued pretraining of a Mayek-extended model (Hugging Face Trainer; single GPU or multi-GPU).

Two stages:
  --stage embed   only the NEW vocabulary rows (input embedding, and lm_head if untied) are trained;
                  the rest of the network is frozen.  Aligns the new Mayek tokens with the model's
                  existing representation space before the body is touched.  Weight decay is 0 so the
                  frozen rows stay exactly as they were.
  --stage full    all parameters, sampled from a weighted mixture of native Mayek, transliterated
                  Mayek and English/math replay.

Data: streams written by training/pretokenize.py (flat uint32 token files + meta.json).
Training windows are random offsets into each stream (documents packed with end-of-text).
The loss is computed in chunks so the 264K-row vocabulary never materializes full-sequence logits.
Evaluation reports bits-per-byte on each validation stream.

Examples (A100 40GB, Qwen3.5-2B):
  python -m training.cpt --model $MODELS/qwen3.5-2b-mayek16k --data $DATA --stage embed \
      --out ckpt/embed --max-steps 600 --lr 3e-4 --seq 2048 --micro-batch 8 --accum 4
  python -m training.cpt --model ckpt/embed/final --data $DATA --stage full \
      --out ckpt/full --max-steps 6000 --lr 3e-5 --seq 2048 --micro-batch 4 --accum 8 --optim adamw_8bit
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import Dataset, IterableDataset, get_worker_info

from training.checkpoints import last_checkpoint, write_manifest  # noqa: F401 (sft.py takes last_checkpoint from here)

# native Mayek is ~3.7M tokens: 0.10 of a 200M-token run is ~5 epochs (the Track B scarcity ablation shows heavy
# repetition collapses held-out quality); BPCC en<->mni parallel documents carry another ~5M Mayek tokens
DEFAULT_MIX = "native=0.10,translit=0.46,parallel=0.12,bridge=0.02,replay-en=0.20,replay-math=0.10"


def parse_mix(s: str) -> dict[str, float]:
    out = {}
    for part in s.split(","):
        k, v = part.split("=")
        out[k.strip()] = float(v)
    tot = sum(out.values())
    return {k: v / tot for k, v in out.items()}


def open_stream(data_dir, name):
    return np.memmap(os.path.join(data_dir, f"{name}.bin"), dtype=np.uint32, mode="r")


class PackedMixture(IterableDataset):
    """Infinite random windows of seq tokens, the source stream drawn by mixture weight."""

    def __init__(self, data_dir, mix: dict, seq: int, seed: int = 0):
        self.data_dir, self.mix, self.seq, self.seed = data_dir, mix, seq, seed
        self.names = list(mix)
        self.p = np.asarray([mix[n] for n in self.names])

    def __iter__(self):
        wi = get_worker_info()
        rank = int(os.environ.get("RANK", 0))
        rng = np.random.default_rng(self.seed + 1000 * rank + (wi.id if wi else 0))
        streams = [open_stream(self.data_dir, f"{n}-train") for n in self.names]
        while True:
            s = streams[rng.choice(len(streams), p=self.p)]
            i = int(rng.integers(0, s.size - self.seq))
            x = torch.from_numpy(s[i:i + self.seq].astype(np.int64))
            yield {"input_ids": x, "labels": x}


class FixedWindows(Dataset):
    def __init__(self, data_dir, name, seq, max_windows):
        s = open_stream(data_dir, name)
        self.s, self.seq = s, seq
        self.n = min(max_windows, s.size // seq)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        x = torch.from_numpy(self.s[i * self.seq:(i + 1) * self.seq].astype(np.int64))
        return {"input_ids": x, "labels": x}


def _ce_chunk(h, w, y):
    return F.cross_entropy((h @ w.t()).float(), y, reduction="sum", ignore_index=-100)


def chunked_lm_loss(hidden, weight, labels, chunk=2048):
    """Mean next-token CE without materializing [tokens, vocab] logits for the whole batch."""
    h = hidden[:, :-1].reshape(-1, hidden.size(-1))
    y = labels[:, 1:].reshape(-1)
    total = hidden.new_zeros((), dtype=torch.float32)
    for i in range(0, h.size(0), chunk):
        total = total + checkpoint(_ce_chunk, h[i:i + chunk], weight, y[i:i + chunk], use_reentrant=False)
    return total / (y != -100).sum().clamp(min=1)


def build_trainer_cls():
    from transformers import Trainer

    class CPTTrainer(Trainer):
        def __init__(self, *a, bytes_per_token=None, **k):
            super().__init__(*a, **k)
            self.model_accepts_loss_kwargs = False  # loss is a per-micro-batch mean (no padding)
            self.bytes_per_token = bytes_per_token or {}

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            m = model.module if hasattr(model, "module") else model
            out = m.model(input_ids=inputs["input_ids"], use_cache=False)
            loss = chunked_lm_loss(out.last_hidden_state, m.lm_head.weight, inputs["labels"])
            return (loss, {"loss": loss}) if return_outputs else loss

        def log(self, logs, *a, **k):
            for key in list(logs):
                if key.startswith("eval_") and key.endswith("_loss") and key != "eval_loss":
                    name = key[len("eval_"):-len("_loss")]
                    if name in self.bytes_per_token:
                        logs[f"eval_{name}_bpb"] = logs[key] / math.log(2) / self.bytes_per_token[name]
            super().log(logs, *a, **k)

    return CPTTrainer


def manifest_callback():
    """A trainer callback that writes manifest.json into each checkpoint once the trainer has saved all of it, so
    a resumed run can tell a whole checkpoint from one cut off while Drive was uploading it
    (training/checkpoints.py)."""
    from transformers import TrainerCallback

    class Manifest(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            if state.is_world_process_zero:
                write_manifest(os.path.join(args.output_dir, f"checkpoint-{state.global_step}"))

    return Manifest()


def load_model(path, dtype=torch.bfloat16, attn="sdpa", trust_remote_code=False, load_4bit=False, adapter=None):
    """Text-only causal LM; Qwen3.5 multimodal checkpoints load as Qwen3_5ForCausalLM.
    trust_remote_code / load_4bit / adapter (a PEFT LoRA repo, merged into `path`) are for
    evaluation baselines such as Sarvam-30B or other groups' Manipuri fine-tunes."""
    model = _load_base(path, dtype, attn, trust_remote_code, load_4bit)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, _fix_adapter(adapter))
        model = model if load_4bit else model.merge_and_unload()
    return model


def _fix_adapter(adapter):
    """Some published adapters save LoRA weights for more modules than their config lists, and
    PEFT then silently drops them.  Evaluate the model as trained: patch target_modules in a
    local copy (nothing is re-uploaded)."""
    import json
    import shutil
    import struct
    import tempfile

    from huggingface_hub import snapshot_download

    src = adapter if os.path.isdir(adapter) else snapshot_download(adapter)
    with open(os.path.join(src, "adapter_model.safetensors"), "rb") as f:
        keys = json.loads(f.read(struct.unpack("<Q", f.read(8))[0])).keys()
    mods = sorted({k.split(".")[-3] for k in keys if ".lora_" in k})
    cfg = json.load(open(os.path.join(src, "adapter_config.json")))
    tm = cfg.get("target_modules")
    if not mods or (isinstance(tm, list) and set(mods) <= set(tm)):
        return src
    print(f"[adapter] {adapter}: config targets {tm}, weights cover {mods}; using the weights")
    dst = tempfile.mkdtemp(prefix="adapter_")
    for n in os.listdir(src):
        if n != "adapter_config.json":
            shutil.copy(os.path.join(src, n), dst)
    cfg["target_modules"] = mods
    json.dump(cfg, open(os.path.join(dst, "adapter_config.json"), "w"))
    return dst


def _load_base(path, dtype, attn, trust_remote_code, load_4bit):
    from transformers import AutoConfig, AutoModelForCausalLM

    kw = {"dtype": dtype, "attn_implementation": attn}
    if trust_remote_code:
        kw["trust_remote_code"] = True
    if load_4bit:
        from transformers import BitsAndBytesConfig

        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype,
                                                       bnb_4bit_quant_type="nf4")
        kw["device_map"] = "auto"
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=trust_remote_code)
    if cfg.model_type == "qwen3_5":
        from transformers.models.qwen3_5 import Qwen3_5ForCausalLM

        return Qwen3_5ForCausalLM.from_pretrained(path, **kw)
    return AutoModelForCausalLM.from_pretrained(path, **kw)


def setup_embed_stage(model, first_new_id):
    """Freeze everything except the new vocabulary rows."""
    for p in model.parameters():
        p.requires_grad_(False)
    params = [model.get_input_embeddings().weight]
    out = model.get_output_embeddings()
    if out is not None and out.weight is not params[0]:
        params.append(out.weight)
    for w in params:
        w.requires_grad_(True)

        def mask_old_rows(p, n=first_new_id):
            if p.grad is not None:
                p.grad[:n].zero_()

        w.register_post_accumulate_grad_hook(mask_old_rows)
    return params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="dir from training/pretokenize.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", choices=["embed", "full"], required=True)
    ap.add_argument("--mix", default=DEFAULT_MIX)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=None, help="default: 3e-4 (embed) / 3e-5 (full)")
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--optim", default="adamw_torch_fused", help="e.g. adamw_8bit on 40GB GPUs")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-windows", type=int, default=64)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--keep", type=int, default=2, help="checkpoints kept (a 4B one with AdamW is ~25 GB)")
    ap.add_argument("--grad-ckpt", type=int, default=1)
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--report-to", default="none", help="none | tensorboard | wandb")
    ap.add_argument("--push", default=None, help="private HF model repo to push the final model to")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from transformers import AutoTokenizer, TrainingArguments

    meta = json.load(open(os.path.join(args.data, "meta.json")))
    mix = parse_mix(args.mix)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = load_model(args.model, attn=args.attn)
    lr = args.lr if args.lr is not None else (3e-4 if args.stage == "embed" else 3e-5)
    wd = args.wd
    if args.stage == "embed":
        first_new = meta.get("first_new_id")
        if first_new is None:
            raise SystemExit("meta.json has no first_new_id: was the data tokenized with an extended tokenizer?")
        setup_embed_stage(model, first_new)
        wd = 0.0
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable params: {n_train/1e6:.1f}M  mix={mix}", flush=True)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if args.stage == "embed":
            model.enable_input_require_grads()
    train_ds = PackedMixture(args.data, mix, args.seq, args.seed)
    eval_ds = {}
    for n in mix:
        if f"{n}-val" in meta["streams"]:
            eval_ds[n] = FixedWindows(args.data, f"{n}-val", args.seq, args.eval_windows)
    bpt = {n: meta["streams"][f"{n}-val"]["bytes_per_token"] for n in eval_ds}
    targs = TrainingArguments(
        output_dir=args.out, max_steps=args.max_steps, per_device_train_batch_size=args.micro_batch,
        per_device_eval_batch_size=args.micro_batch, gradient_accumulation_steps=args.accum,
        learning_rate=lr, weight_decay=wd, adam_beta1=0.9, adam_beta2=0.95, max_grad_norm=1.0,
        lr_scheduler_type="cosine_with_min_lr", lr_scheduler_kwargs={"min_lr_rate": args.min_lr_ratio},
        warmup_steps=args.warmup_ratio, bf16=torch.cuda.is_available(), optim=args.optim,
        logging_steps=10, eval_strategy="steps", eval_steps=args.eval_every, save_steps=args.save_every,
        save_total_limit=args.keep, prediction_loss_only=True, dataloader_num_workers=args.workers,
        report_to=args.report_to, seed=args.seed, remove_unused_columns=False,
    )
    trainer = build_trainer_cls()(model=model, args=targs, train_dataset=train_ds, eval_dataset=eval_ds,
                                  bytes_per_token=bpt)
    trainer.add_callback(manifest_callback())
    last = last_checkpoint(args.out, clean=True)
    if last:
        print("resuming from", last, flush=True)
    else:
        trainer.evaluate()  # starting point, for the record
    trainer.train(resume_from_checkpoint=last)
    final = os.path.join(args.out, "final")
    trainer.save_model(final)
    tok.save_pretrained(final)
    write_manifest(final)
    if args.push:
        model.push_to_hub(args.push, private=True)
        tok.push_to_hub(args.push, private=True)


if __name__ == "__main__":
    main()
