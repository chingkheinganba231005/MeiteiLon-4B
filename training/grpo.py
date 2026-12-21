"""GRPO with verifiable rewards on Meetei Mayek reasoning problems (TRL GRPOTrainer).

Data: JSONL rows {"prompt": <rendered prompt ending in "<think>\\n">, "answer": <gold>} — e.g. from
data_pipeline/build_math.py.  Rewards (training/rewards.py): correctness 1.0, format 0.1, Mayek
script 0.2.  Defaults follow current practice for small models: no KL term (beta=0), DAPO loss with
asymmetric clipping, truncated completions masked, 8 samples per prompt.

Example (A100 80GB with vLLM colocated):
  python -m training.grpo --model ckpt/sft/final --train $MM_DATA/math/grpo_train.jsonl \
      --out ckpt/grpo --max-steps 500 --use-vllm
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.cpt import load_model  # noqa: E402
from training.rewards import correctness_reward, format_reward, mayek_reward  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--prompts-per-step", type=int, default=16, help="distinct prompts per optimizer step")
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--micro-batch", type=int, default=8, help="completions per device forward pass")
    ap.add_argument("--max-completion", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--loss-type", default="dapo")
    ap.add_argument("--reward-weights", default="1.0,1.0,1.0", help="correctness,format,mayek")
    ap.add_argument("--use-vllm", action="store_true")
    ap.add_argument("--vllm-mem", type=float, default=0.35)
    ap.add_argument("--optim", default="adamw_torch_fused")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--report-to", default="none")
    ap.add_argument("--push", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    ds = load_dataset("json", data_files={"train": args.train})["train"].select_columns(["prompt", "answer"])
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    model = load_model(args.model)
    completions_per_step = args.prompts_per_step * args.num_generations
    accum = max(1, completions_per_step // args.micro_batch)
    cfg = GRPOConfig(
        output_dir=args.out, max_steps=args.max_steps, learning_rate=args.lr, lr_scheduler_type="constant_with_warmup",
        warmup_steps=0.02, per_device_train_batch_size=args.micro_batch, gradient_accumulation_steps=accum,
        num_generations=args.num_generations, max_completion_length=args.max_completion,
        temperature=args.temperature, beta=args.beta, loss_type=args.loss_type, epsilon=0.2, epsilon_high=0.28,
        mask_truncated_completions=True, scale_rewards="group",
        reward_weights=[float(x) for x in args.reward_weights.split(",")],
        use_vllm=args.use_vllm, vllm_mode="colocate", vllm_gpu_memory_utilization=args.vllm_mem,
        bf16=torch.cuda.is_available(), optim=args.optim, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=1, save_steps=args.save_every,
        save_total_limit=2, report_to=args.report_to, seed=args.seed, log_completions=True,
        num_completions_to_print=2,
    )
    trainer = GRPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok,
                          reward_funcs=[correctness_reward, format_reward, mayek_reward])
    last = None
    if os.path.isdir(args.out):
        ck = [d for d in os.listdir(args.out) if d.startswith("checkpoint-")]
        if ck:
            last = os.path.join(args.out, max(ck, key=lambda d: int(d.split("-")[1])))
    trainer.train(resume_from_checkpoint=last)
    final = os.path.join(args.out, "final")
    trainer.save_model(final)
    tok.save_pretrained(final)
    if args.push:
        trainer.model.push_to_hub(args.push, private=True)
        tok.push_to_hub(args.push, private=True)


if __name__ == "__main__":
    main()
