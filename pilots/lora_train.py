"""CPU LoRA pilot on v4: one pass over a prompt/completion JSONL, loss on the completion only.

LoRA on the MLPs of every layer and the q/k/v/o of the full-attention layers (llama.cpp can load
those as an adapter). bf16 weights (the CPU has AMX), fp32 LoRA weights, micro-batch 1. On a GPU it runs
there, the same way. --merge also saves the model with the LoRA merged into it, as the GPU notebook's second
pass uses it (pilots/make_topup.py).
  python pilots/lora_train.py --train train_B.jsonl --out lora_B [--max-rows N] [--seed N] [--merge DIR]
The order of the rows depends only on their number and the seed, so two files with the same number of rows
train in the same order, and a file with more rows in another one.
"""
import argparse, json, math, os, random, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.environ.get("V4_HF", os.path.expanduser("~/work/v4_hf")))
ap.add_argument("--train", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--max-rows", type=int, default=None)
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--r", type=int, default=16)
ap.add_argument("--max-len", type=int, default=512)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--merge", default=None, help="also save the model with the LoRA merged into it here")
a = ap.parse_args()
torch.manual_seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
if dev == "cpu":
    torch.set_num_threads(4)

tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(dev)
model.config.use_cache = False
targets = ["gate_proj", "up_proj", "down_proj"]
attn = [f"model.layers.{i}.self_attn.{p}" for i, t in enumerate(model.config.layer_types) if t == "full_attention"
        for p in ("q_proj", "k_proj", "v_proj", "o_proj")]
cfg = LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.0, target_modules=targets + attn, task_type="CAUSAL_LM")
model = get_peft_model(model, cfg)
for n, p in model.named_parameters():
    if p.requires_grad:
        p.data = p.data.float()
model.print_trainable_parameters()
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()

rows = [json.loads(l) for l in open(a.train, encoding="utf-8")][: a.max_rows]
order = list(range(len(rows)))
random.Random(a.seed).shuffle(order)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
updates = math.ceil(len(rows) / a.accum)
warm = max(1, updates // 10)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda u: (u + 1) / warm if u < warm else 0.5 * (1 + math.cos(math.pi * (u - warm) / max(1, updates - warm))))
base = model.get_base_model()
head = base.lm_head.weight

t0, tot, ntok, log = time.time(), 0.0, 0, []
model.train()
for k, i in enumerate(order):
    r = rows[i]
    p = tok(r["prompt"], add_special_tokens=False)["input_ids"]
    c = tok(r["completion"], add_special_tokens=False)["input_ids"]
    ids = (p + c)[: a.max_len]
    n_p = min(len(p), len(ids) - 1)
    x = torch.tensor([ids], device=dev)
    h = base.model(input_ids=x).last_hidden_state[0]          # (T, H)
    h = h[n_p - 1: len(ids) - 1]                              # positions that predict completion tokens
    y = x[0, n_p:]
    logits = (h @ head.T).float()
    loss = torch.nn.functional.cross_entropy(logits, y)
    (loss / a.accum).backward()
    tot += loss.item() * len(y); ntok += len(y)
    if (k + 1) % a.accum == 0 or k + 1 == len(order):
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        u = (k + 1 + a.accum - 1) // a.accum
        el = time.time() - t0
        log.append({"update": u, "loss": tot / ntok, "sec": round(el)})
        print(f"update {u}/{updates} loss {tot / ntok:.4f} {el / (k + 1):.1f}s/row eta {el / (k + 1) * (len(order) - k - 1) / 60:.0f}min", flush=True)
        tot, ntok = 0.0, 0
model.save_pretrained(a.out)
json.dump(log, open(os.path.join(a.out, "train_log.json"), "w"))
print("SAVED", a.out, f"{(time.time() - t0) / 60:.1f} min")
if a.merge:
    merged = model.merge_and_unload().to(torch.bfloat16)
    merged.config.use_cache = True
    merged.save_pretrained(a.merge, safe_serialization=True)
    tok.save_pretrained(a.merge)
    print("MERGED", a.merge)
