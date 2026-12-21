"""A 4B-shaped Qwen3.5 with 4 layers and random weights: the real 4B's widths, heads, vocabulary and tied
embeddings, so every 4B-specific shape in the pipeline is exercised without the 8 GB download."""
import json, sys, torch
from transformers import AutoTokenizer
from transformers.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig
src, out = sys.argv[1], sys.argv[2]   # dir with the 4B-Base config.json and tokenizer files
c = json.load(open(f"{src}/config.json"))
t = dict(c["text_config"])
t["num_hidden_layers"] = 4
t["layer_types"] = t["layer_types"][:4]
t["tie_word_embeddings"] = True
cfg = Qwen3_5TextConfig(**{k: v for k, v in t.items() if k not in ("model_type", "architectures")})
torch.manual_seed(0)
m = Qwen3_5ForCausalLM(cfg).to(torch.bfloat16)
print(cfg.hidden_size, cfg.num_hidden_layers, cfg.layer_types, sum(p.numel() for p in m.parameters()) / 1e9, "B params")
m.save_pretrained(out)
AutoTokenizer.from_pretrained(src).save_pretrained(out)
