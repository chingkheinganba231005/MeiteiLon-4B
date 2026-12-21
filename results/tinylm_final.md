# Mayek TinyLM 27M: final small model (corpus v3, tokenizer v3)

Trained from scratch on CPU with `trackb/run_final.sh` (d=384, 8 layers, 26.6M parameters, 6,100 x 8,192 tokens; about 51% native Mayek, seen about 4 times; the rest transliterated), exported with `trackb/export_hf.py` (logits match to 2e-5; 299 of 300 test documents tokenize identically).

Bits per byte, lower is better (`bench/lm_bpb.py`; same documents per row, last column = whole set):

| set | docs | Mayek TinyLM 27M | Qwen3.5-0.8B-Base | TinyLM, full set |
|---|---:|---:|---:|---:|
| Corpus native test (web Mayek) | 60 | 0.586 | 2.073 | 0.574 (577) |
| SMOL (gold) | 60 | 0.825 | 2.194 | 0.822 (863) |
| FLORES+ devtest (gold) | 200 | 0.810 | 1.977 | 0.801 (1012) |
| IN22-Gen (gold) | 200 | 0.768 | 1.921 | 0.769 (1024) |
| IN22-Conv (gold) | 200 | 0.816 | 2.421 | 0.838 (1503) |
| BPCC held-out (human translation) | 200 | 0.650 | 2.192 | 0.645 (558) |

Compared with the Track B ablations (`results/trackb_ablations.md`: d=256, 12M tokens, corpus v1), native test 0.576 vs 0.629 for the best ablation, SMOL 0.824 vs 0.899.
