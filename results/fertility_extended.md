# Tokenizer fertility on Meetei Mayek

Tokens per whitespace word on held-out text only: the corpus test split (web Mayek), SMOL, FLORES+ devtest
`mni_Mtei` (gold), the BPCC held-out pairs and transliterated validation text. Raw numbers:
`fertility_v2_v3_clean.json` (v1 vs v2: `fertility_v1_v2_clean.json`).

Tokenizers v3 (current): continued-BPE merges appended to Qwen3.5's tokenizer, learned on the corpus v3 train
split. Transliterated text (v3 transliterator) is counted once; web native Mayek and BPCC's human
Mayek translations are counted 12 times, so that the merges follow human spelling. English, code,
Hindi, Bengali and Chinese tokenize exactly as before, and special-token ids are unchanged
(`tokenizer/extend.py` verifies both).

| tokenizer | vocab rows | web native (test split) | SMOL | FLORES+ devtest | BPCC test | transliterated (val) |
|---|---:|---:|---:|---:|---:|---:|
| (ours) Qwen3.5 + 4K Mayek, v3 | 252,320 | 1.99 | 2.08 | 2.15 | 2.09 | 2.03 |
| (ours) Qwen3.5 + 8K Mayek, v3 | 256,320 | 1.78 | 1.84 | 1.92 | 1.87 | 1.78 |
| (ours) Qwen3.5 + 16K Mayek, v3 | 264,320 | 1.62 | 1.65 | 1.74 | 1.70 | 1.62 |
| (ours) Qwen3.5 + 24K Mayek, v3 | 272,320 | 1.55 | 1.57 | 1.66 | 1.62 | 1.55 |
| (ours) Qwen3.5 + 32K Mayek, v3 | 280,320 | 1.51 | 1.51 | 1.61 | 1.57 | 1.50 |
| sarvamai/sarvam-30b (native Mayek tokens) | 262,144 | 2.21 | 2.06 | 2.34 | 2.00 | 2.33 |
| google/gemma-4-E2B-it | 262,144 | 11.97 | 12.23 | 13.12 | 11.72 | 13.02 |
| Qwen/Qwen3.5-2B (base) | 248,320 | 16.04 | 16.07 | 17.39 | 15.75 | 17.34 |

v2 → v3 at each size (lower is better):

| new tokens | web native (test split) | SMOL | FLORES+ devtest | BPCC test | transliterated (val) |
|---:|---:|---:|---:|---:|---:|
| 4K | 1.981 → 1.993 | 2.171 → 2.084 | 2.164 → 2.153 | 2.178 → 2.091 | 2.146 → 2.027 |
| 8K | 1.766 → 1.778 | 1.917 → 1.837 | 1.941 → 1.918 | 1.945 → 1.871 | 1.892 → 1.785 |
| 16K | 1.615 → 1.621 | 1.715 → 1.652 | 1.755 → 1.742 | 1.768 → 1.704 | 1.712 → 1.618 |
| 24K | 1.544 → 1.552 | 1.616 → 1.567 | 1.675 → 1.657 | 1.674 → 1.621 | 1.630 → 1.546 |
| 32K | 1.502 → 1.512 | 1.561 → 1.514 | 1.621 → 1.609 | 1.625 → 1.573 | 1.584 → 1.504 |

v3 saves 3.6-4% of tokens on professional Mayek (SMOL, BPCC) and 5.5% on transliterated text at
16K, and is within 1% of v2 on web Mayek. 16K new tokens is the default for continued pretraining:
it gets most of the gain of 32K (1.62 vs 1.51 tokens/word on web text) with half the new embedding
rows to train. From 8K new tokens on, it beats Sarvam's native Mayek vocabulary on every set.
