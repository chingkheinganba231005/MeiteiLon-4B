# Track B ablations (small from-scratch models, CPU)

Same model (d=256, 6 layers, GQA 4/2, seq 512) and same number of steps (1500 x 8192 tokens)
for every run, on corpus v1 with tokenizer v1.  Bits-per-byte on held-out data; lower is
better.  SMOL = gold Mayek sentences never seen in training.

| run | setup | vocab | params | train MB | native test bpb | SMOL bpb | translit test bpb |
|---|---|---:|---:|---:|---:|---:|---:|
| mix16k | native x4 + translit, 16K ext | 34,688 | 13.3M | 141.6 | 0.7045 | 0.9032 | 0.5806 |
| native16k | native only, 16K ext | 34,688 | 13.3M | 120.0 | 0.6288 | 0.8985 | 0.9368 |
| scarce-mix16k | 0.5M native tokens x31 + translit | 34,688 | 13.3M | 141.6 | 0.7190 | 0.9248 | 0.5806 |
| scarce-native16k | only 0.5M native tokens, no translit | 34,688 | 13.3M | 120.0 | 1.0839 | 1.5169 | 1.4708 |
| translit16k | translit only (no native), 16K ext | 34,688 | 13.3M | 147.7 | 1.0897 | 1.1981 | 0.5612 |

Findings:

* Transliterated text alone transfers poorly to native text (native 1.09 vs 0.70 with the mix),
  so transliterated text cannot replace native text.
* With all 3.7M native tokens, native-only training is best on native text at this budget
  (0.63), at a large cost on transliterated text (0.94).
* When native data is scarce (0.5M tokens, repeated ~37 times), native-only training collapses:
  held-out native bpb rises from 0.74 at step 500 to 1.08 at the end, and SMOL ends at 1.52.
  Adding transliterated text prevents this (0.72 native, 0.92 SMOL).
* Policy for every later run: cap native repetition at about 4-5 epochs and fill the rest of
  the budget with transliterated text (and, for CPT, parallel and replay data).

