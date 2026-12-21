# SFT v3: language-model scores of the Mayek answers

Every completion of `sft_v3_nollama` was scored with Mayek TinyLM 27M (`trackb/score.py`, bits per
byte; low = reads like the Mayek the model was trained on).

| task | rows | 1% | 10% | median | 90% | 99% |
|---|---:|---:|---:|---:|---:|---:|
| instruction (Alpaca-Meiteilon) | 51,165 | 0.42 | 0.47 | 0.62 | 1.25 | 2.35 |
| mt_en2mni (BPCC, Mayek answer) | 14,850 | 0.46 | 0.57 | 0.75 | 1.00 | 1.30 |
| mt_mni2en (English answer) | 14,831 | 2.31 | 2.64 | 3.13 | 3.78 | 4.47 |
| math_think_en (English reasoning) | 6,222 | 3.02 | 3.40 | 3.93 | 4.63 | 5.36 |

Instruction answers by kind:

| answers | rows | median bpb | share above 1.5 |
|---|---:|---:|---:|
| shorter than 100 bytes | 3,446 | 1.43 | 46.5% |
| 100-500 bytes | 13,945 | 0.82 | 6.3% |
| 500-2,000 bytes | 14,350 | 0.60 | 2.6% |
| 2,000 bytes or more | 19,424 | 0.52 | 0.4% |
| with a code block | 1,500 | 1.27 | 26.5% |
| no code, Mayek purity at least 0.9 | 41,091 | 0.57 | 0.5% |

Conclusion: high scores come from very short answers (little context), code and mixed-script
answers, not from broken Mayek. Of the 2,923 answers above 1.5, 2,714 are below 0.9 Mayek purity
(code, English names, numbers) and 1,603 are shorter than 100 bytes. A score threshold would mostly
remove valid rows, so SFT v3 is not filtered by score. The remaining errors of the machine-translated
Alpaca data (for example analogy and word-play tasks whose answer lost its meaning in translation)
look fluent and are not visible to a language model.
