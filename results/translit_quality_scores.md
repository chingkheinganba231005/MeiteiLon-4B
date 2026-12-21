# Transliterated corpus: per-document bits/byte under a native-only Mayek LM

Scorer: Track B `native16k` run (d256, 6 layers, trained on native Mayek only; 0.60 bits/byte on
native validation). Sample: random 3% of the corpus v2 train split (43,035 documents), `trackb/score.py`.

All documents, quantiles 1/10/50/90/99%: [0.599, 0.74, 0.931, 1.175, 1.459]

| source | docs | p10 | median | p90 |
|---|---:|---:|---:|---:|
| mwirelabs | 41,666 | 0.744 | 0.934 | 1.177 |
| manipurigpt_v11_beng | 1,164 | 0.652 | 0.825 | 1.049 |
| fineweb2_mni_beng | 81 | 0.707 | 0.827 | 1.254 |
| hplt2 | 68 | 0.729 | 0.829 | 1.018 |
| madlad400_noisy | 29 | 0.848 | 0.971 | 1.118 |
| sangraha_verified | 23 | 0.82 | 0.913 | 0.982 |
| madlad400 | 4 | 0.788 | 0.975 | 1.231 |

Reading the tail: the highest-scoring documents (95th-99.5th percentile) are mostly short sentences
dense with names, places and English loanwords, not damaged text; the repair and purity filters of
`build_corpus.py` already remove most garbage. Score is uncorrelated with length (r = -0.05).
Decision: no perplexity filter on the transliterated corpus, since it would mainly remove named
entities. MWirelabs, the largest source, scores about 0.1 bits/byte worse than the curated sources.
