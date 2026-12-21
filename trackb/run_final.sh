#!/bin/sh
# The final small Mayek LM (corpus v3, tokenizer v3), trained from scratch on CPU.
# Native data (web Mayek + BPCC human translations, 6.4M tokens) is capped at ~4 epochs: the scarcity
# ablation shows heavy repetition collapses held-out quality, and transliterated text protects
# against it. Transliterated text (92M tokens) fills the rest of the budget.
set -e
MM=${MM_DATA:-/home/user/mm_data}
THREADS=${THREADS:-4}
mkdir -p $MM/runs
[ -d $MM/tok/qwen35-mayek16k-v3 ] || python3 -m trackb.data --tokenizer $MM/tokenizers/Qwen3.5-2B-mayek16k \
    --name qwen35-mayek16k-v3 --bpcc-mayek
# d384 x 8 layers, 6100 x 8192 = 50M tokens; --native-epochs is native passes per transliterated pass:
# 15 x 6.4M native vs 0.26 of the 92M transliterated pass -> 51% native tokens = ~4 native epochs
python3 -W ignore -m trackb.train --out $MM/runs/final16k-v3 --data $MM/tok/qwen35-mayek16k-v3 \
    --d-model 384 --layers 8 --heads 6 --kv-heads 2 --seq 512 --batch 16 --steps 6100 --warmup 300 \
    --lr 2e-3 --native-epochs 15 --eval-every 500 --ckpt-every 250 --threads $THREADS \
    >> $MM/runs/final16k-v3.log 2>&1
