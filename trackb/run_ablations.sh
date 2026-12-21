#!/bin/sh
# Track B ablations on CPU: small from-scratch models, equal steps (= equal tokens) per run.
# Results: $MM_DATA/runs/<name>/result.json ; summarize with  python -m trackb.summarize
set -e
MM=${MM_DATA:-/home/user/mm_data}
TOK=$MM/tok
COMMON="--d-model 256 --layers 6 --heads 4 --kv-heads 2 --seq 512 --batch 16 --steps 1500 --warmup 100 --lr 3e-3 --eval-every 500 --ckpt-every 250"
run() { name=$1; shift; [ -f $MM/runs/$name/result.json ] && return 0; python3 -W ignore -m trackb.train --out $MM/runs/$name $COMMON "$@" > $MM/runs/$name.log 2>&1; }
mkdir -p $MM/runs
# data mix (16k extension)
run mix16k        --data $TOK/qwen35-mayek16k --native-epochs 4
run native16k     --data $TOK/qwen35-mayek16k --no-translit
run translit16k   --data $TOK/qwen35-mayek16k --native-epochs 0
# extension size (same mix)
run mix8k         --data $TOK/qwen35-mayek8k  --native-epochs 4
run mix32k        --data $TOK/qwen35-mayek32k --native-epochs 4
# data scarcity: only ~500K native tokens available
run scarce-native16k --data $TOK/qwen35-mayek16k --no-translit --native-subset-tokens 500000
run scarce-mix16k    --data $TOK/qwen35-mayek16k --native-subset-tokens 500000 --native-epochs 31
