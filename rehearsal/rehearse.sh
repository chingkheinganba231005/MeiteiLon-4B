#!/bin/bash
# Rehearse the GPU notebook's code on CPU with tiny settings: download, extend the vocabulary, embedding
# stage, full CPT, SFT, MayekQA (generate + score), GGUF bf16 + Q4_K_M, llama-server answer.
#   rehearsal/rehearse.sh NAME BASE   (BASE: an HF repo, or a local dir)
# OPTIM=adafactor (or sgd) when AdamW's optimizer state does not fit in RAM. Needs pilots/setup.sh first
# (llama.cpp, $SFT_V4). Work files go to $REHEARSE_DIR (default /dev/shm/rehearse).
set -eu
NAME=$1; BASE=$2
. "$(dirname "$0")/../pilots/env.sh"
R=$REPO; M=$PY; LC=$LLAMA; T=$IT2PKGS
RD=${REHEARSE_DIR:-/dev/shm/rehearse}
W=$RD/$NAME; D=$RD/data
mkdir -p $W $D
step() { echo "=== $NAME: $1  $(date -u +%T)  free $(free -m | awk '/Mem:/{print $7}') MB"; }
PK=$REPO/rehearsal/peak.sh
cd $R

if [ ! -f $D/cpt/meta.json ]; then
  step "data"
  $M - <<PY
from huggingface_hub import snapshot_download
snapshot_download("Chingkheinganba/mayek-llm-data", repo_type="dataset", local_dir="$D/hf",
    allow_patterns=["cpt/qwen35-mayek16k/meta.json", "cpt/qwen35-mayek16k/*-val.bin", "cpt/qwen35-mayek16k/native-train.bin",
                    "cpt/qwen35-mayek16k/parallel-train.bin", "cpt/qwen35-mayek16k/bridge-train.bin",
                    "tokenizers/Qwen3.5-2B-mayek16k/*"])
PY
  mkdir -p $D/cpt && cp $D/hf/cpt/qwen35-mayek16k/* $D/cpt/
  for s in translit replay-en replay-math; do ln -sf $D/cpt/$s-val.bin $D/cpt/$s-train.bin; done  # big streams: val stands in
  head -n 64 $SFT_V4 > $D/sft.jsonl; head -n 16 ${SFT_V4%.jsonl}.val.jsonl > $D/sft.val.jsonl
  head -n 6 bench/mayekqa.jsonl > $D/qa.jsonl
fi

step "extend"
$PK $M -m training.extend_model --base $BASE --tokenizer $D/hf/tokenizers/Qwen3.5-2B-mayek16k --out $W/init
case $BASE in $RD/*) rm -rf $BASE;; esac   # only needed to extend
COMMON="--seq 256 --micro-batch 1 --accum 2 --eval-every 1 --eval-windows 2 --save-every 100 --optim ${OPTIM:-adamw_torch} --workers 0"
step "cpt embed"
$PK $M -m training.cpt --model $W/init --data $D/cpt --stage embed --out $W/embed --max-steps 2 --lr 3e-4 $COMMON
rm -rf $W/init
step "cpt full"
$PK $M -m training.cpt --model $W/embed/final --data $D/cpt --stage full --out $W/cpt --max-steps 2 --lr 3e-5 $COMMON
rm -rf $W/embed
step "sft"
$PK $M -m training.sft --model $W/cpt/final --train $D/sft.jsonl --val $D/sft.val.jsonl --out $W/sft --max-steps 2 \
  --lr 1e-5 --micro-batch 1 --accum 2 --max-length 512 --chunked-loss --optim ${OPTIM:-adamw_torch} --eval-every 1 --save-every 100
rm -rf $W/cpt
step "mayekqa generate"
$PK $M -m bench.mayekqa generate --backend hf --model $W/sft/final --name $NAME --items $D/qa.jsonl --out $W/qa.jsonl \
  --batch 2 --max-new 40 --block
step "mayekqa score"
PYTHONPATH=$T $M -m bench.mayekqa score $W/qa.jsonl --items $D/qa.jsonl --out $W/qa.json
step "gguf"
[ -x $LC/build/bin/llama-quantize ] || cmake --build $LC/build --target llama-quantize -j 4 > /dev/null
PYTHONPATH=$LC/gguf-py $PK $M $LC/convert_hf_to_gguf.py $W/sft/final --outtype bf16 --outfile $W/bf16.gguf
rm -rf $W/sft
$LC/build/bin/llama-quantize $W/bf16.gguf $W/q4.gguf Q4_K_M > $W/quantize.log 2>&1
rm -f $W/bf16.gguf
step "llama-server"
$LC/build/bin/llama-server -m $W/q4.gguf -c 2048 -t 4 --port 8095 -np 1 > $W/server.log 2>&1 & SP=$!
until curl -s localhost:8095/health | grep -q ok; do sleep 2; kill -0 $SP 2>/dev/null || { tail $W/server.log; exit 1; }; done
$M - <<PY
import sys, json
sys.path.insert(0, "$R")
from bench.mayekqa import complete_llamacpp, prompt, load_block, BLOCK
print(complete_llamacpp([prompt("ꯅꯍꯥꯛ ꯀꯅꯥꯅꯣ?")], "http://127.0.0.1:8095", 30, block=load_block(BLOCK)))
PY
kill $SP
ls -la $W
step "REHEARSAL OK"
