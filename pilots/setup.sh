#!/bin/bash
# One-time setup for the CPU pilots: llama.cpp (the commit the pilots ran on), MeiteiLon-2B v4 (HF weights
# and the apps' Q4 file, pinned), BPCC and the v4 SFT rows. About 10 GB of disk.
set -eu
. "$(dirname "$0")/env.sh"
mkdir -p "$WORK" "$(dirname "$SFT_V4")"
if [ ! -x "$LLAMA/build/bin/llama-server" ]; then
  git clone -q https://github.com/ggml-org/llama.cpp "$LLAMA"
  git -C "$LLAMA" checkout -q 3432cc9afa7624e8ce6bf6d6da65f7cf05a40f41
  cmake -S "$LLAMA" -B "$LLAMA/build" -DLLAMA_CURL=OFF > /dev/null
  cmake --build "$LLAMA/build" --target llama-server llama-quantize -j "$(nproc)" > /dev/null
fi
[ -f "$V4_GGUF" ] || curl -sSL -o "$V4_GGUF" \
  "https://huggingface.co/Chingkheinganba/meiteilon-2b-gguf/resolve/46b34c30c3e72174286821ce47687a964877683e/meiteilon-2b-v4-Q4_K_M.gguf"
[ "$(stat -c %s "$V4_GGUF")" = 1313410464 ] || { echo "v4 GGUF has the wrong size"; exit 1; }
$PY - <<PY
from huggingface_hub import snapshot_download as s
s("Chingkheinganba/qwen3.5-2b-mayek16k-sft-v4", local_dir="$V4_HF")
s("Chingkheinganba/mayek-llm-data", repo_type="dataset", local_dir="$MM_DATA",
  allow_patterns=["parallel/bpcc_*.jsonl", "sft/sft_v3_nollama*.jsonl", "eval_sets/*"])   # eval_sets: decontamination
PY
# v4's SFT rows, built as notebook stage 3b builds them
[ -f "$SFT_V4" ] || (cd "$REPO" && $PY -m data_pipeline.build_chat --base "$MM_DATA/sft/sft_v3_nollama.jsonl" --out "$SFT_V4")
echo "SETUP OK"
