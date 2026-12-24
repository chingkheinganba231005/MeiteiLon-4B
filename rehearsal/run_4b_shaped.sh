#!/bin/bash
# The 4B-shaped steps a 16 GB machine can hold: extend, SFT at length 128 with SGD, MayekQA generate,
# the second pass (pilots/make_topup.py + pilots/lora_train.py --merge), GGUF bf16 -> Q8_0 -> importance matrix
# (pilots/calib_text.py --seed-rows) -> Q4_K_M of both, as the notebook makes them, llama-server on each.
# (Full CPT at this vocabulary size does not fit in 16 GB; the real 0.8B ran it: rehearse.sh q08
# Qwen/Qwen3.5-0.8B-Base with OPTIM=adafactor.) Run rehearse.sh once first: it downloads the data this
# script reuses.
set -eu
. "$(dirname "$0")/../pilots/env.sh"
R=$REPO; M=$PY; LC=$LLAMA; PK=$REPO/rehearsal/peak.sh
RD=${REHEARSE_DIR:-/dev/shm/rehearse}
W=$RD/mini4b; D=$RD/data
$M - <<PY
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3.5-4B-Base", local_dir="$RD/4B-Base-config", allow_patterns=["*.json", "*.jinja", "*.txt"])
PY
step() { echo "=== mini4b: $1  $(date -u +%T)  free $(free -m | awk '/Mem:/{print $7}') MB"; }
cd $R
rm -rf $W; mkdir -p $W
$M $REPO/rehearsal/mk_mini4b.py $RD/4B-Base-config $RD/mini4b-base
step extend
$PK $M -m training.extend_model --base $RD/mini4b-base --tokenizer $D/hf/tokenizers/Qwen3.5-2B-mayek16k --out $W/init
rm -rf $RD/mini4b-base
step sft
head -n 16 $D/sft.jsonl > $D/sft16.jsonl
$PK $M -m training.sft --model $W/init --train $D/sft16.jsonl --val $D/sft.val.jsonl --out $W/sft --max-steps 2 \
  --lr 1e-5 --micro-batch 1 --accum 2 --max-length 128 --chunked-loss --optim sgd --eval-every 1 --save-every 100
rm -rf $W/init
step "mayekqa generate"
$PK $M -m bench.mayekqa generate --backend hf --model $W/sft/final --name mini4b --items $D/qa.jsonl --out $W/qa.jsonl \
  --batch 2 --max-new 20 --block
step "second pass"
$M pilots/make_topup.py $SFT_V4 $W/topup.jsonl
$PK $M pilots/lora_train.py --model $W/sft/final --train $W/topup.jsonl --out $W/top/lora --merge $W/top/final \
  --max-rows 16 --max-len 128
$M - <<PY
import glob
from safetensors import safe_open
def get(d, k=None):
    for f in sorted(glob.glob(d + "/*.safetensors")):
        with safe_open(f, "pt") as s:
            for key in s.keys():
                if (k is None and "mlp.down_proj" in key) or key == k:
                    return key, s.get_tensor(key).float()
k, a = get("$W/sft/final"); _, b = get("$W/top/final", k)
print("merged:", k, a.shape == b.shape, "largest change", (a - b).abs().max().item())
PY
for v in sft top; do
  step "gguf $v"
  PYTHONPATH=$LC/gguf-py $PK $M $LC/convert_hf_to_gguf.py $W/$v/final --outtype bf16 --outfile $W/bf16.gguf
  rm -rf $W/$v
  $LC/build/bin/llama-quantize $W/bf16.gguf $W/q8-$v.gguf Q8_0 > $W/quantize.log 2>&1
  [ -s $W/calib.txt ] || $M pilots/calib_text.py $D/sft.val.jsonl $W/calib.txt --seed-rows $SFT_V4
  step "imatrix $v"
  $PK $LC/build/bin/llama-imatrix -m $W/q8-$v.gguf -f $W/calib.txt -o $W/imatrix-$v.gguf -c 512 -b 512 --chunks 4 \
    --no-ppl --parse-special -t 4 > $W/imatrix.log 2>&1 || { tail $W/imatrix.log; exit 1; }
  $LC/build/bin/llama-quantize --imatrix $W/imatrix-$v.gguf $W/bf16.gguf $W/q4-$v.gguf Q4_K_M > $W/quantize.log 2>&1
  rm -f $W/bf16.gguf $W/q8-$v.gguf
  step "llama-server $v"
  $LC/build/bin/llama-server -m $W/q4-$v.gguf -c 2048 -t 4 --port 8095 -np 1 > $W/server.log 2>&1 & SP=$!
  until curl -s localhost:8095/health | grep -q ok; do sleep 2; kill -0 $SP 2>/dev/null || { tail $W/server.log; exit 1; }; done
  $M - <<PY
import sys
sys.path.insert(0, "$R")
from bench.mayekqa import complete_llamacpp, prompt, load_block, BLOCK
print(complete_llamacpp([prompt("ꯅꯍꯥꯛ ꯀꯅꯥꯅꯣ?")], "http://127.0.0.1:8095", 20, block=load_block(BLOCK)))
PY
  kill $SP; wait $SP 2>/dev/null || true
  grep -E "n_vocab|n_embd|n_layer" $W/server.log | head -5
done
step "same GGUF metadata"
for v in sft top; do
  PYTHONPATH=$LC/gguf-py $M $LC/gguf-py/gguf/scripts/gguf_dump.py --json --json-array --no-tensors $W/q4-$v.gguf > $W/meta-$v.json
done
$M - <<PY
import json
a, b = (json.load(open(f"$W/meta-{v}.json"))["metadata"] for v in ("sft", "top"))
skip = ("general.", "quantize.imatrix.file")   # the model's name and the path of each file's own matrix
diff = sorted(k for k in a.keys() | b.keys() if not k.startswith(skip) and a.get(k) != b.get(k))
print(len(a), "keys; chat template", len(str(a.get("tokenizer.chat_template", {}).get("value", ""))), "chars; differ:", diff)
assert not diff
PY
ls -la $W
step "4B-SHAPED OK"
