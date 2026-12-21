# Paths shared by the pilot and rehearsal scripts (source it). Set any of them in the environment to override.
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
WORK=${WORK:-$HOME/work}                                  # models, data and outputs
PY=${PY:-python}                                          # Python with requirements.txt installed
LLAMA=${LLAMA:-$WORK/llama.cpp}                           # llama.cpp checkout with llama-server and llama-quantize built
IT2PKGS=${IT2PKGS:-}                                      # extra PYTHONPATH for IndicTrans2 (MayekQA scoring)
V4_HF=${V4_HF:-$WORK/v4_hf}                               # MeiteiLon-2B v4, HF format
V4_GGUF=${V4_GGUF:-$WORK/meiteilon-2b-v4-Q4_K_M.gguf}     # the apps' v4 file
SFT_V4=${SFT_V4:-$WORK/sft/sft_v4.jsonl}                  # v4's SFT rows
PILOT_OUT=${PILOT_OUT:-$WORK/pilot}
OUT=$PILOT_OUT
export REPO WORK V4_HF SFT_V4 PILOT_OUT MM_DATA=${MM_DATA:-$WORK/mm_data} HF_HUB_DISABLE_PROGRESS_BARS=1
mkdir -p "$PILOT_OUT"
