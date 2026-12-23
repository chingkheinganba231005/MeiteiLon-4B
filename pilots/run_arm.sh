#!/bin/bash
# One pilot arm: optionally a LoRA on v4, then the tests through llama-server with the apps' settings
# (greedy, repeat penalty 1.1, misspelt tokens blocked), then scoring.
#   pilots/run_arm.sh v4                                  # v4 itself
#   pilots/run_arm.sh loraA "$PILOT_OUT/train_A.jsonl"     # LoRA on train_A, then the tests
# TESTS chooses the tests (default: t1 qa para think names; also: web, sound, write, glossary, dose, seed, contrast, casual, told). MAX_ROWS=16 trains on 16 rows (smoke test).
# SEED=1 trains with another seed: the rows in another order, the adapter from another start.
set -eu
. "$(dirname "$0")/env.sh"
NAME=$1; TRAIN=${2:-}
TESTS=${TESTS:-t1 qa para think names}
PORT=${PORT:-8090}; URL=http://127.0.0.1:$PORT
LORA=()
if [ -n "$TRAIN" ]; then
  echo "train $NAME $(date -u)"
  $PY "$REPO/pilots/lora_train.py" --model "$V4_HF" --train "$TRAIN" --out "$OUT/lora_$NAME" ${MAX_ROWS:+--max-rows $MAX_ROWS} ${SEED:+--seed $SEED}
  PYTHONPATH="$LLAMA/gguf-py" $PY "$LLAMA/convert_lora_to_gguf.py" --base "$V4_HF" --outfile "$OUT/lora_$NAME.gguf" \
    --outtype f16 "$OUT/lora_$NAME"
  LORA=(--lora "$OUT/lora_$NAME.gguf")
fi
echo "test $NAME $(date -u)"
"$LLAMA/build/bin/llama-server" -m "$V4_GGUF" ${LORA[@]+"${LORA[@]}"} -c 4096 -t "${THREADS:-4}" --port "$PORT" -np 1 \
  --cache-ram 0 > "$OUT/server_$NAME.log" 2>&1 & SP=$!
trap 'kill $SP 2>/dev/null || true' EXIT
until curl -s "$URL/health" | grep -q ok; do
  sleep 2; kill -0 $SP 2>/dev/null || { echo "server died"; tail "$OUT/server_$NAME.log"; exit 1; }
done
cd "$REPO"
for t in $TESTS; do
  case $t in
    t1) $PY pilots/eval_t1.py "$URL" "$NAME" "$OUT/t1_$NAME.json" ;;
    qa) $PY -m bench.mayekqa generate --backend llamacpp --url "$URL" --name "$NAME" --block \
          --items bench/mayekqa.jsonl --out "$OUT/mayekqa_$NAME.jsonl" ;;
    para) $PY -m bench.mayekqa generate --backend llamacpp --url "$URL" --name "$NAME" --block \
          --items bench/mayekqa_para.jsonl --out "$OUT/mayekqa_para_$NAME.jsonl" ;;
    web) $PY -m bench.mayekqa generate --backend llamacpp --url "$URL" --name "$NAME" --block \
          --items bench/mayekqa_web.jsonl --out "$OUT/mayekqa_web_$NAME.jsonl" ;;
    think) $PY -m bench.mayekqa generate --backend llamacpp --url "$URL" --name "$NAME-think" --block --think \
          --max-new 500 --out "$OUT/think_$NAME.jsonl" ;;
    names) $PY pilots/eval_names.py "$URL" "$NAME" "$OUT/names_$NAME.json" ;;
    sound) $PY pilots/eval_sound.py "$URL" "$NAME" "$OUT/sound_$NAME.json" ;;
    write) $PY pilots/eval_sound.py "$URL" "$NAME" "$OUT/write_$NAME.json" --write ;;
    glossary) $PY pilots/eval_glossary.py "$URL" "$NAME" "$OUT/glossary_$NAME.json" ;;
    dose) $PY pilots/eval_dose.py "$URL" "$NAME" "$OUT/dose_$NAME.json" ;;
    seed) $PY pilots/eval_seed.py "$URL" "$NAME" "$OUT/seed_$NAME.json"
          $PY pilots/eval_seed.py "$URL" "$NAME" "$OUT/seedrw_$NAME.json" --reworded ;;
    contrast) $PY pilots/eval_contrast.py "$URL" "$NAME" "$OUT/contrast_$NAME.json" ;;
    casual) $PY pilots/eval_casual.py "$URL" "$NAME" "$OUT/casual_$NAME.json" ;;
    told) $PY pilots/eval_told.py "$URL" "$NAME" "$OUT/told_$NAME.json" ;;
    *) echo "unknown test $t"; exit 1 ;;
  esac
done
kill $SP; wait $SP 2>/dev/null || true; trap - EXIT
# Scoring back-translates the Mayek answers into English with IndicTrans2.
for t in $TESTS; do
  case $t in
    qa) PYTHONPATH="$IT2PKGS" $PY -m bench.mayekqa score "$OUT/mayekqa_$NAME.jsonl" --items bench/mayekqa.jsonl \
          --out "$OUT/mayekqa_scores_$NAME.json" ;;
    para) PYTHONPATH="$IT2PKGS" $PY -m bench.mayekqa score "$OUT/mayekqa_para_$NAME.jsonl" --items bench/mayekqa_para.jsonl \
          --out "$OUT/mayekqa_para_scores_$NAME.json" ;;
    web) PYTHONPATH="$IT2PKGS" $PY -m bench.mayekqa score "$OUT/mayekqa_web_$NAME.jsonl" --items bench/mayekqa_web.jsonl \
          --out "$OUT/mayekqa_web_scores_$NAME.json" ;;
    think) PYTHONPATH="$IT2PKGS" $PY -m bench.mayekqa score "$OUT/think_$NAME.jsonl" --out "$OUT/think_scores_$NAME.json"
          $PY pilots/reading_score.py "$OUT/think_$NAME.jsonl" > "$OUT/reading_$NAME.json" ;;
  esac
done
echo "ARM $NAME DONE $(date -u)"
