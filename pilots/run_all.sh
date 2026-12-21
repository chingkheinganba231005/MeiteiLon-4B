#!/bin/bash
# The whole pilot as it ran on 4 CPU cores (about 15 hours): v4, then arms A-E, then one table.
set -eu
. "$(dirname "$0")/env.sh"
D=$(dirname "$0")
"$D/make_data.sh"
"$D/run_arm.sh" v4
for a in A B C D E; do "$D/run_arm.sh" lora$a "$OUT/train_$a.jsonl"; done
$PY "$D/summarize.py" | tee "$OUT/summary.md"
