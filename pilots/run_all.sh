#!/bin/bash
# The whole pilot on 4 CPU cores: v4, then arms A-G, then one table. With every test on every arm (the
# runs in results/pilots/ skipped tests that did not bear on an arm) this takes about a day.
set -eu
. "$(dirname "$0")/env.sh"
D=$(dirname "$0")
export TESTS="${TESTS:-t1 qa para think names sound write}"
"$D/make_data.sh"
"$D/run_arm.sh" v4
for a in A B C D E F G; do "$D/run_arm.sh" lora$a "$OUT/train_$a.jsonl"; done
$PY "$D/summarize.py" | tee "$OUT/summary.md"
