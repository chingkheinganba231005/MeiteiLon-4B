#!/bin/bash
# The pilot's test set (T1) and training files A-G, into $PILOT_OUT. Deterministic (fixed seeds).
set -eu
. "$(dirname "$0")/env.sh"
cd "$REPO"
$PY pilots/make_pilot.py          # test_T1, train_A (questions as written), train_B (half reworded)
$PY pilots/make_names_pilot.py    # train_C: A + 1,600 name translation rows
$PY pilots/make_pivot_pilot.py    # train_D: A + 1,286 thinking rows
$PY pilots/make_reading_pilot.py  # train_E: A + 2,000 Mayek -> English rows
$PY pilots/make_sound_pilot.py    # train_F: C + 2,000 sound-spelling rows
$PY pilots/make_sound_pilot.py --write  # train_G: C + the same 2,000, sound to Mayek
