#!/bin/bash
# The pilot's test set (T1) and training files A-S, into $PILOT_OUT. Deterministic (fixed seeds).
set -eu
. "$(dirname "$0")/env.sh"
cd "$REPO"
$PY pilots/make_pilot.py          # test_T1, train_A (questions as written), train_B (half reworded)
$PY pilots/make_names_pilot.py    # train_C: A + 1,600 name translation rows
$PY pilots/make_pivot_pilot.py    # train_D: A + 1,286 thinking rows
$PY pilots/make_reading_pilot.py  # train_E: A + 2,000 Mayek -> English rows
$PY pilots/make_sound_pilot.py    # train_F: C + 2,000 sound-spelling rows
$PY pilots/make_sound_pilot.py --write  # train_G: C + the same 2,000, sound to Mayek
$PY pilots/make_glossary_pilot.py # train_H: A + 908 glossary rows; glossary_split.json, glossary_test.json
$PY pilots/make_dose_pilot.py     # train_I: 312 glossary rows at four doses + 300 of A's rows; dose_test.json
$PY pilots/make_drill_pilot.py    # train_J: A + 3,539 glossary words drilled 8 times; drill_words.json
$PY pilots/make_contrast_pilot.py K  # train_K: A + 192 rows telling apart the assistant's name, the user's and who made the assistant
$PY pilots/make_contrast_pilot.py M  # train_M: K + 112 rows, the my-name questions after the user gave a name among them
$PY pilots/make_casual_pilot.py L # train_L: K + 302 rows of small talk, alone and after its context
$PY pilots/make_casual_pilot.py N # train_N: M + L's 302 + 56 chats asking the assistant's name and "how are you?"
# train_O: A with v5's own seed rows in place of v4's, from a v5 build (without the glossary drill)
[ -s "$PILOT_OUT/sft_v5_O.jsonl" ] || $PY -m data_pipeline.build_chat --base "$MM_DATA/sft/sft_v3_nollama.jsonl" \
  --out "$PILOT_OUT/sft_v5_O.jsonl" --reword 0.5 --seed-think --pivot-frac 0.4 --contrast 96 --casual 112 --fix-spelling
$PY pilots/make_v5_pilot.py O
# train_Q: train_O with a quarter of its questions in the web spelling, from a v5 build with --web-spelling 0.25
[ -s "$PILOT_OUT/sft_v5_Q.jsonl" ] || $PY -m data_pipeline.build_chat --base "$MM_DATA/sft/sft_v3_nollama.jsonl" \
  --out "$PILOT_OUT/sft_v5_Q.jsonl" --reword 0.5 --seed-think --pivot-frac 0.4 --contrast 96 --casual 112 --fix-spelling --web-spelling 0.25
$PY pilots/make_v5_pilot.py Q
$PY pilots/make_v5_pilot.py R     # train_R: train_O + its seed rows asked in the other register
$PY pilots/make_v5_pilot.py S     # train_S: train_O + train_Q's retyped questions as new rows
$PY pilots/make_v5_pilot.py T     # train_T: train_O + R's twins + S's twins
$PY pilots/make_v5_pilot.py U     # train_U: train_T + each name dialog 16 times more with train-only names
