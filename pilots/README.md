# CPU pilots

Small LoRA fine-tunes of MeiteiLon-2B v4 on a 4-core CPU, each testing one kind of chat-data row before it
goes into the 4B's SFT mix. Every arm trains on the same 1,000 questions v4 was already trained on, plus its
own extra rows, for one pass, then answers the tests through llama-server with the apps' settings.

| arm | training rows | question it answers |
|---|---|---|
| v4 | none | the baseline |
| A | 1,000 trained questions as written | the control: does one more pass alone change anything? |
| B | the same, half of them reworded or mistyped | do rewordings in training make answers stable to rewording? |
| C | A + 1,600 name translation rows (Manipuri Wikipedia titles) | does it read and write names better? |
| D | A + 1,286 thinking rows (seed questions and chats) | does thinking mode read the question better? |
| E | A + 2,000 Mayek → English rows (BPCC) | does more reading practice fix misread words? |
| F | C + 2,000 rows writing Mayek in Latin letters by sound (`mayek/romanize.py`) | does knowing the sound of each letter help read unseen names? |
| G | C + the same 2,000 the other way, Latin sound spelling to Mayek (`--write`) | does writing by sound help write names in Mayek? |

Tests:

| test | what it is |
|---|---|
| T1 | 200 other trained questions, as written, reworded and mistyped; chrF++ against the trained answer, and against the arm's answer to the question as written ("same") |
| MayekQA | `bench/mayekqa.jsonl` |
| MayekQA-para | `bench/mayekqa_para.jsonl`, the same questions reworded |
| think | MayekQA with thinking on; `reading_score.py` scores the question it read against the English original |
| names | 236 held-out names translated both ways, from `data/names_split.json` |
| sound | the same 236 Mayek names written in Latin letters by sound, against `mayek/romanize.py` |
| write | the other way: each name's sound spelling written in Mayek, against the name |

## Running

```
pilots/setup.sh            # llama.cpp, v4 weights and app file, BPCC, v4's SFT rows (~10 GB)
pilots/make_data.sh        # test_T1 and train_A..G into $PILOT_OUT (same seeds, same files every time)
pilots/run_arm.sh v4
pilots/run_arm.sh loraB "$PILOT_OUT/train_B.jsonl"
python pilots/summarize.py
python pilots/paired.py v4 loraA loraB   # reworded MayekQA question by question, with a sign test
python pilots/paired.py --set think v4 loraA loraD   # also --set qa, --set read, --set names
python pilots/writing_step.py v4 loraA loraD          # answers right in English but lost in Mayek
# with the arm's llama-server up (after its think test is scored): translate those English answers
python pilots/translate_step.py generate http://127.0.0.1:8090 loraD
python -m bench.mayekqa score "$PILOT_OUT/translate_loraD.jsonl"
python pilots/translate_step.py compare v4 loraD      # thinking against translating, question by question
```

`run_all.sh` does all of it, every test on every arm, in about a day on 4 cores. Paths are set in `env.sh` and can be overridden
from the environment. MayekQA scoring back-translates answers with IndicTrans2: point `IT2PKGS` at its
packages if they are not installed in the main environment.

Results so far are in `results/pilots/`.
