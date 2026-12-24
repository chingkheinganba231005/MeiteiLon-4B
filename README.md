# MeiteiLon-4B

The next Meitei Mayek language model: Qwen3.5-4B-Base with MeiteiLon's Meitei Mayek vocabulary, continued
pretraining on Manipuri text and a new chat dataset. The aim is a chatbot that answers everyday,
general-knowledge and reasoning questions in Meitei Mayek, and gives the same right answer to every way of
asking the same question (ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯩ ꯀꯧꯒꯦ and ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ both ask "what is your name"), casual or formal,
and with typing slips.

**Status:** being prepared on CPU (progress below). No 4B model has been trained yet. The deployed model is
still [MeiteiLon-2B](https://github.com/chingkheinganba231005/MeiteiLon-2B) v4, and this repository starts from
its code, data pipeline and benchmarks.

## Progress

Updated 24 Dec 2026.

**The finish line** is one GPU run whose 4B beats MeiteiLon-2B v4 in the notebook's final test, both as 8-bit
files: more of the knowledge questions right in MayekQA and in its reworded set, the behaviour questions at
least as good, at least 95% of answers in Meitei Mayek, and translation at least as good. Only then does the
notebook upload the 4B.

| step | state |
|---|---|
| 1. Rehearse the GPU pipeline on CPU, with a real 0.8B and a 4B-shaped model | done |
| 2. GPU notebook: resumable, checkpoints on Drive, uploads only if the 4B wins | drafted; waits on steps 3 and 4 |
| 3. Choose the chat data (SFT v5) with LoRA pilots on v4 | 22 arms done (told-name rows: U's pass against control W, unless arm Y's do too); Y running, then J and a better 4-bit file: about 9 hours of CPU |
| 4. Native-speaker sheets (`sheets/`) | waiting for the native speaker: none of the five back yet |
| 5. Rebuild the data with 3 and 4, set the notebook, rehearse it again | after 3 and 4 |
| 6. The GPU run, an estimated 18 hours on an A100 80GB | after 5 |

What stands between now and the GPU run: the last pilots, about 9 hours of CPU, and the filled sheets.

What the pilots show so far: v4's 4-bit file as the apps run it, against the same file trained on the chat
data chosen so far (arm T), and on the same data with 128 of its rows repeated, which changes the training
order (control W). That alone moves these scores by up to 10. The pilots choose the data; they do not
predict the 4B's scores.

| test | v4 | chosen data | another order |
|---|---:|---:|---:|
| who-test: its own name, its maker, the user's name (167) | 64 | 163 | 153 |
| the same, only wordings the chosen data never trains (32) | 15 | 31 | 25 |
| small talk, alone and in chats (204) | 35 | 172 | 168 |
| the same, only wordings the chosen data never trains (38) | 2 | 30 | 29 |
| MayekQA behaviour questions (10) and their rewordings (17) | 7, 11 | 10, 17 | 10, 17 |
| MayekQA knowledge questions asked in Mayek (105) and reworded (255) | 12, 26 | 12, 23 | 10, 19 |

So the chat data fixes most of how the model talks about itself and with the user, but not what it knows when
asked in Meitei Mayek, and that is what the finish line asks for. No pilot has moved it further than the
training order alone does (up to 4 of the 105): the best, a glossary drill, gets 17 against 16 without the
drill (arm J drills the whole glossary). The gain has to come from the 4B's size and full training. Qwen3.5-4B knows more than the 2B when asked in English (79 against 71 of 87), but whether it
also reads and writes Meitei Mayek better, only the GPU run can show. Details:
[`docs/PLAN_4B.md`](docs/PLAN_4B.md) and [`results/pilots/README.md`](results/pilots/README.md).

## Why 4B

Asked MayekQA's general questions in English, Qwen3.5-2B gets 71 of 87 right, the 4B 79 and the 9B 78, so
size buys knowledge up to 4B. MeiteiLon-2B v4 answers 95% in English but only 13% in Meitei Mayek: it loses
the answers reading and writing the script. The 4B run is meant to fix both at once. Details and the plan:
[`docs/PLAN_4B.md`](docs/PLAN_4B.md).

## Layout

| folder | what is in it |
|---|---|
| `mayek/` | Meitei Mayek script tools: normalization, Bengali→Mayek transliteration, orthography |
| `data_pipeline/` | pretraining corpus, parallel data, chat and SFT data builders |
| `tokenizer/`, `training/` | vocabulary extension, embedding stage, continued pretraining, SFT |
| `bench/` | MayekQA (general knowledge in Mayek), MayekBench, translation and transliteration tests |
| `pilots/` | CPU LoRA pilots on v4 that decide the 4B's chat data |
| `rehearsal/` | the GPU pipeline rehearsed on CPU with a real 0.8B and a 4B-shaped model |
| `sheets/` | native-speaker fill-in sheets (spelling, chat naturalness, sentence structure) |
| `results/` | MeiteiLon-2B baselines the 4B has to beat |
| `trackb/` | small from-scratch models for testing data mixtures on CPU |
| `notebooks/` | the 4B GPU notebook (draft, not ready to run) and the 2B one for reference |
| `docs/` | 4B plan, data card, the 2B project's details |

## Tests

```
pip install -r requirements.txt pytest
python -m pytest tests
```

Licence: Apache-2.0 for the code. Each dataset keeps its own licence (`docs/DATA_CARD.md`).
