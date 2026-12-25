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

Updated 25 Dec 2026.

**The finish line** is one GPU run whose 4B beats MeiteiLon-2B v4 in the notebook's final test, both as 8-bit
files: more of the knowledge questions right in MayekQA and in its reworded set, the behaviour questions at
least as good, at least 95% of answers in Meitei Mayek, and translation at least as good. Only then does the
notebook upload the 4B.

| step | state |
|---|---|
| 1. Rehearse the GPU pipeline on CPU, with a real 0.8B and a 4B-shaped model | done |
| 2. GPU notebook: resumable, checkpoints on Drive, uploads only if the 4B wins | drafted; its own cells ran on CPU with a tiny model, through runtime resets, checkpoints and models half uploaded to Drive, the tests and the upload (`rehearsal/run_notebook.py`); waits on step 4 |
| 3. Choose the chat data (SFT v5) with LoRA pilots on v4 | done: 24 arms; the told-name rows (arm Y) go in, the glossary drill (arm J) stays out, and the 4-bit file's importance matrix reads the seed's conversations too |
| 4. Native-speaker sheets (`sheets/`) | waiting for the native speaker: none of the five back yet |
| 5. Rebuild the data with 3 and 4, set the notebook, rehearse it again | after 3 and 4 |
| 6. The GPU run, an estimated 19 hours on an A100 80GB | after 5 |

What stands between now and the GPU run: the filled sheets, then the rebuild and rehearsal of step 5.

What the pilots show so far: v4's 4-bit file as the apps run it, against the same file trained on the chat data
chosen so far (arm Y), and on the same data with its 128 told-name rows swapped for 128 repeated rows (control W,
which trains in the same order). The same rows in another order (arm T) move these scores by up to 10, so the
pilots choose the data; they do not predict the 4B's scores.

| test | v4 | chosen data | without the told-name rows |
|---|---:|---:|---:|
| who-test: its own name, its maker, the user's name (167) | 64 | 159 | 153 |
| the same, only wordings the chosen data never trains (32) | 15 | 26 | 25 |
| small talk, alone and in chats (204) | 35 | 173 | 168 |
| the same, only wordings the chosen data never trains (38) | 2 | 28 | 29 |
| MayekQA behaviour questions (10) and their rewordings (17) | 7, 11 | 10, 17 | 10, 17 |
| MayekQA knowledge questions asked in Mayek (105) and reworded (255) | 12, 26 | 7, 22 | 10, 19 |

So the chat data fixes most of how the model talks about itself and with the user, and the told-name rows bring
the user's name back after they give it: 199 of 240 chats with rare names, against 132 without them. These
gains come from a second pass in which those rows are 71% of the data; in the full v5 data they are 2.2%, so
the notebook also tests the 4B after the same pass and uploads whichever 4B beats v4 and talks better. It does not
fix what the model knows when asked in Meitei Mayek, and that is what the finish line asks for. No pilot has
moved that by more than chance. Drilling all 3,539 words of a glossary eight times (arm J) puts the words into
translated sentences but not into the answers, and costs translation quality, so it stays out. The chosen
data's 29 of the 360 against v4's 38 is 10 gained and 19 lost (p = 0.14), and the same rows in another order
move it by up to 4 of the 105. The gain has to come from the 4B's size
and full training. Qwen3.5-4B knows more than the 2B when asked in English (79 against 71 of 87), but whether it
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
