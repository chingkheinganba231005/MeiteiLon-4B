# MeiteiLon-4B

The next Meitei Mayek language model: Qwen3.5-4B-Base with MeiteiLon's Meitei Mayek vocabulary, continued
pretraining on Manipuri text and a new chat dataset. The aim is a chatbot that answers everyday,
general-knowledge and reasoning questions in Meitei Mayek, and gives the same right answer to every way of
asking the same question (ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯩ ꯀꯧꯒꯦ and ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ both ask "what is your name"), casual or formal,
and with typing slips.

**Status:** being prepared on CPU. No 4B model has been trained yet. The deployed model is still
[MeiteiLon-2B](https://github.com/chingkheinganba231005/MeiteiLon-2B) v4, and this repository starts from its
code, data pipeline and benchmarks.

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
