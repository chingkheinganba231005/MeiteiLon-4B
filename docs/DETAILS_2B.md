# MeiteiLon LLM: technical details

The goal is an open, natively **Meetei Mayek** (ꯃꯤꯇꯩ ꯃꯌꯦꯛ) reasoning language model for Manipuri
(Meiteilon), built so that most of the work runs on CPU and the GPU stages are short and turnkey.

> The technical record behind MeiteiLon LLM; the overview is in the [README](../README.md). Measured results are in [`results/`](../results/) and the critical review
> of the original plan is in [`docs/PLAN_REVIEW_2B.md`](PLAN_REVIEW_2B.md).

## Key findings so far

* **Every mainstream open tokenizer falls back to raw bytes on Mayek.** Qwen3/3.5/4, gpt‑oss,
  Mistral‑3, SmolLM3, Granite and OLMo spend 15-17 tokens per word on held-out Mayek, about 3
  tokens per character. The only open model with native Mayek tokens is **Sarvam‑30B/105B**
  (2.0-2.3 tokens/word).
  Details: [`results/fertility_base_tokenizers.md`](../results/fertility_base_tokenizers.md).
* **Our Mayek vocabulary extension fixes this without touching other languages.** We append
  continued‑BPE merges to Qwen3.5's tokenizer, learned with human-written Mayek upweighted 12x.
  With **16K new tokens**, held-out text takes **1.62-1.74 tokens/word**: SMOL 1.65, FLORES+ 1.74,
  web Mayek 1.62. From 8K new tokens on it beats Sarvam's native vocabulary on every test set.
  English, code, Hindi, Bengali and Chinese tokenize exactly as before, and special‑token ids are
  unchanged.
  Details: [`results/fertility_extended.md`](../results/fertility_extended.md).
* **The extension helps before any training.** With mean‑initialised new embeddings, Qwen3.5‑0.8B
  goes from 2.07 to 1.54 bits per byte on held‑out web Mayek (SMOL: 2.19 to 1.46) while reading 10x
  fewer tokens. Details: [`results/bench_lm_bpb.jsonl`](../results/bench_lm_bpb.jsonl).
* **Mayek text written directly by people is scarce.** After cleaning there are 14M characters of
  web Mayek and 10M of professional translations (BPCC), against 395M characters of Bengali‑script
  Manipuri. A syllable‑aware **Bengali→Mayek transliterator** (`mayek/translit.py`) with
  legacy‑font repair is therefore a core component. It handles lonsum codas, onset clusters and
  the NUNG/NGOU‑LONSUM rule.
* **Spelling conventions differ, and we measured them.** Against the expert FLORES+ `mni_Mtei`
  transliteration, the transliterator reaches **3.6% CER** with its rules alone. Professional
  translators writing directly in Mayek (BPCC, SMOL, FLORES+ dev) share a different, consistent
  convention, for example dropping the final -ꯥ (ꯑꯃ, ꯍꯥꯏꯅ). Web Mayek is mixed and often matches
  naive Bengali conversion. Corpus v3 reranks spellings with a lexicon built from professional
  translations: **SMOL round trip 0.6% CER**, FLORES+ 4.6%.
  Details: [`docs/DATA_CARD.md`](DATA_CARD.md) §1.1.
* **Transliterated text is what makes scarce native data usable.** In small from-scratch models
  with only 0.5M native tokens, training on native text alone overfits: held-out native reaches
  1.08 bits/byte and SMOL 1.52. Mixing in transliterated text brings these to 0.72 and 0.92.
  Native data is therefore capped at about 4 epochs, and transliterated text fills the budget.
  Details: `trackb/`, [`results/trackb_ablations.md`](../results/trackb_ablations.md).
* **A 27M-parameter model trained here on CPU already models Mayek far better than Qwen3.5‑0.8B.**
  Mayek TinyLM (d=384, 8 layers, 50M tokens on corpus v3) reaches 0.80 bits/byte on gold FLORES+,
  0.77 on IN22‑Gen and 0.82 on SMOL, against 1.92–2.42 for Qwen3.5‑0.8B‑Base on the same text. It
  loads as a standard `Qwen3ForCausalLM` and serves as the data scorer and the baseline the large
  model must beat. Details: [`results/tinylm_final.md`](../results/tinylm_final.md).
* **MayekBench v0** uses FLORES+ `mni_Mtei` (gold), SMOL (gold), IN22‑Gen and IN22‑Conv (gold),
  the BPCC held-out pairs, SIB‑200 (gold where FLORES+ covers it), XorQA‑In and GSM8K translated
  with IndicTrans2 (1,142 problems). The training data has no 8‑gram overlap with any of them
  (17 IN22 items whose English is also in BPCC train are left out).
  Details: [`docs/DATA_CARD.md`](DATA_CARD.md).

* **The first chat model failed at everyday questions because of its instruction data.** On
  MayekQA, 130 questions typed the way people use the chat box, the released Q4_K_M model answers
  5.7% of the general and Manipur questions and passes 20% of the behaviour checks. It
  refuses with "as an AI language model" even for "Where is Manipur?", and 21 of its answers put a
  place or a person in New York. The machine-translated Alpaca data taught this: it holds
  1,887 refusals and "as an AI" answers and almost no short questions. SFT v4
  (`data_pipeline/build_chat.py`) drops those rows. It adds everyday conversations translated from
  Dolly, no_robots and OASST2, the same conversations in English and as "think in English" rows
  (the `<think>` block restates the question and answer in English), hand-written identity and
  small-talk rows, Manipuri Wikipedia QA, and questions asked after an earlier exchange (the apps
  send the last exchange with every message).
* **The chat model misspells words the way its instruction data does.** It writes a full consonant
  where a lonsum letter belongs (ꯉꯃꯍꯜꯂꯤ for ꯉꯝꯍꯜꯂꯤ, ꯑꯗꯣꯃꯒꯤ for ꯑꯗꯣꯝꯒꯤ) or ꯌ for ꯏ (ꯑꯩꯈꯣꯌ for ꯑꯩꯈꯣꯏ). The
  word sounds nearly right, since a bare consonant is read with a short "a", but it is wrong.
  `data_pipeline/spelling.py` counts a word as misspelt when swapping those letters gives a common
  BPCC word that is at least 20 times as frequent as the word itself (BPCC has a few such errors as
  well: ꯃꯈꯣꯌꯒꯤ 39 times, ꯃꯈꯣꯏꯒꯤ 3,441 times). ꯌ after ꯥ or ꯣ is also judged by its stem, because the
  Alpaca set spells suffixes differently from BPCC (ꯃꯈꯣꯌꯅꯥ, where BPCC writes ꯃꯈꯣꯏꯅ); loanwords whose
  ꯌ starts a syllable (ꯅꯥꯔꯥꯌꯅ) are left alone. Per 1,000 words:

  | text | misspelt |
  |---|---:|
  | v3 chat model, MayekQA answers | 77.6 |
  | machine-translated Alpaca (SFT v3) | 71.8 |
  | natively written web Mayek (10% of pretraining) | 43.7 |
  | transliterated text (46% of pretraining) | 5.0 |
  | SMOL references | 3.3 |
  | BPCC (held-out pairs) | 0.9 |
  | IndicTrans2 conversations (SFT v4) | 0.3 |
  | SFT v4, all answers after correction | 0.2 |

  The model's rate and the letters it gets wrong (ꯏ, then ꯛ and ꯝ) match the Alpaca rows, so v4
  corrects them (315,308 words) before training. Most of the words flagged in SMOL are real
  misspellings too. MayekQA and `bench/app_mt.py` report the rate for each model.
* **The apps' repetition penalty adds misspellings, and blocking the misspelt tokens removes most.**
  The vocabulary has whole-word tokens for many misspellings (ꯃꯈꯣꯌꯒꯤ as well as ꯃꯈꯣꯏꯒꯤ) and pieces
  that only misspelt words are built from (' ꯉꯃꯍ' + 'ꯜꯂꯤ'). A repetition penalty lowers the token the
  model has just used, so when a word comes up again its misspelt twin, which carries no penalty, can
  win. MayekQA answers of the released Q4_K_M, greedy, the apps' prompt:

  | decoding | knowledge | behaviour | misspelt per 1,000 words | words with ꯌ for ꯏ | answers that loop |
  |---|---:|---:|---:|---:|---:|
  | repeat penalty 1.1 (the apps) | 5.7 | 20 | 77.6 | 245 | 17 |
  | no penalty | 8.6 | 30 | 49.1 | 213 | 50 |
  | repeat penalty 1.05 | 7.6 | 30 | 80.1 | 288 | 27 |
  | DRY 0.8, no repeat penalty | 9.5 | 30 | 80.1 | 288 | 23 |
  | repeat penalty 1.1, 331 tokens blocked (`tokenizer/misspelt_tokens.json`) | 7.6 | 20 | 8.6 | 13 | 17 |

  A loop is a four-word sequence repeated three or more times; knowledge differences of a few points
  are two or three questions. Without the penalty the model loops in 50 of 130 answers, so the
  penalty stays. `data_pipeline/spelling.py --tokens` builds the list from the tokenizer, BPCC and
  the Alpaca set: tokens that correctly spelt words do not use. llama.cpp, llama.rn and wllama take
  it as `logit_bias`, transformers as `bad_words_ids`. v4 has the same vocabulary, so the list
  applies to it unchanged.
* **Translation in the apps is weak in content, not in form.** Run the way the apps run it (their
  instruction, Q4_K_M, greedy; `bench/app_mt.py`), v3 scores chrF++ 25.8 English → Mayek and 32.5
  Mayek → English on 100 FLORES+ sentences, close to its MayekBench scores, and 95-100% of its
  outputs are complete and in the right script, paragraphs included
  (`results/app_mt_v3_q4.json`). The words are what go wrong. v3's instruction data used 29,681 of BPCC's
  114,898 human translation pairs (pretraining saw them all as plain text); v4 adds 16,237 more (the everyday requests and questions, and
  ILCI), varies the instruction wording, and adds multi-sentence texts.
  Details: [`docs/DATA_CARD.md`](DATA_CARD.md) §3,
  [`results/mayekqa_v3_q4.json`](../results/mayekqa_v3_q4.json).
* **v4 doubles the everyday-question score and stops misspelling.** The same MayekQA and translation
  tests, Q4_K_M, greedy, repeat penalty 1.1. v3 as it was deployed; v4 as the apps run it, with the
  331 tokens blocked (without the block v4 scores the same on MayekQA, where 2 of 130 answers differ,
  and within 0.1 chrF++ on translation):

  | | v3 | v4 |
  |---|---:|---:|
  | knowledge (general + Manipur) | 5.7 | 11.4 |
  | general | 6.9 | 12.6 |
  | Manipur | 0.0 | 5.6 |
  | facts SFT v4 teaches, asked in other words | 6.7 | 20.0 |
  | behaviour | 20 | 70 |
  | refusals | 4.2 | 0.0 |
  | mean answer length, characters | 297 | 127 |
  | misspelt per 1,000 words | 77.6 | 0.0 |
  | answers that loop | 17 | 3 |
  | answers over 900 characters | 10 | 0 |
  | translation chrF++, FLORES+ sentences, English → Mayek / Mayek → English | 25.8 / 32.5 | 26.0 / 33.4 |
  | SMOL | 23.6 / 28.4 | 25.1 / 29.4 |
  | paragraphs | 27.8 / 34.6 | 28.7 / 37.0 |

  v4 answers 22 of the 130 questions correctly, v3 9. Facts are still its weak point: it says the
  capital of France is "ꯍ꯭ꯌꯥꯝ" and of China New York, and answers "Who am I?" as if asked about itself.
  It also understands some ways of asking a question and not others: of seven everyday ways to ask
  its name, it answers four correctly. ꯅꯍꯥꯛꯀꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ? works; ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯩ ꯀꯧꯒꯦ? does not.
  [`results/mayekqa_v4_q4.json`](../results/mayekqa_v4_q4.json),
  [`results/app_mt_v4_q4_block.json`](../results/app_mt_v4_q4_block.json).
* **v4 knows most answers in English. They get lost when it reads and writes Mayek.** MayekQA's 105
  general and Manipur questions asked in English (`bench/mayekqa.py generate --english`), Q4_K_M,
  greedy, repeat penalty 1.1, the English answer scored as it is. The Qwen3.5 rows are the official
  instruct models:

  | | general (87) | Manipur (18) |
  |---|---:|---:|
  | Qwen3.5-2B, asked in English | 81.6 | 0.0 |
  | Qwen3.5-4B, asked in English | 90.8 | 22.2 |
  | Qwen3.5-9B, asked in English | 89.7 | 38.9 |
  | v4, asked in English | 95.4 | 5.6 |
  | v4, asked in Mayek, thinking on: the English answer in its thinking | 52.9 | 0.0 |
  | v4, asked in Mayek, thinking on: the Mayek answer after it | 31.0 | 11.1 |
  | v4, asked in Mayek, thinking off (the apps) | 12.6 | 5.6 |

  Size buys knowledge up to 4B: the 4B answers 79 of the 87 general questions, the 2B 71, and the 9B
  78, though the 9B knows more about Manipur (7 of 18, the 4B 4). The next model is therefore the 4B,
  with nearly all of the 9B's knowledge at less than half its training cost. Our training did not cost
  v4 its English knowledge: asked in English, it answers more general questions than Qwen's own 2B
  instruct model (both come from the same base model). Asked in Mayek with thinking off, the way the apps
  run it, it answers 11 of the 87. With thinking on, it first writes the question and its answer in
  English (SFT v4 taught this on 3,661 rows) and then answers in Mayek: 27 of 87. The losses come in two
  steps. Reading: of the 83 general questions it answers in English, 46 come out right in its English
  thinking. In 33 of the other 37 it misread one key word of the question: ꯅꯦꯄꯥꯜ (Nepal) became
  Nigeria, Russia Texas, gold "a chemical element", caterpillar kebab, cows cats. Writing: 21 answers
  right in English turn wrong in Mayek, nearly all through one word, often a name. Paris becomes ꯄꯥꯔꯛ
  ("park"); Mercury, lotus and Thomas Edison come back from the Mayek as "Marha", "banana" and "Tokyo
  Edition". Thinking also loses the assistant's identity: asked who it is, it calls itself an AI helper
  and not MeiteiLon, probably because none of the identity rows was in thinking form (behaviour 70 →
  40). These numbers are without the blocked tokens; v4 misspells 0.5 words per 1,000 with thinking on.
  [`results/mayekqa_en_q4.json`](../results/mayekqa_en_q4.json),
  [`results/mayekqa_v4_q4_think.json`](../results/mayekqa_v4_q4_think.json).

## Pipeline

| step | where | script |
|---|---|---|
| corpus (clean, repair, transliterate, dedup, decontaminate, split) | CPU | `data_pipeline/build_corpus.py` |
| tokenizer extension + fertility | CPU | `tokenizer/extend.py`, `tokenizer/fertility.py` |
| small from‑scratch models and ablations, final TinyLM, export to `transformers` | CPU | `trackb/` (`run_ablations.sh`, `run_final.sh`, `export_hf.py`) |
| extended‑embedding model init | CPU | `training/extend_model.py` |
| pre‑tokenized CPT mixture (+ English/math replay) | CPU | `training/pretokenize.py` |
| parallel data (BPCC, decontaminated) | CPU | `data_pipeline/build_parallel.py` |
| SFT mixture / Mayek math set | CPU (IndicTrans2 1B translation) | `data_pipeline/build_sft.py`, `data_pipeline/build_math.py`, `data_pipeline/translate_it2.py` |
| SFT v4 conversation data (translated chats, seed rows, Wikipedia QA, spelling fixes) | CPU (IndicTrans2 1B translation) | `data_pipeline/build_chat.py`, `data_pipeline/chat_seed.py`, `data_pipeline/spelling.py` |
| embeddings‑only stage, full CPT | GPU | `training/cpt.py` |
| SFT, GRPO with verifiable rewards | GPU | `training/sft.py`, `training/grpo.py` |
| evaluation | CPU/GPU | `bench/lm_bpb.py`, `bench/run_bench.py`, `bench/mayekqa.py`, `bench/app_mt.py` |
| all GPU stages, one click each | Colab | [`notebooks/mayek_gpu_pipeline_2b.ipynb`](../notebooks/mayek_gpu_pipeline_2b.ipynb) |

Every GPU script has been run end to end on CPU with a tiny model of the same architecture
(Qwen3.5 hybrid Gated DeltaNet), including checkpoint resume.

## Repository layout

| path | contents |
|---|---|
| `mayek/` | Unicode utilities, normalization, script purity, Bengali→Mayek transliterator |
| `data_pipeline/` | download, cleaning, deduplication, decontamination, tagged corpus build |
| `tokenizer/` | fertility measurement, Mayek vocabulary extension, embedding initialization |
| `trackb/` | small from‑scratch Mayek language models (CPU‑trainable): ablations, the final TinyLM, export to a standard Qwen3 model |
| `bench/` | MayekBench: script, language modelling, comprehension, math, perturbation tests |
| `training/` | GPU stages: continued pretraining, SFT, GRPO with verifiers |
| `notebooks/` | one‑click Colab notebooks for the GPU stages |
| `docs/` | plan review, data card, results log |

## Quick start

```bash
pip install -r requirements.txt
python -c "from mayek.translit import beng_to_mayek; print(beng_to_mayek('মণিপুরগী লৈবাক'))"
# -> ꯃꯅꯤꯄꯨꯔꯒꯤ ꯂꯩꯕꯥꯛ
```

## License

Code: Apache‑2.0. Every data source keeps its own license; see `docs/DATA_CARD.md`.
