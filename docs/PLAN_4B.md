# MeiteiLon-4B plan

Last updated 21 Dec 2026.

## Goal

A Meitei Mayek chatbot that answers everyday, general-knowledge and reasoning questions in Meitei Mayek,
and understands a question however it is worded (ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯩ ꯀꯧꯒꯦ / ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ). The long-term
target is to get close to the best open Chinese models when they answer in Meitei Mayek.

Recipe: the same as MeiteiLon-2B, on Qwen3.5-4B-Base:

1. add the 16,384 Meitei Mayek tokens;
2. train only the new embeddings;
3. continued pretraining on the same 200M-token mix;
4. SFT on a new chat dataset (v5).

Qwen3.5 0.8B, 2B and 4B share one tokenizer, so the extended tokenizer and the pretokenized pretraining data
carry over unchanged.

## What MeiteiLon-2B v4 tells us

MayekQA (`bench/mayekqa.jsonl`): 87 general questions, 18 about Manipur and 25 on behaviour, all asked in
Meitei Mayek. Percent of general questions answered correctly:

| | general |
|---|---:|
| Qwen3.5-2B, asked in English | 81.6 |
| Qwen3.5-4B, asked in English | 90.8 |
| Qwen3.5-9B, asked in English | 89.7 |
| v4, asked in English | 95.4 |
| v4, thinking on: the English answer inside its thinking | 52.9 |
| v4, thinking on: the Mayek answer | 31.0 |
| v4, thinking off (as the apps run it) | 12.6 |

* **Size.** Knowledge grows up to 4B and stops there: 71, 79 and 78 of 87 for 2B, 4B and 9B. On the Manipur
  questions the official models get 0, 4 and 7 of 18. So the next model is the 4B.
* **Reading.** v4 knows the answers in English but misreads key words in the Mayek question: Nepal becomes
  Nigeria, cows become cats.
* **Writing.** 21 answers that are right in English come out wrong in Mayek (Paris → ꯄꯥꯔꯛ, "park").
* The words it misreads are in the parallel data 100 to 350 times (Nepal 101, cow 112, gold 312), so the
  gap is in learning to use them, not in missing vocabulary.

Details: [`DETAILS_2B.md`](DETAILS_2B.md), results in `results/mayekqa_*`.

## GPU run (the only step on the user's side)

One resumable notebook on one A100 80GB. Estimated from the 2B run (about 10 h), not measured:

| stage | time |
|---|---|
| embedding stage | ~45 min |
| continued pretraining | ~12 h |
| SFT | ~3 h |
| evaluation and GGUF | ~1 h |
| **total** | **~17 h** |

A 40 GB card is too tight for full-parameter pretraining of the 4B: an estimated 36-38 GB even with 8-bit
Adam. Like the 2B notebook, the 4B notebook will upload the model only if it beats v4 on MayekQA and on the
app-style translation tests.

## Done on CPU

**Rehearsal** (`rehearsal/`) of every notebook stage on this 16 GB, 4-core machine:

* Real Qwen3.5-0.8B-Base, all stages with Adafactor: extend, embedding stage (peak 7.0 GB), full
  pretraining (8.0 GB), SFT, MayekQA, GGUF Q4_K_M, llama-server.
* 4B-shaped model: the 4B's real widths, heads, tied embeddings and vocabulary, with 4 layers. Extend, SFT
  (length 128, 9.1 GB), MayekQA, GGUF Q4_K_M (834 MB) and llama-server all run. Its full pretraining step
  does not fit in 16 GB. That step is the one GPU-only stage, and the 0.8B ran the same code.

**Knowledge ceilings** (above) and the v4 baselines in `results/`.

## Open data questions, and how each gets answered

1. **The chat data mix (SFT v5).** CPU LoRA pilots on v4 (`pilots/`). Each arm adds one kind of row to the
   same 1,000 trained questions, and is tested on rewordings, MayekQA, names and thinking-mode reading:

   | arm | adds |
   |---|---|
   | A | nothing (the control) |
   | B | rewords half of the questions |
   | C | 1,600 name translation rows |
   | D | 1,286 thinking rows |
   | E | 2,000 Mayek → English reading rows |

   Running now. Results go to `results/pilots/`.
2. **Spelling of the endings -ꯗ/-ꯗꯥ, -ꯕ/-ꯕꯥ, -ꯒ/-ꯒꯥ.** The transliterated text is 46% of pretraining. It
   writes these endings with ꯥ 83-96% of the time, while the chat data and v4's answers write them without
   ꯥ about 99% of the time (`results/final_aa.json`). If the native speaker's ruling in
   `sheets/manipuri_spelling_check.xlsx` confirms the shorter form, the transliterator picks per word for
   these consonants too, and the text is rebuilt and re-tokenized before the GPU run.
3. **Quality of the machine-translated chats and of the transliteration.** Native-speaker check sheets
   (`sheets/`). The ratings decide how much of each source the 4B trains on; rewritten rows become training
   and test data.
4. **Many ways of asking.** The sentence-structure sheet: native ways of saying each sentence, casual and
   formal. Its T rows stay test-only.
5. **More native Meitei Mayek text.** Only about 14M characters are written directly in Mayek, against about
   26 times as much transliterated text. Any new native source is probably the largest single gain.

## Next steps

1. Finish the pilots and choose the SFT v5 mix from them.
2. Read in the filled sheets (`sheets/ingest_ways.py` for the sentences; `sheets/ingest_checks.py` for the
   seed, chat and spelling checks, which `build_chat --native` applies) and fix the transliteration if the
   spelling ruling asks for it.
3. Rebuild the data, then write and rehearse the 4B notebook.
4. One GPU run.
