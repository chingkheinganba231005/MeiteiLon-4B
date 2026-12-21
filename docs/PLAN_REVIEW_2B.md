# Review of "Building a Native Meitei Mayek Reasoning LLM" (plan v2, 16 Dec 2026)

This is a check of the plan against **measurements made in this repository** and against what is
actually available on the Hugging Face Hub as of 17 Dec 2026. Each finding says what the plan
claims, what we found, and what changes.

**Verdict:** the plan's overall shape is sound: adapt a strong open base, verifier‑first RL,
keep data categories separate, build a benchmark, and gate RL. But it has five problems that would
waste weeks or GPU money if left in:

1. It misses the most relevant existing model, **Sarvam‑30B**.
2. Its base‑model and data inventories are out of date.
3. It uses **LoRA for continued pretraining** of a script the base has never seen.
4. Its "tokenizer extension is optional" baseline is far more expensive than it suggests.
5. Several of its citations cannot be verified.

---

## 1. Findings that change the strategy

### 1.1 The plan missed Sarvam‑30B and Sarvam‑105B (the biggest omission)

* `sarvamai/sarvam-30b` (Mar 2026, **Apache‑2.0**) is an MoE with 30B total and **2.4B active** parameters.
  It lists `mni` among 22 Indian languages, and its model card reports MATH500 97.0 and AIME25 88.3.
  `sarvam-105b` comes from the same family.
* **Its tokenizer already has Meetei Mayek tokens:** 2.01 tokens/word, and 32% of the 2,000 most
  frequent Mayek words are a single token (see §1.3). No other open tokenizer we tested comes close.
* Consequences:
  * The plan says that "no published generative LLM is trained natively on Mayek". That claim has to
    be **tested against Sarvam‑30B/105B** before anyone calls a result state of the art. They belong
    in the baseline table as the strongest open baselines.
  * If Sarvam‑30B turns out to be good at Mayek, it is the most compute‑efficient path to the
    *best* Mayek reasoning model. It is also the plan's own "Phase 2 30B‑A3B MoE" target, without the
    tokenizer problem. With 2.4B active parameters, RL rollouts are cheap.
  * Even if it is mediocre, it is a permissively licensed **teacher** for Mayek SFT data
    (distillation). That would be much better than only machine‑translating English data.
* **Action:** run the MayekBench baselines on Sarvam‑30B first (GPU). This is the first entry in the
  revised plan, §3.

### 1.2 The base‑model list is out of date

| Plan says | Reality (Dec 2026) |
|---|---|
| Phase 1 bases: Qwen3‑1.7B / Qwen3‑4B | **Qwen3.5‑0.8B/2B/4B/9B** exist (Feb 2026), each with a `‑Base` checkpoint. They are hybrid Gated‑DeltaNet + full attention (3:1), use tied embeddings and a 248K vocab, and are a generation newer. **Qwen4‑35B‑A3B** (Dec 2026) shares the Qwen3.5 vocabulary. Gemma‑4 E2B/E4B/12B/26B‑A4B/31B are also available. |
| "Qwen3.5 / Gemma 4: check that vocabulary extension and RL tooling work first" | This caution is right. Qwen3.5 needs `flash-linear-attention` kernels to train at full speed, and vocabulary extension works the same way as for any tied‑embedding model. Our scripts support both families. |

**Recommendation:** run the main small‑model line on **Qwen3.5‑2B‑Base**, with **Qwen3‑1.7B‑Base** as
the low‑risk fallback (plain transformer, mature tooling). Pick between them on measured Mayek
bits‑per‑byte after continued pretraining, not on paper.

### 1.3 Tokenizers: measured, and the situation is worse than the plan assumes

We measured this on 2,363 native Mayek lines (41,785 words) with `tokenizer/fertility.py`; the full
table is in `results/fertility_base_tokenizers.md`.

| tokenizer | tok/word | chars/tok | partial‑UTF‑8 tokens |
|---|---:|---:|---:|
| sarvam‑30b | **2.01** | 2.99 | 0.1% |
| DeepSeek‑V4‑Flash | 10.70 | 0.56 | 98.6% |
| Gemma‑4 | 11.02 | 0.55 | 70.2% |
| Qwen3 / Qwen3.5 / Qwen3.8 / Qwen4, gpt‑oss, Mistral‑3, SmolLM3, Granite‑4.1, OLMo‑3 | **14.66** | 0.41 | 99.0% |

* Every mainstream tokenizer falls back to raw bytes: **3 tokens per Mayek character**.
  "Adaptation without tokenizer extension" is therefore not a cheap baseline. A Mayek
  chain‑of‑thought would be about 7× longer than with a good tokenizer, so **vocabulary extension
  is mandatory before any Mayek reasoning (R3/R4) work.**
* The plan's 2.5 tok/word target is too weak. Sarvam already reaches 2.0, so our target is
  **≤ 2.0 tok/word** with 16–32K added tokens.
* **Pre‑tokenizer bug: confirmed for Qwen3, already fixed in Qwen3.5/Qwen4.** The Qwen3/GPT‑4‑style
  regex `[^\r\n\p{L}\p{N}]?\p{L}+` treats Mayek vowel signs (Unicode `Mc`/`Mn`) as non‑letters.
  Qwen3 pre‑tokenizes ꯃꯤꯇꯩꯂꯣꯟ as `ꯃ | ꯤꯇ | ꯩꯂ | ꯣꯟ`, attaching each vowel sign to the *next*
  consonant. Qwen3.5/Qwen4, Gemma‑4 and Sarvam keep the word whole. This is one more reason to
  prefer Qwen3.5.
  For bases with the old regex, our fix is a **Mayek‑scoped pre‑tokenizer rule** placed before the
  generic one. It fixes Mayek without changing the tokenization of a single byte of English, Hindi,
  Bengali or code, so the base model's other abilities are untouched. This is the plan's
  "grapheme‑aware pre‑tokenizer" idea, made safe.

### 1.4 Continued pretraining should be full‑parameter, not LoRA (for ≤4B)

The plan's Stage 2 uses "LoRA (rank 64–128) on all linear layers". Our concerns:

* The base knows essentially no Mayek. Learning a new script and language is closer to new
  pretraining than to style adaptation, and LoRA is known to learn much less than full fine‑tuning
  in continued‑pretraining settings (Biderman et al., *LoRA Learns Less and Forgets Less*, 2024).
* A 2B model trains full‑parameter on one A100 80GB (bf16 + 8‑bit AdamW ≈ 2B × 8 bytes ≈ 16 GB,
  plus activations), and still fits on 40GB.
* **Change:** Stage 1 trains embeddings and the head only (as in the plan). Stage 2 is
  **full‑parameter** CPT with 30–40% replay (English, math, code, reasoning traces). Use LoRA only
  for the 30B MoE. The plan's weight‑interpolation step still applies, but only to transformer
  weights: the new embedding rows have no counterpart in the original model.

### 1.5 Data inventory: the plan sees one corpus; there are about fifteen

Our sweep of the Hub, with each source downloaded where we have access, found this. Details and
licences are in `docs/DATA_CARD.md`.

* **Native Meetei Mayek** (scarce, so it is the most valuable data):
  * FLORES+ `mni_Mtei` (official dev + devtest)
  * BPCC `mni_Mtei` (human seed, wiki, daily, ILCI)
  * Google SMOL (smolsent + gatitos)
  * IndicCorp‑v2 `mni` (3.7M chars, native Mayek)
  * Manipuri Wikipedia and Wiktionary (Mayek, Dec 2026 dumps)
  * Aksharantar (romanized↔Mayek word pairs)
  * ManipuriGPT‑Corpus v1.0/v1.1 (part Mayek; v1.0 is CC‑BY‑NC, unknown provenance)
  * FineWeb‑2 `mni_Mtei`. Only 0.3 MB, which confirms that native Mayek web text is almost
    nonexistent.
* **Bengali‑script Manipuri** (transliterate it): MWirelabs (1.77M sentences, 273M chars),
  `joyson117` monolingual (~2 GB, gated), IndicCorp, Sangraha‑verified, MADLAD‑400, HPLT‑2,
  FineWeb‑2 `mni_Beng`.
* **Parallel English↔Manipuri:** BPCC, SMOL, `joyson117` (PIB + Bible, plus a document‑level set),
  and FLORES+.
* **Machine‑translated instruction data:** Aya‑collection `manipuri` (~1.6 GB), Alpaca‑Manipuri.
  Treat it as low‑trust synthetic data.
* **Belebele has no Manipuri.** The plan's "Belebele‑style" comprehension test has to be built,
  for example from FLORES+ `mni_Mtei` passages.

### 1.6 Transliteration: the standard tool is wrong on Mayek syllable structure

Aksharamukha is the usual off‑the‑shelf converter, and it produces `ꯂꯩꯕꯥꯀ` for লৈবাক (correct:
`ꯂꯩꯕꯥꯛ`), `ꯞꯔꯗꯦꯁ` for প্রদেশ (correct: `ꯄ꯭ꯔꯗꯦꯁ`) and `ꯏꯔꯥꯪ` for ইরাং (correct: `ꯏꯔꯥꯡ`). It
does not model coda (lonsum) letters, onset clusters, or the NUNG/NGOU‑LONSUM rule.

We measured that rule on about 1M native Mayek words: ꯪ follows a bare consonant 19,273 times out
of 19,423, and ꯡ follows a vowel sign 212,906 times out of 213,056.

`mayek/translit.py` encodes these rules and can optionally rerank ambiguous spellings against a
Mayek word lexicon. Against the expert FLORES+ `mni_Mtei` transliteration of `mni_Beng`, the rules
alone reach 3.6% CER (`results/translit_gold_flores.json`); see §1.10 for which lexicon to use.

### 1.7 Orthography is not one standard, and that matters for evaluation

Native Mayek text mixes two conventions, for example `ꯑꯣꯢꯕ` (3,188 occurrences) against `ꯑꯣꯏꯕꯥ`
(595), and `ꯃꯍꯥꯛꯅꯥ` (1,914) against `ꯃꯍꯥꯛꯅ` (503). The difference is whether the final ‑ꯥ is
written, and whether ꯏ or ꯢ is used after a vowel.

chrF against a single reference penalizes a correct answer written in the other convention.
MayekBench therefore reports raw scores and scores under a documented normalization, which the plan
did not anticipate. Training also adds spelling‑variation noise (the plan's orthography‑robustness
idea, §6).

### 1.8 Smaller issues

* **Hardware.** The plan assumes an A100 80GB on Colab. Colab usually gives 40GB A100s, and
  availability varies. All scripts in this repo have 40GB settings, and the plan should not depend
  on 80GB.
* **Citations.** S1 (WMT 2026 "Script Matters") is real: the paper ships inside the
  `helloboyn/flores-devtest…` dataset. Several others (S4–S16, S31–S33) could not be checked from
  here and may be inaccurate, so do not quote their numbers without reading them.
* **Licences.** ManipuriGPT v1.0 (CC‑BY‑NC), `speed-tb/meetei` (CC‑BY‑NC‑SA) and anything produced
  with NLLB (CC‑BY‑NC) cannot go into a permissively licensed release. Each corpus record carries a
  licence tag so these sources can be excluded at build time.
* **Timeline.** About 70% of "months 0–3" (data, transliterator, tokenizer, benchmark, ablations,
  pipeline code) needs no GPU and is being done in this repository now.
* **Human review.** The tiered design is right. To keep the owner's time small, the minimal viable
  version is about 300 core MayekBench items, each checked by two native speakers. Everything else
  is checked automatically and sampled.

### 1.9 Added after building the corpus and tokenizer

* **"Transliterated ≤ native" cannot be satisfied.** After cleaning, native Mayek is 14.1M
  characters (about 6.7M commercially usable) and transliterated Mayek is 239M characters, roughly
  1:17. The working rule is to **upsample native data** (several epochs) inside a mixture dominated
  by transliterated text. The Track B ablations (`results/trackb_ablations.md`) measure whether
  transliterated data helps or hurts held‑out native text.
* **Vocabulary extension beats the 2.0 tok/word target.** With continued‑BPE merges appended to
  Qwen3.5's tokenizer (`tokenizer/extend.py`), held‑out native Mayek costs:
  * 1.98 tok/word with 4K new tokens;
  * 1.77 with 8K;
  * **1.62 with 16K**;
  * 1.50 with 32K.

  Non‑Mayek text tokenizes byte‑for‑byte as before. These are the v2 numbers. Native text is only
  6% of the words, and learning merges on raw counts (v1: 2.16 / 1.92 / 1.74 / 1.60) tuned the
  vocabulary to transliterated spelling. Weighting native counts 12x saves about 7% of tokens on
  native text, both in domain and on SMOL, at no cost on transliterated text.

  One trap came up while building it. The `tokenizers` library re‑numbers special tokens when the
  vocabulary grows, which moved Qwen's `<|endoftext|>` and `<|im_*|>` ids and collided them with new
  tokens. The builder now pins every special token to its original id and refuses to write a
  tokenizer that changes any of them.
* **Open Manipuri benchmarks exist; the plan said there were none.**
  * Google's IndicGenBench publishes FLORES‑200 en↔mni (dev 997, devtest 1012) and XorQA‑In `mni`.
  * SIB‑200 has `mni_Beng`.
  * Google SMOL has 863 sentences written natively in Mayek.

  All are openly downloadable. The Bengali‑script ones are converted with our pipeline and serve as
  silver references (`bench/build_eval_sets.py`).
* **Mayek SFT data already exists, with caveats.**
  * Alpaca‑meiteilon (52K, native Mayek, machine‑translated) is CC‑BY‑NC.
  * Indic‑Rag‑Suite `mni` (46K paragraph‑QA items with reasoning, native Mayek) was generated by
    Llama‑3.3‑70B, so Llama's output terms apply: a distributed model trained on it must carry
    "Llama" in its name.

  Both are tagged, and the second is off by default.
* **Translation teachers.** IndicTrans2 (MIT) translates directly into `mni_Mtei` and runs on CPU,
  but the official checkpoints are gated. Large open chat models (Gemma‑4‑31B, Qwen3.8‑27B,
  Qwen4‑35B‑A3B) are served by Hugging Face Inference Providers and can be used through
  `data_pipeline/translate_llm.py`. Every translation is checked for preserved numbers and for
  Mayek script.

### 1.10 Added after the gated data was unlocked

* **Three kinds of human Mayek reference, three conventions.** FLORES+ devtest `mni_Mtei` was
  transliterated by experts from `mni_Beng` and follows the Bengali spelling. BPCC (1.56M words),
  SMOL, FLORES+ dev and IN22 were written directly in Mayek by professional translators, and all
  four agree with each other (`results/mayek_conventions.json`): they drop the final -ꯥ (ꯑꯃ 16,003 vs ꯑꯃꯥ 1,037 in BPCC) and write lonsum before
  suffixes (ꯃꯇꯝꯗ). Web Mayek (Wikipedia, IndicCorp) often matches naive character-by-character
  Bengali conversion (ꯃꯇꯃꯗꯥ 941 vs ꯃꯇꯝꯗꯥ 54 in Wikipedia). The plan treated "native" web text as
  the standard. It is not one.
* **Decision: transliterate into the professional convention.** The reranking lexicon is built from
  BPCC's human translations. Measured CER, from the web lexicon to the BPCC lexicon:
  * SMOL round trip: 2.79% → 0.60%.
  * FLORES+ held-out: 4.65% → 4.56%.
  * FLORES+ dev word error: 57% → 46%.

  The cost is on round trips through web text (2.13% → 2.75%). Mixing the two lexicons was worse
  than either alone. Parallel data and IndicTrans2 translations use the same convention, so the
  whole training mix now spells words one way. Details: `docs/DATA_CARD.md` §1.1.
* **Scarcity ablation settles the mixing rule.** In small from-scratch models, 0.5M native tokens
  repeated about 37 times collapse: held-out native bits/byte goes 0.74 → 1.08 during training.
  The same native tokens mixed with transliterated text end at 0.72. Native data is now capped at
  about 4-5 epochs (CPT mix: 10% native over 200M tokens), and transliterated and parallel text
  fill the budget (`results/trackb_ablations.md`).
* **Mined parallel data needs alignment checks.** The PIB/PMI en-mni corpus (497K pairs) is mined,
  and 3 of 8 sampled pairs were misaligned. Only its Manipuri side is used, as monolingual text.
  BPCC's human pairs (115K after cleaning) are the parallel data.
* **IndicTrans2 1B runs on CPU** (about 0.5 sentences/s with 3 threads, beam 4, fp32, 7.3 GB RAM, while sharing the CPU). It
  translated the GSM8K test set (fp32, beam 4) and all 7,473 train questions (int8, greedy, ~5
  sentences/s) into Mayek here, so no GPU or paid teacher is needed for the math benchmark, the
  reasoning SFT rows or the GRPO prompts. Its errors need filtering: besides lost numbers, it drops
  quantity words or turns "half" into "a third". A number-and-quantity-word check keeps 1,142 of
  1,319 test and 6,286 of 7,473 train problems.

## 2. What the plan gets right (keep)

Several parts of the plan should stay as they are:

* Adapt a base model rather than train from scratch.
* Keep native, transliterated, translated and synthetic data as separate, tagged categories.
* Verifier‑first rewards, so no Mayek‑reading judge is needed.
* RL entry criteria, including the perturbation "does it really read Mayek" test.
* Score script ability, understanding and native reasoning separately.
* Use English‑pivot reasoning first, then a progressive native‑thinking curriculum.
* Run decontamination, and report bits‑per‑byte rather than per‑token loss.

## 3. Revised execution plan (minimum owner GPU time)

| # | Where | What | Status |
|---|---|---|---|
| 0 | CPU (this repo) | Data collection with provenance, transliterator + CER, cleaned/tagged corpus, tokenizer extension, MayekBench v0, from‑scratch small models (Track B), pipeline scripts tested end‑to‑end on tiny models | corpus v3 (with BPCC parallel), tokenizer v3, gold FLORES+/IN22/SMOL eval, SFT v3 (incl. 6,286 GSM8K reasoning rows), GSM8K-mni test (1,142) and GRPO prompts (6,286), CPT/SFT/GRPO scripts done; transliterator 3.6-4.6% CER vs expert gold; ablations done; final small model Mayek TinyLM 27M trained and uploaded (0.80 bits/byte on FLORES+ vs 1.98 for Qwen3.5-0.8B-Base) |
| 1 | GPU, about 1 hour | Baselines: Sarvam‑30B, Qwen3.5‑2B/4B, Gemma‑4‑E4B on MayekBench v0 | `bench/run_bench.py`, `bench/lm_bpb.py` |
| 2 | GPU, about 6–8 h A100 (2.5 h for the 0.8B pilot) | Qwen3.5‑2B‑Base + 16K Mayek tokens: Stage‑1 embeddings, then full‑parameter CPT (200M tokens, 30% English/math replay) | `training/cpt.py`, `notebooks/mayek_gpu_pipeline_2b.ipynb` |
| 3 | GPU, about 2 h | SFT R1 (Mayek instructions) + R2 (Mayek question → English reasoning → Mayek answer) | data built here (`sft_v3_nollama`) |
| 4 | GPU, about 4–8 h | GRPO with verifiers on Mayek math/logic, once the RL entry criteria pass | scripts and prompts here (`math/grpo_train.jsonl`) |
| 5 | Decision | If Sarvam‑30B is strong at Mayek: LoRA‑tune it on the same SFT and RL data as the flagship, and keep the 2B as the small or edge model | after step 1 |
