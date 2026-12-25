# Data card

This card covers every dataset this project downloads, builds or evaluates on. Raw data is not
stored in the repository: it lives under `$MM_DATA` (default `/home/user/mm_data`) and is rebuilt by
the scripts named below.

## 1. Pretraining corpus v3 (`data_pipeline/build_corpus.py`)

The pipeline runs these steps in order:

1. NFC normalization and script cleanup (`mayek/script.py`).
2. For Bengali-script sources only:
   * legacy-font damage repair and ৌ restoration (`mayek/beng_repair.py`);
   * Bengali→Mayek transliteration, reranked with a lexicon and a character LM (`mayek/translit.py`).
3. Line filtering: at least 2 Mayek words, Mayek purity at least 0.6, and lines that are mostly URLs
   are dropped.
4. Exact line deduplication across the whole corpus, native sources first.
5. Decontamination against word 8-grams of every evaluation set (§4), including the gold FLORES+
   `mni_Mtei` references.
6. Document-hash split: 99% train, 0.5% val, 0.5% test.

| source | category | license | docs out | train chars |
|---|---|---|---:|---:|
| IndicCorp v2 `mni` | native | CC0-1.0 | 9,179 | 1.39M |
| Manipuri Wikipedia (Dec 2026 dump) | native | CC-BY-SA-4.0 | 4,319 | 3.29M |
| Manipuri Wiktionary (Dec 2026 dump) | native | CC-BY-SA-4.0 | 2,039 | 0.12M |
| FineWeb-2 `mni_Mtei` | native | ODC-By-1.0 | 137 | 0.29M |
| FineWeb-2 `mni_Mtei` (filtered-out split, re-cleaned) | native | ODC-By-1.0 | 2,756 | 1.62M |
| ManipuriGPT-Corpus v1.1, Mayek part | native | **non-commercial** (inherits CC-BY-NC) | 92,838 | 7.23M |
| ManipuriGPT-Corpus v1.0, Mayek part | native | **CC-BY-NC-4.0** | 1,817 | 0.14M |
| MWirelabs Meitei monolingual | translit | CC-BY-SA-4.0 | 1,404,447 | 206.61M |
| joyson117 Manipuri monolingual, sets 1-2 (new in v3) | translit | MIT | 148,596 | 124.72M |
| joyson117 PIB/PMI releases, Manipuri side only (new in v3, §1.2) | translit | MIT | 284,975 | 35.35M |
| HPLT 2.0 `mni_Beng` | translit | CC0-1.0 | 2,465 | 8.03M |
| FineWeb-2 `mni_Beng` | translit | ODC-By-1.0 | 2,425 | 6.59M |
| ManipuriGPT-Corpus v1.1, Bengali part | translit | **non-commercial** | 39,718 | 5.46M |
| MADLAD-400 `mni` clean + noisy | translit | ODC-By-1.0 | 1,026 | 5.01M |
| Sangraha verified `mni` | translit | CC-BY-4.0 | 877 | 3.50M |
| BPCC en↔mni_Mtei, human translations (§1.2) | parallel | CC-BY-4.0 / CC0 | 7,182 | 9.94M Mayek |

Totals: native 14.09M train characters, of which about 6.7M are commercially usable;
transliterated 395.3M train characters; parallel 9.94M Mayek characters (114,898 sentence pairs).
Full per-source counts are in `results/corpus_v3_stats.json`.

Changes from v2:

* Transliterator v3 (§1.1), validated against gold FLORES+ transliterations.
* joyson117 sets 1-2 (news text, Bengali script): 416K documents, of which 149K survive cross-corpus
  line deduplication and the length filter, adding 125M characters. Set 3 is not used; its card
  says it was converted from legacy glyph fonts and is of low quality.
* BPCC human parallel data as a separate `parallel` category.
* Decontamination now also covers gold FLORES+ `mni_Mtei`.

Pass `--no-nc` to every builder to produce a commercially clean corpus.

Known issues:

* About half of MWirelabs is damaged by legacy-font conversion. The repair step recovers most of
  it, and lines that cannot be repaired are dropped.
* MWirelabs shard 0 is sorted alphabetically, so it is used at sentence level only.
* Transliterated text follows one spelling convention except where the native lexicon gives clear
  (2x) evidence for another spelling of the same word, while native writers use several. Treat
  transliterated text as useful but stylistically narrow.
* Transliterator CER against human transliteration is about 4.7% (word error 26%; §1.1). Most word
  errors are spelling variants that native writers also use, but transliterated text is still
  noisier than native text.
* The native-to-transliterated ratio is about 1:26. The original plan's rule that transliterated
  text should not exceed native text cannot be met, so native data is upsampled instead (see the
  Track B ablations).
* Final -ꯥ on word endings (measured 21 Dec 2026, `bench/final_aa.py`, `results/final_aa.json`): the
  lexicon only chooses between -ꯅ/-ꯅꯥ and the other consonants that have a lonsum letter. After ꯗ, ꯕ and
  ꯒ the transliterator always keeps the -ꯥ of the Bengali spelling, so the transliterated text ends words
  in -ꯗꯥ, -ꯕꯥ, -ꯒꯥ 83-96% of the time (about 1 word in 6). BPCC, IN22, SMOL, the chat SFT data and v4's
  own answers write -ꯗ, -ꯕ, -ꯒ about 99% of the time, and FLORES+ dev is split about half and half. Web
  text written in Mayek is split too: 52%, 56% and 60% with ꯥ after ꯗ, ꯕ and ꯒ, and 64% after ꯅ (native
  sources other than Wiktionary; much of the web text looks converted from Bengali letter by letter, see
  §1.1). So the transliterator follows the professional sources for -ꯅ but not for -ꯗ, -ꯕ, -ꯒ, and the
  training mix spells these endings two ways. Waiting for the native speaker's ruling
  (`sheets/manipuri_spelling_check.xlsx`). If it is for the short form, `data_pipeline/short_endings.py`
  rewrites the endings word by word with the transliterator's rule (`pretokenize --translit-short-endings`).

### 1.1 Transliterator accuracy (`bench/translit_gold.py`, `bench/translit_roundtrip.py`)

Bengali script leaves several Mayek decisions implicit: coda vs. onset (lonsum vs. full letter),
final -ꯥ, ꯎ vs. ꯑꯣ for ও, ꯏ vs. ꯌ for the glide য়, NUNG vs. NGOU LONSUM. The rules make a default
choice; a word-frequency lexicon and a character 6-gram LM may override it per word (only with 2x
lexicon evidence, or a clear LM margin).

Three kinds of human reference exist, and they follow different conventions:

* **FLORES+ devtest `mni_Mtei`**: a manual transliteration of `mni_Beng` by experts, fully checked by a
  second annotator. It follows the Bengali spelling closely (keeps most final -ꯥ, ꯍꯦꯟꯅꯥ, ꯊꯣꯛꯄꯥ).
* **Professional writing directly in Mayek**: BPCC (1.56M words), SMOL, FLORES+ dev and IN22 are
  four independent sources and agree with each other: ꯃꯇꯝꯗ, ꯑꯃ, ꯍꯥꯏꯅ, ꯂꯩꯕ, ꯑꯁꯤꯗ, ꯍꯦꯟꯅ, ꯊꯣꯛꯄ.
* **Web Mayek** (Wikipedia, IndicCorp, FineWeb-2) is mixed. Much of it matches naive character-level
  Bengali→Mayek conversion: ꯃꯇꯃꯗꯥ 941 vs ꯃꯇꯝꯗꯥ 54, ꯐꯥꯑꯣꯕꯥ 393 vs ꯐꯥꯎꯕꯥ 24, ꯃꯈꯣꯌꯅꯥ 472 vs ꯃꯈꯣꯏꯅꯥ 40
  in Wikipedia.

Counts of convention markers (`results/mayek_conventions.json`; "final ꯅꯥ" is the share of words
ending in the case marker ꯅꯥ rather than ꯅ):

| reference | ꯃꯇꯝꯗ : ꯃꯇꯃꯗꯥ | ꯍꯥꯏꯅ : ꯍꯥꯏꯅꯥ | ꯃꯈꯣꯏ- : ꯃꯈꯣꯌ- | ꯂꯩꯕ : ꯂꯩꯕꯥ | final ꯅꯥ |
|---|---:|---:|---:|---:|---:|
| IN22 (Gen + Conv) | 75 : 0 | 167 : 0 | 211 : 0 | 136 : 0 | 0.01 |
| BPCC (test + 20K train) | 1063 : 0 | 1842 : 1 | 1782 : 8 | 1714 : 19 | 0.02 |
| FLORES+ dev | 96 : 0 | 137 : 0 | 152 : 0 | 93 : 0 | 0.01 |
| SMOL | 16 : 0 | 39 : 1 | 86 : 0 | 31 : 0 | 0.01 |
| FLORES+ devtest (from mni_Beng) | 59 : 0 | 136 : 5 | 193 : 0 | 85 : 0 | 0.74 |
| web native (3K docs per source) | 880 : 947 | 1100 : 145 | 1190 : 1912 | 1511 : 1446 | 0.55 |

CER / WER in % (`results/translit_lexicon_source.json`). The FLORES+ devtest is split into a half
used for decisions and a held-out half. Round trips map Mayek to Bengali as it is normally printed
(`mayek/reverse.py`, no word-internal hasanta) and back.

| reranking lexicon | FLORES+ tune | FLORES+ held-out | SMOL round trip | web native round trip |
|---|---:|---:|---:|---:|
| none (rules only) | 3.64 / 20.4 | 3.58 / 20.2 | 5.23 / 26.7 | 4.47 / 23.4 |
| web native Mayek | 4.30 / 24.9 | 4.65 / 26.2 | 2.79 / 16.2 | 2.13 / 12.0 |
| **BPCC professional Mayek (used)** | 4.23 / 25.6 | 4.56 / 27.2 | **0.60 / 3.4** | 2.75 / 15.3 |
| transliterator v2, web lexicon | 4.71 / 27.2 | 4.99 / 27.9 | 3.15 / 17.8 | 2.07 / 11.6 |

On FLORES+ dev, the independent professional translation, the wording differs from `mni_Beng`, so
only shared words can match. There, word error falls from 57.3% with the web lexicon to 46.3% with
the BPCC lexicon (CER 21.2 → 18.5; `results/translit_gold_flores.json`).

Corpus v3 uses the BPCC lexicon. It reproduces the convention of professional Mayek writing, which
the parallel data and the IndicTrans2 translations (math, SFT) also use, so most of the training mix
spells words one way (except the endings -ꯗ, -ꯕ, -ꯒ; see Known issues in §1). It is also slightly better than the web lexicon on the FLORES+ gold. Adding
web counts to BPCC counts made every reference except web text worse (`tune_only` in the JSON).
Dropping final -ꯥ after every consonant (`noaa_all`) was also worse everywhere. None of these references
can show the -ꯗ/-ꯕ/-ꯒ question: the round trips start from Mayek, and the FLORES+ devtest references keep the
Bengali spelling.

Consequence for evaluation: FLORES+ devtest references follow Bengali spelling, so chrF against them
penalizes any system that writes the professional convention. MayekBench reports chrF on
orthography-normalized text as well (`mayek/orthography.py`: ꯢ/ꯏ and optional final -ꯥ ignored).

v3 rule changes (each tested one at a time on the FLORES+ tune half and both round trips):
right-to-left (C)V(C) syllable parse for coda choice, with the consonant after a word-initial ꯑ kept
as an onset (ꯑ + full consonant 92.7K vs ꯑ + lonsum 1.3K in native text); ও after a vowel becomes
ꯎ, with ꯑꯣ as a lexicon alternative; ব-phala may be ꯋ.

### 1.2 Parallel data (`data_pipeline/build_parallel.py`)

BPCC (AI4Bharat) human translations into Meetei Mayek. The seed subsets (BPCC-H Wiki and Daily, three
releases) are CC-BY-4.0, and ILCI is CC0.

1. Pairs are deduplicated on the English side; the newest release wins.
2. Pairs are dropped when English is under 8 characters, Mayek is under 6, or Mayek purity is
   under 0.6 (2,622 dropped).
3. Pairs that touch any evaluation set are dropped (141): exact English sentence match, English
   word 8-grams or Mayek word 8-grams.
4. The split is a hash of the English sentence: 114,898 train pairs, 577 val, 558 test.

Train pairs per source: BPCC-H 93,335; ILCI 14,866; BPCC-H Daily 6,697. That is 9.94M Mayek
characters in total.

For continued pretraining the pairs are packed 16 per document in four layouts: line-interleaved
with English first, line-interleaved with Mayek first, labelled (`English:` / `ꯃꯤꯇꯩꯂꯣꯟ:`), or
paragraph-parallel. The pairs themselves (`$MM_DATA/parallel/bpcc_*.jsonl`) serve MT fine-tuning and
a held-out MT test.

joyson117's PIB/PMI en-mni corpus (497K pairs, Bengali script) was checked. It is mined, and 3 of 8
randomly sampled pairs were translations of different sentences, so it is **not** used as parallel
data. Its Manipuri side is used as monolingual transliterated text (`joyson117_pib`). The same
repository's Bible corpus is not used: the copyright status of the Manipuri Bible translation is
unclear.

### Bridge documents (`data_pipeline/build_bridge.py`)

Train-split Manipuri Wikipedia articles that have an English interlanguage link are paired with the
lead section of the English article, Mayek first or English first. This gives 1,061 documents,
2.68M characters and 0.68M tokens, all CC-BY-SA-4.0. The pairs are comparable documents, not
translations. They are used as a small "bridge" stream (2%) in continued pretraining so the model
links the two languages.

## 2. Tokenizer extension data

The continued-BPE merges in `tokenizer/extend.py` (tokenizers v3) are learned on the corpus v3 train
split. Word counts come from three sources:

* transliterated text, counted once;
* web native Mayek, counted 12 times;
* the Mayek side of the BPCC train pairs, counted 12 times.

In total that is 1.21M word types and 114.7M weighted word tokens, so human-written Mayek carries
about half of the weight. Validation and test splits are never used.

At 16K new tokens, tokens per word on held-out text are: SMOL 1.65, FLORES+ devtest 1.74, BPCC test
1.70, web Mayek 1.62. Tokenizer v2 scored 1.72 / 1.76 / 1.77 / 1.62 on the same sets
(`results/fertility_extended.md`).

## 3. SFT data (`data_pipeline/build_sft.py`)

`sft_v3_nollama.jsonl` (87,947 rows, 879 of them in the `.val` file) is the default. `sft_v3.jsonl`
(129,991 rows) adds the Llama-3.3 reading QA (see the license note below). Both are decontaminated
against every evaluation set, gold FLORES+ and IN22 included (7 rows dropped). v3 = v2 plus the
GSM8K reasoning rows.

| source | rows | license / terms | notes |
|---|---:|---|---|
| saillab/alpaca-meiteilon_manipuri-cleaned | 51,662 | CC-BY-NC-4.0 (Alpaca terms) | machine-translated instructions, native Mayek |
| ai4bharat/Indic-Rag-Suite `mni` | 42,044 | MIT dataset; **Llama 3.3 output terms** | paragraph QA with short reasoning, generated by Llama-3.3-70B from mni Wikipedia; 6% repetitive rows dropped. Off by default (`--allow-llama-outputs`): a model trained on it and distributed must have a name starting with "Llama" |
| BPCC translation instructions | 29,999 | CC-BY-4.0 / CC0 | human en↔mni_Mtei pairs (§1.2, train split), each pair used once in one direction; English instructions |
| GSM8K train translated (`data_pipeline/build_math.py`) | 6,286 of 7,473 | MIT | Mayek question → English reasoning (the GSM8K solution) → `\boxed{}` answer in Mayek digits. Questions translated sentence by sentence with IndicTrans2 1B (int8, greedy; `data_pipeline/translate_it2.py`), kept only if numbers and quantity words survive (§4). The same 6,286 questions are the GRPO prompts (`math/grpo_train.jsonl`) |

Excluded: SIB-200 "train" sentences. They are FLORES dev/devtest sentences, so training on them
would contaminate the FLORES benchmark.

Prompt wording in Meiteilon that a native speaker should review: `training/chat_format.py`
(`SYSTEM_MNI`), `data_pipeline/build_sft.py` (`T_PARAGRAPH`, `T_QUESTION`) and
`data_pipeline/build_math.py` (`BOXED_INSTR`).

### SFT v4: conversation (`data_pipeline/build_chat.py`)

The v3 chat model answered everyday questions badly. Asked "Where is Manipur?" it replied "as an AI
language model I cannot give information about that place", and 21 of its 130 MayekQA answers put a
place or a person in New York. The cause was the instruction data. The machine-translated Alpaca set
holds 1,887 answers that refuse or speak as "an AI language model", 211 that mention OpenAI
or ChatGPT, and almost no short questions of the kind people type into a chat box. Translation was
weak too. Run the way the apps run it, v3 scores chrF++ 25.8 English → Mayek and 32.5 Mayek → English
on FLORES+ sentences, and its outputs are complete, so the errors are in the words. v3's instruction
data used 29,681 of the 114,898 BPCC human translation pairs.

`sft_v4.jsonl` (128,880 rows, 1,288 of them in the `.val` file) keeps the v3 recipe and changes
the data. It is trained from the same continued-pretraining checkpoint. The counts below are for the data
v4 was trained on. `data_pipeline/chat_seed.py` has changed since, for the next model: informal
"you" is now spelt ꯅꯪ as BPCC spells it (ꯅꯪꯒꯤ, ꯅꯪꯕꯨ, ꯅꯪꯅ), and there are two more ways to ask the
assistant's name. `build_chat.py` also leaves out translations stuck in a loop, a phrase of up to five words
eight or more times in a row (ꯁꯣꯏꯗꯅꯥ ꯁꯣꯏꯗꯅꯥ ꯁꯣꯏꯗꯅꯥ ...): v4 trained on 62 such Alpaca rows. It leaves out the
chats in which the assistant is another model, names another maker or dates its knowledge (OASST2's "Hello!
I am Open Assistant, open source chat-bot from LAION"): 31 of the usable chats, from which v4 trained on 69
rows. With the native speaker's sentence sheet, `--ways` adds each of its ways as a translation row and the
ways of the seed's own questions as more forms of them, and keeps one way of each sentence back for a test
(`data_pipeline/ways.py`).

| source | rows | license / terms | notes |
|---|---:|---|---|
| alpaca-meiteilon, filtered | 36,000 | CC-BY-NC-4.0 (Alpaca terms) | 4,983 rows dropped first: refusals and "as an AI" answers, OpenAI mentions, code, rhyme and haiku tasks, links, mostly-Latin rows; then sampled, and 315,308 misspelt words corrected (a full consonant written for a lonsum letter, or ꯌ for ꯏ: `data_pipeline/spelling.py`) |
| BPCC translation instructions | 29,681 | CC-BY-4.0 / CC0 | the v3 rows; each instruction is drawn from six wordings, the apps' own first (`MT_WORDINGS`) |
| BPCC pairs v3 did not use (`bpcc_extra_mt`) | 16,237 | CC-BY-4.0 / CC0 | all unused pairs of the everyday set (short requests and questions, like those typed into the apps) and of ILCI; one direction each, spaces before punctuation removed |
| BPCC paragraphs (`bpcc_paragraph`) | 4,000 | CC-BY-4.0 / CC0 | 2-4 BPCC pairs joined into one text, both directions |
| conversation answers translated (`chat_paragraph_mt`) | 4,000 | as the conversations below | whole multi-sentence answers from `chat_mni.jsonl.gz`, lists and line breaks kept, both directions |
| GSM8K translated | 6,222 | MIT | as in v3 |
| everyday conversations, Mayek (`chat_mni`) | 12,926 | Dolly CC-BY-SA-3.0, no_robots CC-BY-NC-4.0, OASST2 Apache-2.0 | `data_pipeline/chat/chat_mni.jsonl.gz`: short questions, explanations, advice and small talk, translated line by line with IndicTrans2 1B |
| the same, "think in English" (`chat_pivot`) | 3,707 | as above | 30% of the single-turn conversations, in thinking mode: the `<think>` block restates the question and answer in English, then the Mayek answer follows. It lets the model reach what it knows in English. Half of these rows also carry the apps' `\boxed{}` instruction, because the step-by-step button adds it to every question; a question that is not maths is still answered in plain text |
| the same, English (`chat_en`) | 6,000 | as above | English originals, so English knowledge is kept |
| question translation (`chat_qmt`) | 3,000 | as above | the conversation questions translated mni→en and en→mni |
| seed conversations (`chat_seed`) | 1,165 | Apache-2.0 | `data_pipeline/chat_seed.py`: who the assistant is, what it cannot know (the user's name, today's date), small talk, Manipur, everyday facts; Mayek rows three times, English once |
| Manipuri Wikipedia QA (`wiki_qa`) | 2,943 | CC-BY-SA-4.0 | `data_pipeline/chat/wiki_qa.jsonl.gz`: "what is / who is / tell me about X" answered with the opening sentences of 1,473 articles |
| questions after an earlier exchange (`chat_history`) | 2,999 | as the two rows joined | a one-turn question from `chat_mni`, `chat_seed` or `wiki_qa`, asked after an earlier exchange on another topic from the same sources. The apps send the last exchange with every new message, and the reply has to answer the new question |

Rows sharing a word 8-gram with any evaluation set are dropped (10 rows), and so are
conversations whose question matches a MayekQA general or Manipur question (53). Three `wiki_qa`
rows stayed that ask MayekQA Manipur questions in other words (Ngari, Thabal Chongba, Paona
Brajabashi; v4 answers all three wrong); from v5 the build drops such an article whole. Details
on the conversation files: [`data_pipeline/chat/README.md`](../data_pipeline/chat/README.md).

## 4. Evaluation sets (MayekBench v0, `bench/build_eval_sets.py`)

| set | size | reference quality | license |
|---|---:|---|---|
| Corpus native test split | 577 docs, 0.24 MB | web Mayek | per source |
| SMOL smolsent en↔mni-Mtei | 863 pairs | **gold** (written directly in Mayek) | CC-BY-4.0 |
| FLORES+ en↔mni_Mtei devtest | 1,012 | **gold**: expert manual transliteration of `mni_Beng`, second-annotator checked | CC-BY-SA-4.0 |
| FLORES+ en↔mni_Mtei dev | 997 | **gold**: independent translation into Mayek (IndicTrans2 project); the Bengali-script wording differs | CC-BY-SA-4.0 |
| SIB-200 topic classification | 701 / 99 / 204 | gold for 660 / 93 / 198 sentences (FLORES+ matched by English), silver for the rest | CC-BY-SA-4.0 |
| XorQA-In `mni` | 498 / 532 | silver questions (transliterated); English passages | CC-BY-SA-4.0 |
| BPCC en↔mni_Mtei held-out | 558 pairs | human translation | CC-BY-4.0 / CC0 |
| IN22-Gen en↔mni_Mtei | 1,008 of 1,024 | **gold**: expert translation written in Mayek (13 domains) | CC-BY-4.0 (gated) |
| IN22-Conv en↔mni_Mtei | 1,502 of 1,503 | **gold**: expert translation of conversations (16 domains) written in Mayek | CC-BY-4.0 (gated) |
| GSM8K-mni test | 1,142 of 1,319 | machine-translated with IndicTrans2 1B (fp32, beam 4), sentence by sentence. A problem is kept only if every number survives (by value; 2–10 may be Manipuri number words, fraction parts must stay digits) and its quantity words survive (half, twice, triple, quarter, third; IndicTrans2 sometimes drops "half" or turns it into a third), see `data_pipeline/translate_llm.py`. The 177 dropped problems are about as long as the rest (48 vs 46 English words) but hold more numbers (4.4 vs 3.5), so the kept set leans slightly towards problems with fewer quantities. Needs human spot checks | MIT |
| MayekQA (`bench/mayekqa.jsonl`) | 130 questions | written for this project: English questions translated with IndicTrans2 (beam 4) and corrected by hand. 87 general knowledge and 18 Manipur questions are kept out of training; 15 are facts SFT v4 teaches, asked in other words; 10 check behaviour (who are you, who made you, who am I, greetings). Scored on the first two sentences of the answer: numbers on the Mayek text, other answers on an IndicTrans2 back-translation against English aliases. Needs a native check of the question wording | Apache-2.0 |

Every FLORES and SIB row also keeps the silver transliteration (`mni_mtei_silver`).

Decontamination: word 8-grams of every set above, gold and silver, are removed from the corpus, the
parallel data and the SFT data. A check of the corpus against the FLORES, SIB and XorQA sets found
**zero** overlapping 8-grams among 25,254.

IN22 was unlocked after corpus v3 was built. A check of the existing data against it found no
overlap in the monolingual corpus, but 17 IN22 English sentences (16 Gen, 1 Conv) are also in the
BPCC train split, with an independent Mayek translation. Those 17 items are left out of the
benchmark (`bench/build_eval_sets.py`), so the BPCC-derived data (parallel stream, Track B data)
need not be rebuilt; a later run of `build_parallel.py` drops the pairs instead. SFT v3 is built
after IN22 and is decontaminated against it.

## 5. Still gated

* `DayanandaThokchom/english-TO-meitei-mayek`: access was not granted.

FLORES+, IN22, BPCC, the joyson117 corpora and the IndicTrans2 models were unlocked and are used
as described above.

## 6. Checked and not used

* `MaLA-LM/mala-monolingual-{split,filter}` `mni_Mtei` (ODC-By): Manipuri Wikipedia/Incubator pages;
  after deduplication against the native corpus only 0.13M new Mayek characters, mostly page markup.
* `cis-lmu/Glot500`: no Manipuri subset.
* HPLT 3.0 `mni_Beng` (CC0-1.0; 7,573 documents, 36.4M characters, Bengali script only; no `mni_Mtei`):
  through the corpus pipeline 4.4M characters in 3,289 documents are new to corpus v3, three quarters of
  them PIB press releases and the Prime Minister's speeches; corpus v3 already holds the rest
  (`data_pipeline/new_text.py`, `results/new_text.json`). About 1% more transliterated text.
* `cis-lmu/GlotCC-V1` `mni-Beng` and `mni-Mtei` (CC0-1.0; 505 and 19 documents): 0.24M new Bengali-script
  characters; the Mayek pages are mostly Wikipedia text the dump already holds.
* PMIndia v1 `mni-en` (7,419 pairs, Manipuri in Bengali script): as parallel data a sixteenth more pairs
  than BPCC's, all government press releases, and transliterated rather than written in Mayek.
* `ai4bharat/sangraha`: only the verified Bengali-script `mni` part exists (used).
* CrossSum `mni`: transliterated English, not Manipuri.
* joyson117 monolingual set 3 (1.4 GB): its card says it was converted from legacy glyph fonts and is
  of low quality.
* `speed-tb/meetei`: 197 speech rows, CC-BY-NC-SA; not text.
