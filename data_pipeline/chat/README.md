# Conversation data for SFT v4

These files are the new conversation data in SFT v4. `data_pipeline/build_chat.py` combines them
with the cleaned v3 mixture. See `docs/DATA_CARD.md` §3 for the full mixture.

| file | rows | what it is | license |
|---|---:|---|---|
| `chat_mni.jsonl.gz` | 14,429 conversations, 13,491 of them passing the checks | everyday questions and short chats from Dolly, no_robots and OASST2, translated to Meetei Mayek | per row: Dolly CC-BY-SA-3.0, no_robots CC-BY-NC-4.0, OASST2 Apache-2.0 |
| `seed_it2.json` | 430 strings | IndicTrans2 translations of the hand-written seed conversations in `data_pipeline/chat_seed.py` | Apache-2.0 |
| `wiki_qa.jsonl.gz` | 2,946 questions | "what is X / who is X / tell me about X", answered with the opening sentences of 1,473 Manipuri Wikipedia articles | CC-BY-SA-4.0 |
| `web_spellings.json` | 1,491 words | each word with the form the Manipuri Wikipedia writes it in most often when that is not the standard spelling, and both counts | word counts from Wikipedia text (CC-BY-SA-4.0) |

## How they were made

**`chat_mni.jsonl.gz`.** English conversations were selected from Dolly-15k (open QA, general QA,
brainstorming, classification, with no context passage), no_robots (open QA, chat, brainstorm,
classify, generation, with no system persona) and OASST2 (the top-ranked English path, at most two
exchanges). Selection kept short turns: a question of up to 60 words, an answer of up to 150. It
dropped anything that does not survive translation: code, maths notation, tables, links, questions
about English words (rhymes, puns, spelling, grammar), translation requests and "as an AI language
model" replies. Duplicate questions were removed. That left 11,731 conversations. A second batch
added 2,698 longer ones that the first left out: OASST2 threads with answers of up to 250 words,
no_robots generation, brainstorming, rewriting, summarising, closed QA and extraction, and Dolly
questions that come with a passage (closed QA, summarisation, information extraction), under the same
exclusions except that rewriting and summarising are allowed. Each line was
translated with IndicTrans2 1B (`ai4bharat/indictrans2-en-indic-1B`, int8, greedy), sentence by
sentence, and list markers and blank lines were kept. A row is marked `ok` only if every turn passes
the same number and script checks as the GSM8K translation (`data_pipeline/translate_llm.check`,
Mayek purity ≥ 0.7). Each row keeps the English (`messages`) and the Mayek (`mni`), so the builder
can make Mayek, English, "think in English" and question-translation rows from the same conversation.

**`seed_it2.json`.** The seed conversations are written in English in `chat_seed.py`. They cover who
the assistant is and who made it, what it cannot know (the user's name, today's date, live news),
small talk, Manipur and everyday facts. They were translated with IndicTrans2 1B at beam 4.
`chat_seed.fix_mni` corrects the names IndicTrans2 gets wrong, using the spellings found in Manipuri
Wikipedia. `OVERRIDES` replaces the few answers it mistranslated, and `NATIVE_Q` adds questions
written the way people type them.

**`wiki_qa.jsonl.gz`.** Built by `python -m data_pipeline.build_chat wiki-qa --pages mniwiki_pages.jsonl`
from the Manipuri Wikipedia dump. An article is used only if its first sentence defines the title
("X ꯑꯁꯤ … ꯑꯃꯅꯤ꯫"). The answer must be pure Mayek, with no Latin script and no broken vowel signs.
Bot-made stubs that share one sentence pattern are capped at three articles per pattern. Each article
gives two questions, worded for a person ("ꯀꯅꯥꯅꯣ?") or for a thing ("ꯀꯔꯤꯅꯣ?").

**`web_spellings.json`.** Built by `python -m data_pipeline.paraphrase --web-lexicon mniwiki_pages.jsonl`
from the same dump's 10,494 pages. Much of the Manipuri web writes the full letter for a lonsum letter
inside a word (ꯅꯉꯒꯤ for ꯅꯪꯒꯤ, "your"), the long endings (ꯃꯇꯃꯗꯥ) and ꯌ for ꯏ after ꯥ/ꯣ. For each word
the file keeps the commonest of its forms with one or more of these, if that comes at least 5 times and
the word itself (with or without a long ending) at least 5 times: `[form, count of the word, count of the
form]`. `build_chat --web-spelling` retypes chat questions with it (`data_pipeline/paraphrase.py`), or with
`--web-twins` adds them retyped as new rows, and `bench/mayekqa_web.jsonl` is MayekQA's questions written
with it.

## Held out

Pool conversations whose question matches a MayekQA general or Manipur question
(`bench/mayekqa.jsonl`, or with `--web-spelling` its web spelling too) are not used, and neither is any row sharing a word 8-gram with an
evaluation set.

## From the native speaker's sheets

When the filled sheets are back, `native_checks.json` (`sheets/ingest_checks.py`) and `native_ways.json`
(`sheets/ingest_ways.py`) go in this folder. `build_chat.py --native` and `--ways` read them
(`sheets/README.md`).

## Needs a native speaker

* The identity answers and the creator's name in Mayek (`MAKER_MNI`) in `chat_seed.py`.
* `NATIVE_Q`, `OVERRIDES` and `FIXES` in `chat_seed.py`.
* A sample of `chat_mni.jsonl.gz`: IndicTrans2 output is fluent but formal, and it sometimes mistranslates
  rare words and names.
