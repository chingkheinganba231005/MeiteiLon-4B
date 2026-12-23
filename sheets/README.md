# Sheets for a native speaker

Fill-in sheets for the 4B model's data. Partly filled sheets are fine.

| file | what it is | time |
|---|---|---|
| `manipuri_spelling_check.xlsx`, tab "Spelling questions" | 16 words with and without a final ꯥ (ꯑꯁꯤꯗꯥ / ꯑꯁꯤꯗ) | 5 min |
| `manipuri_seed_check.xlsx` | 198 rows the model learns about itself from (identity, limits, small talk), word for word | 1 hour |
| `manipuri_chat_check.xlsx` | 50 machine-translated questions and answers to rate and rewrite | 1 hour |
| `manipuri_phrase_check.xlsx` | stock phrases ("Sure!", "You're welcome!", "However, ..."), one row for each of the 110 ways the machine wrote them; a fix goes into every chat that has the phrase (2,429 of 14,429) | 45 min |
| `manipuri_sentences_fill_in.xlsx` | sentence structure and grammar: the ways to say each sentence (A–K training, T test) | as long as it takes |
| `manipuri_spelling_check.xlsx`, tab "Sentences" | 80 transliterated sentences to check for spelling mistakes | 1 hour |
| `manipuri_ways_fill_in.xlsx` | the first version of the sentences sheet, replaced by it; no need to fill | – |

`sheet_key.json`, `check_key.json`, `seed_key.json` and `phrase_key.json` record where each row came from, so the filled sheets can be read back into the data.

Scripts: `make_sheet.py` builds the sentence sheet, `make_check_sheets.py TRANSLIT_DIR` the two check sheets
(same rows every time), `make_seed_sheet.py` the seed check and `make_phrase_sheet.py` the phrase check.

Reading the filled sheets back:

```
python sheets/ingest_checks.py data_pipeline/chat/native_checks.json --seed FILE --chat FILE --spelling FILE --phrases FILE
python sheets/ingest_ways.py FILLED_SENTENCES.xlsx data_pipeline/chat/native_ways.json
python -m data_pipeline.ways bench data_pipeline/chat/native_ways.json
```

`ingest_checks.py` gives the seed rows to replace, the chat ratings by pool id, the final-ꯥ answers summed into
a ruling and the phrase fixes; `build_chat --native` applies them. `ingest_ways.py` gives each sentence's ways,
marked casual, formal or rare. From each sentence with three or more ways it keeps the last casual one back,
passing over forms the seed already has. `build_chat --ways` trains on the rest: every way translated into
English, the English into each casual way, and the ways of a question the seed also asks ("What is your
name?") as more forms of that question. `data_pipeline.ways bench` makes the two tests from what was kept
back: `bench/native_ways.jsonl` (the held-out ways read into English, `bench/native_ways.py`) and
`bench/mayekqa_native.jsonl` (the T rows, scored as MayekQA).
