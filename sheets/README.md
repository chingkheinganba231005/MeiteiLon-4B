# Sheets for a native speaker

Fill-in sheets for the 4B model's data. Partly filled sheets are fine.

| file | what it is | time |
|---|---|---|
| `manipuri_spelling_check.xlsx`, tab "Spelling questions" | 16 words with and without a final ꯥ (ꯑꯁꯤꯗꯥ / ꯑꯁꯤꯗ) | 5 min |
| `manipuri_seed_check.xlsx` | 198 rows the model learns about itself from (identity, limits, small talk), word for word | 1 hour |
| `manipuri_chat_check.xlsx` | 50 machine-translated questions and answers to rate and rewrite | 1 hour |
| `manipuri_sentences_fill_in.xlsx` | sentence structure and grammar: the ways to say each sentence (A–K training, T test) | as long as it takes |
| `manipuri_spelling_check.xlsx`, tab "Sentences" | 80 transliterated sentences to check for spelling mistakes | 1 hour |
| `manipuri_ways_fill_in.xlsx` | the first version of the sentences sheet, replaced by it; no need to fill | – |

`sheet_key.json`, `check_key.json` and `seed_key.json` record where each row came from, so the filled sheets can be read back into the data.

Scripts: `make_sheet.py` builds the sentence sheet, `make_check_sheets.py TRANSLIT_DIR` the two check sheets
(same rows every time), `make_seed_sheet.py` the seed check, `ingest_ways.py FILLED.xlsx OUT.json` reads a filled sentence sheet back, and
`ingest_checks.py OUT.json --seed FILE --chat FILE --spelling FILE` reads the three check sheets back (seed rows to replace, chat ratings by pool id, and the final-ꯥ answers summed into a ruling).
