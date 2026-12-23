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
(same rows every time), `make_seed_sheet.py` the seed check, `make_phrase_sheet.py` the phrase check, `ingest_ways.py FILLED.xlsx OUT.json` reads a filled sentence sheet back, and
`ingest_checks.py OUT.json --seed FILE --chat FILE --spelling FILE --phrases FILE` reads the four check sheets back (seed rows to replace, chat ratings by pool id, the final-ꯥ answers summed into a ruling, and the phrase fixes).
