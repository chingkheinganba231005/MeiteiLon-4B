# Pilot results

LoRA arms on MeiteiLon-2B v4, run on a 4-core CPU (see `pilots/README.md` for what each arm and test is).
Arms A to I finished on 2026-12-22, K to S and the control O2 on 2026-12-23, T, U, V, Y, J and the control W on 2026-12-24.

| arm | T1 as written | T1 reworded | T1 mistyped | T1 same, reworded | T1 same, mistyped | MayekQA know. | MayekQA behav. | para know. | para behav. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v4 | 20.46 | 19.6 | 18.69 | 38.93 | 33.24 | 11.4 | 70.0 | 10.2 | 64.7 |
| A | 19.29 | 18.31 | 17.13 | 41.29 | 33.56 | 15.2 | 70.0 | 10.2 | 70.6 |
| B | 18.76 | 18.57 | 17.83 | **45.0** | **37.51** | 14.3 | 70.0 | **12.5** | 64.7 |
| C | | | | | | 10.5 | 70.0 | 9.0 | 64.7 |
| D | | | | | | 12.4 | 90.0 | 9.8 | 88.2 |
| E | | | | | | 11.4 | 70.0 | 12.2 | 70.6 |
| F | | | | | | 9.5 | 70.0 | | |
| G | | | | | | 7.6 | 80.0 | | |
| H | | | | | | 16.2 | 70.0 | | |
| J | | | | | | 10.5 | 80.0 | | |
| K | | | | | | 13.3 | 100.0 | 12.5 | 82.4 |
| L | | | | | | 14.3 | 90.0 | 10.2 | 64.7 |
| M | | | | | | 10.5 | 100.0 | 13.3 | 88.2 |
| N | | | | | | 11.4 | 90.0 | 12.2 | 70.6 |
| O | | | | | | 10.5 | 90.0 | 9.4 | 88.2 |
| Q | | | | | | 11.4 | 90.0 | 11.4 | 88.2 |
| R | | | | | | 9.5 | 100.0 | 9.8 | 100.0 |
| S | | | | | | 11.4 | 100.0 | 8.6 | 100.0 |
| O2 | | | | | | 14.3 | 100.0 | 11.8 | 100.0 |
| T | | | | | | 11.4 | 100.0 | 9.0 | 100.0 |
| U | | | | | | 8.6 | 100.0 | 6.3 | 94.1 |
| V | | | | | | 10.5 | 90.0 | 7.1 | 94.1 |
| W | | | | | | 9.5 | 100.0 | 7.5 | 100.0 |
| Y | | | | | | 6.7 | 100.0 | 8.6 | 100.0 |

| arm | think know. | think behav. | read ok (know.) | names en→mni exact | chrF++ | names mni→en exact | chrF++ |
|---|---:|---:|---:|---:|---:|---:|---:|
| v4 | 26.7 | 40.0 | 40.0 | 3.0 | 18.7 | 0.8 | 12.4 |
| A | 19.0 | 50.0 | 37.1 | 2.5 | 19.0 | 0.0 | 12.1 |
| C | 21.0 | 50.0 | 34.3 | 5.1 | 25.5 | 3.8 | 21.9 |
| D | 28.6 | 60.0 | **45.7** | | | | |
| E | **30.5** | 40.0 | 41.9 | | | | |
| F | 22.9 | 50.0 | 38.1 | 4.7 | 25.4 | **9.7** | **30.6** |
| G | 24.8 | 50.0 | 38.1 | **5.9** | **28.8** | 4.7 | 22.8 |
| H | 21.9 | 50.0 | 39.0 | 2.5 | 18.7 | 1.3 | 13.6 |
| J | 20.0 | 40.0 | 37.1 | 2.1 | 19.2 | 1.7 | 12.5 |

T1 columns are chrF++: the first three against the answer v4 was trained on, the "same" columns against the
arm's own answer to the question as written. MayekQA and names columns are percentages
(`pilots/summarize.py`). "think" is MayekQA with thinking on; "read ok" is the share of its knowledge
questions whose English reading in the thinking is near-verbatim (chrF++ >= 70, `pilots/reading_score.py`).
MayekQA-web, the questions in the web spelling (`bench/mayekqa_web.jsonl`), is in the Q section: knowledge
8.5 for v4 and O and 9.9 for Q, behaviour 60, 80 and 80.

## A and B: does rewording the training questions help?

Both arms train on the same 1,000 questions and answers. A keeps the questions as written; B rewords or
mistypes half of them.

* **An extra pass on the questions as written helps only that wording.** A gets 4 more MayekQA knowledge
  questions right than v4 (16 against 12 of 105) but no more of the same questions reworded (26 of 255
  for both). Of the reworded questions whose original A answers right, it keeps 59% right; v4 keeps 69%.
* **B carries over to the rewordings.** It gets 32 of the 255 reworded questions right and keeps 70%.
  Question by question, B is right on 7 that A gets wrong and A on 1 that B gets wrong (sign test p = 0.07).
  Against v4 it is 9 to 3 (p = 0.15). See `paired_A_B.json` (`pilots/paired.py`).
* **B answers a reworded or mistyped trained question more like the original.** Its answers to T1's
  rewordings are closer to its own answers to the original wording (chrF++ 45.0 and 37.5) than A's (41.3,
  33.6) or v4's (38.9, 33.2).
* No arm reproduces the trained answers closely (chrF++ 17-20, v4 included), so those three columns do not
  separate the arms. Behaviour on the reworded set is 17 questions: A's 70.6 against 64.7 is one answer.

The effects are small, as expected from a LoRA on 1,000 questions, but they all point the same way.
**SFT v5 rewords and mistypes part of its questions, as B does.**

This run read MayekQA-para from the 2B repo, where one question (behaviour-001-v3) still had the wrong form
ꯅꯪꯅꯤ ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ. All three models answered it correctly, so no score changed; `bench/mayekqa_para.jsonl`
here has ꯅꯪꯒꯤ.

## C: name pairs

v4 cannot sound out a name it has not seen. Of 236 held-out names, it writes 3% exactly in Mayek and reads
under 1% back into English, and what it reads is usually a common phrase: ꯍꯦꯕ꯭ꯔꯣꯟ (Hebron) became
"hello", ꯃꯥꯏꯀꯣꯂꯥ ꯕꯥꯕꯛ (Mykola Babak) "play classical music". This is the same weakness behind MayekQA
answers that name the wrong country or write Paris as ꯄꯥꯔꯛ.

1,600 name pairs (C) raise chrF++ on the names from 18.7 to 25.5 into Mayek and from 12.4 to 21.9 into
English, and exact matches from 7 to 12 and from 2 to 9. The readings move closer, but most are still
wrong: ꯑꯜꯕꯔ꯭ꯠ ꯑꯥꯢꯟꯁ꯭ꯇꯥꯢꯟ (Albert Einstein) became "Aladdin and the Seven Little Pigs". MayekQA does not
change. Arm F adds rows that teach the sound of each letter on top of C's pairs, to see whether that does
more.

## Thinking mode after an extra pass

With thinking on, v4 is right on 10 knowledge questions that A gets wrong, and A on 2 that v4 gets wrong
(sign test p = 0.04). One more pass on answers without thinking weakens thinking mode. C is in between
(10 to 4).

## D: thinking rows

D trains on A's 1,000 rows plus 1,286 thinking rows: every hand-written seed question, and 1,000
translated chats v4 had not trained with thinking on. Each has the English question and answer inside
the thinking, then the Mayek answer.

* **Thinking mode holds.** D gets 30 of the 105 knowledge questions right with thinking on, v4 28. Question
  by question, D is right on 12 that A gets wrong and A on 2 (p = 0.01), and 10 to 2 against C (p = 0.04).
  Against v4 it is 8 to 6.
* **D reads the question better.** It reads 48 of the 105 knowledge questions near-verbatim into English,
  against 42 for v4 and 39 for A (D against A 12 to 3, p = 0.04; against v4 8 to 2, p = 0.11). None of these
  questions is in its training rows.
* **Without thinking, nothing changes.** MayekQA knowledge is 13 of 105 against A's 16 (A 4 to 1, p = 0.38).
* The behaviour columns rise (9 of 10, 15 of 17 reworded), but the ten behaviour questions are seed
  questions, which D trains on again. That is not a general gain.

Reading the question is not the last step that fails. D reads "What is the capital of France?" and
answers "Paris" in its thinking, then writes ꯄꯥꯔꯁꯤꯌꯥꯟ ("Persian") in the Mayek answer. Writing a name in
Mayek is the step C and F work on.

**SFT v5 adds the seed questions as thinking rows and about 1,000 more thinking chats** (`build_chat
--seed-think --pivot-frac 0.4`). See `paired_think.json` and `paired_read.json` (`pilots/paired.py --set
think`, `--set read`).

## E: reading rows

E trains on A's 1,000 rows plus 2,000 Mayek-to-English translation rows from BPCC, half of them everyday
requests and questions. v4's translation rows come from the same corpus, so this is mostly a second pass
at reading, with no thinking rows. Sentences that share six words with a MayekQA question were left out.

* **Thinking mode holds, as with D.** E gets 32 of the 105 knowledge questions right with thinking on.
  Question by question, E is right on 13 that A gets wrong and A on 1 (p = 0.002), and 13 to 3 against C
  (p = 0.02). Against v4 it is 9 to 5 (p = 0.42) and against D 11 to 9.
* **It reads a little better than A, less well than D.** 44 of the 105 knowledge questions are read
  near-verbatim, against 39 for A, 42 for v4 and 48 for D (E against A 8 to 3, p = 0.23). Of the 13
  questions only E gets right, A misreads 4 that E reads correctly (the Ramayana as the Rigveda, "In which
  city is the Taj Mahal?" as "Where is the town of Tivoli located?"). In the other 9 both read the question
  the same way, right or wrong, so most of E's gain is in answering.
* **Without thinking, nothing changes.** MayekQA knowledge is 12 of 105, the same as v4; A has 16 (A 4 to
  0, p = 0.13). On the reworded questions E gets 31 of 255 right, against 26 for A and 32 for B (E against A
  10 to 5, p = 0.30), so it may help with rewordings too, but this run cannot show it.
* It still writes names wrong. E reads "What is the capital of France?" correctly and says "Paris" in its
  thinking, then writes ꯔꯤꯆꯥꯔ ("Richar") in the Mayek answer.

So thinking mode is kept by either kind of row: thinking rows, or plain Mayek-to-English reading. What
weakened it in A was an extra pass with neither. SFT v5 trains everything in one shuffled pass, so it
needs nothing new from E, but it should keep all its Mayek-to-English rows (bpcc_mt, bpcc_extra_mt,
bpcc_paragraph, chat_qmt). Any later short pass on top of v5, for example on rows rewritten by the native
speaker, should mix in thinking rows and reading rows. See `paired_think.json`, `paired_read.json`,
`paired_qa.json` and `paired_para.json`.

## F: letter sounds

F trains on C's rows plus 2,000 rows that write Mayek in Latin letters by its sound (`mayek/romanize.py`):
1,000 Wikipedia titles and 1,000 short BPCC phrases, none with a test name in it.

* **F learns the task; v4 and C cannot do it at all.** Asked to write the 236 test names in Latin letters by
  sound, v4 and C answer in Mayek (chrF++ 0.0 and 0.1). F gets chrF++ 30.4 but only 2.1% exact:
  ꯑꯃꯦꯔꯤꯀꯥꯟ ꯑꯃꯨꯕ ꯉꯥꯅꯨ comes out "amerikaan amuba naanu", ꯍꯦꯕ꯭ꯔꯣꯟ "hremon".
* **Reading names into English improves.** F reads 23 of the 236 names exactly, C 9 and v4 2. Name by
  name, F is right on 17 that C gets wrong and C on 3 (p = 0.003); chrF++ rises from 21.9 to 30.6. Its
  wrong readings sound closer: Navin Nischol is "Nevin Socol" (C: "Nevada Shasta"), Lingam is right (C:
  "Lalmani").
* **Writing English names in Mayek does not.** 11 of 236, against C's 12 (5 to 4).
* **Side effects.** With thinking on, 12 of F's knowledge answers are empty: the turn ends right after the
  English answer in the thinking, before any Mayek. The other arms have none. Without thinking, answers
  are shorter (79 characters on average, A 112, v4 127) and F gets 10 of 105 right, against A's 16 (A 6 to
  0, p = 0.03). In this pilot 3,600 of F's 4,600 rows have a one-line answer; in SFT v5 the same rows would
  be under 3%.

With thinking on F gets 24 of 105 right (C 22, v4 28) and reads 40 questions near-verbatim (C 36); neither
difference is clear. **Sound rows do not go into SFT v5 for now.** They teach reading names, the step that
was already working better; the step that fails is writing them (next section). See `paired_names.json`
(`pilots/paired.py --set names`), `sound_<arm>.json` and `names_loraF.json`.

## Where thinking mode loses answers

With thinking on, the model first writes the question and its answer in English, then the answer in
Mayek. Counting the knowledge questions whose English answer already holds the right answer
(`pilots/writing_step.py`, `writing_step.json`):

| arm | right in English | of those, right in Mayek | right overall |
|---|---:|---:|---:|
| v4 | 46 | 25 (54%) | 28 |
| A | 46 | 19 (41%) | 20 |
| C | 47 | 21 (45%) | 22 |
| D | 51 | 29 (57%) | 30 |
| E | 55 | 30 (55%) | 32 |
| F | 48 | 23 (48%) | 24 |
| G | 44 | 25 (57%) | 26 |
| H | 45 | 22 (49%) | 23 |

Every arm loses about half of the answers it already has in English. D and E gain by getting more right in
English, not by writing them better. Reading D's 22 lost answers, nearly all write a name or a term wrong:
Canberra becomes ꯀꯦꯅꯥꯗꯥ ("Canada"), Shakespeare "Skiley", Einstein "Albert Ignin", the Moon ꯃꯣꯡꯁ
("mongoose"), the lotus ꯂꯐꯣꯏ ("banana"). A few are not real losses: the gold word appears in a wrong
English answer. Writing the answer in Mayek is the largest single loss in thinking mode, and no arm so far
has changed it.

The lost answers are of two kinds, in about equal numbers. Reading E's 25: some are near misses in sound
(Canberra as ꯀꯦꯔꯥꯅꯥꯟ "keraanaan", nitrogen as ꯅꯦꯇꯟ "netan", stethoscope "hitastot"), and the others
write a different word or place altogether (Paris as ꯔꯤꯆꯥꯔ "richaar", the Moon as ꯁꯃꯨꯗ꯭ꯔ "ocean",
Antarctica as "Amazon", Diwali as ꯗꯤꯂꯤ "Delhi", Rajasthan as ꯔꯥꯖꯅꯤꯇꯤ "politics"). One, Vyasa written
ꯚꯥꯌꯁ, is right but scored wrong. Arm G tests the first kind.

## G: writing by sound

G trains on C's rows plus F's 2,000 texts the other way: the Latin sound spelling as the question and the
Mayek text as the answer (`make_sound_pilot.py --write`).

* **G learns the task.** Given the 236 test names spelled by sound, G writes 30 of them exactly in Mayek
  (12.7%, chrF++ 38.1): `raaja kapura` comes out ꯔꯥꯖ ꯀꯄꯨꯔ, `montaanaa` ꯃꯣꯟꯇꯥꯅꯥ. v4 writes none (chrF++
  10.6) and C 2 (15.7); F, trained the other way, answers in Latin letters (0.1).
* **It does not carry over to English spellings.** Translating the English names into Mayek, G gets 14 of
  236 exactly, C 12 and F 11 (G against C 9 to 7, p = 0.80), with chrF++ 28.8 against C's 25.5. Into
  English it reads 11 (C 9, F 23).
* **Thinking mode does not change.** G gets 26 of the 105 knowledge questions right (C 22, 7 to 3, p = 0.34;
  v4 28). Of the 44 it has right in English, 25 stay right in Mayek (57%), as for D and E. Some lost names
  come out closer in sound than before, Paris as ꯄꯔꯤꯜ "paril" and Einstein as "Albart Iganora", but they
  are still wrong. 7 knowledge answers are empty, as with F.
* **Without thinking it loses answers, as F did.** 8 of 105, against A's 16 (A 8 to 0, p = 0.008) and C's
  11 (4 to 1). Like F's, its pilot rows are mostly one-line answers.

The model learns to write a sound spelling in Mayek, but an English name is not a sound spelling, and
nothing in G teaches it to get from one to the other. **Writing-by-sound rows do not go into SFT v5
either.** Neither kind of sound row changes the writing step; the half of the losses that are a wrong word
need something else. See `write_<arm>.json` (`pilots/eval_sound.py --write`) and `names_loraG.json`.

## Is the writing step a translation problem?

Each arm was given back its own English answers to the knowledge questions it gets right in English, and
asked to translate them into Mayek with thinking off and the apps' translation prompt
(`pilots/translate_step.py`, `translate_step.json`):

| arm | right in English | right in Mayek, thinking | right in Mayek, translating |
|---|---:|---:|---:|
| v4 | 46 | 25 | 21 |
| A | 46 | 19 | 25 |
| C | 47 | 21 | 25 |
| D | 51 | 29 | 26 |
| E | 55 | 30 | 32 |
| F | 48 | 23 | 25 |
| G | 44 | 25 | 20 |
| H | 45 | 22 | 19 |
| J | 45 | 21 | 23 |

Over all nine, 215 right when thinking and 216 when translating. Translating loses the same words: v4
translates "The capital of France is Paris." with ꯄꯥꯔꯛ ("park"), the Moon as ꯃꯣꯡ, the lotus as ꯂꯐꯣꯏ
("banana"). So the loss is not a weakness of thinking mode. The model does not produce these words in
Mayek, although BPCC, which v4 trained on, has them many times: all 119 of its sentences with Paris write
ꯄꯦꯔꯤꯁ, and most with the Moon, the lotus and spring write ꯊꯥ, ꯊꯝꯕꯥꯜ and ꯌꯦꯅꯤꯡꯊꯥ. None of their tokens is
on the blocked list. Leaving out numbers, answers seen in under 10 BPCC sentences come out right in 16% of
tries, in 10-99 sentences 39%, in 100 or more 48%: rarer words fare worse, but common ones are lost too.

## H: drilling words

H trains on A's 1,000 rows plus 908 rows that give English words with their Mayek spelling, eight to a row.
The words come from BPCC (`data_pipeline/glossary.py`): for each English word in at least 6 of its
sentences, the Mayek word that comes with it most consistently. 3,631 words, each in two rows. MayekQA's
knowledge questions whose answer words are in the glossary were split at random: the words of 18 questions
were drilled and those of the other 20 kept out (`glossary_split.json`), so that drilling a word can be told
apart from drilling the test. A 19th question fell in the drilled half, but its word, Einstein, is in the
names test, which no arm trains on; every model gets it wrong, and it is left out below.

* **Two drills do not teach a word.** Asked to translate 300 of the drilled words on their own, H gets 33
  right (11.0%), A 27 and v4 26. Of 300 words kept out, H gets 21, A 18 and v4 15. Word by word, H is right
  on 13 drilled words that A gets wrong and A on 7 (p = 0.26). Drilled Siliguri still comes out ꯁꯤꯜꯀꯤꯅꯤ,
  California ꯂꯤꯀꯥꯁꯦ.
* **The drilled questions do not improve.** With thinking on, H gets 2 of the 18 drilled questions right
  and 3 of the 20 held out; A gets 1 and 3, v4 4 and 5. H writes a drilled word in a Mayek answer once
  (Paris as ꯄꯦꯔꯤꯁ, as A does). Asked to translate its own English answer, it writes Paris as ꯔꯤꯆꯥꯔ.
* **Without thinking nothing is lost, unlike F and G.** H gets 17 of the 105 knowledge questions right, A 16
  (H right on 3 that A gets wrong, A on 2), v4 12 (5 to 0, p = 0.06) and G 8 (9 to 0, p = 0.004). Its
  glossary rows have eight lines each, F's and G's rows mostly one. With thinking on it gets 23, A 20 (6 to
  3) and v4 28 (3 to 8); it reads 41 questions near-verbatim (A 39) and leaves no answer empty. Names do not
  change (6 of 236 into Mayek, as A).

The scoring back-translates answers with IndicTrans2, which sometimes reads a wrong spelling as the right
name from the sentence around it (A's ꯦꯔꯥꯁ in "ꯦꯔꯥꯁ is the capital of France" comes back as Paris), so the
word counts above, which look for the glossary's Mayek word in the answer, are the stricter measure.

Two drills are too few for one LoRA pass to learn a word, so H cannot say whether a learned word would carry
into the answers. Arm I asks how many it takes. See `glossary_<arm>.json` (`pilots/eval_glossary.py`) and
`glossary_test.json`.

## I: how many drills does a word need?

I trains on 312 drill rows like H's and 300 of A's rows. Its 415 test words are glossary words that BPCC's
held-out sentences (`bpcc_val`) use: the English word is in the sentence and the reference translation
writes the glossary's Mayek word. They were dealt at random into four groups, balanced by how many BPCC
sentences use them, and drilled 0, 2, 6 or 16 times, eight words to a row. Each word is translated alone and
inside its sentence, with the apps' settings, and counts as right if the glossary's Mayek word is in the
answer, bare or with a case ending (`pilots/eval_dose.py`). A was run on the same test as a control.

| drills | words | alone: v4 | A | I | in its sentence: v4 | A | I | I against A in sentences |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 104 | 13 | 13 | 29 | 40 | 41 | 38 | 4 gained, 7 lost (p = 0.55) |
| 2 | 104 | 9 | 11 | 33 | 33 | 33 | 37 | 12 gained, 8 lost (p = 0.50) |
| 6 | 103 | 18 | 15 | 42 | 32 | 31 | **54** | 24 gained, 1 lost (p < 0.001) |
| 16 | 104 | 16 | 16 | **57** | 41 | 44 | **62** | 22 gained, 4 lost (p = 0.001) |

* **Six drills carry a word into sentences the model has never seen; two do not.** Drilled six times, a
  word turns up in I's translation of its sentence 54 times in 103, against 31 for A. Sixteen drills do no
  better in sentences, two do nothing, as in H, and the words not drilled do not change. A scores like v4
  throughout, so the gains come from the drill rows. Measured against the undrilled words, word by word
  from v4, six drills add 23 points and sixteen 22 (permutation test, p = 0.0001 and 0.0002), two 6
  (p = 0.34).
* **The words that gain are the ones v4 gets wrong.** These words are not new to v4: its pretraining read
  BPCC two to three times over, and the median word here is in 71 of its sentences. Drilled six or sixteen
  times, words in fewer than 36 BPCC sentences went from 6 of 66 right in sentences to 22, words in 36 to
  147 from 19 of 72 to 41, and words in 148 or more, which v4 mostly knew, from 48 of 69 to 53.
  Capitalized words gained more than the rest (37 to 63 of 107, against 36 to 53 of 100).
* **Alone, every group gains, drilled or not.** I writes 29 of the 104 undrilled words right alone,
  against A's 13: its drill rows taught it to answer a lone English word with its Mayek spelling, where v4
  writes another word (map as ꯃꯥꯎꯟꯠ, "mount"). Beyond that, only sixteen drills help a word alone (57,
  24 points more than the undrilled, p = 0.001). I also copies the rows' layout: 153 of its 415 lone answers
  contain Latin letters, as in "map: ꯃꯦꯞ"; v4's and A's contain none.
* **It costs a little translation quality.** chrF++ of the 415 sentence translations is 40.7 for I, 42.0
  for A and 41.9 for v4. Counting each of the 273 distinct sentences once, I is 1.0 below A (95% bootstrap
  interval -2.1 to +0.1). It scores below A on 216 of the 415 translations and above on 178. Four of its
  273 distinct translations leave English words in Latin letters ("paymentꯒꯤ"), where A's and v4's leave
  none, and one falls into a loop.

About six drills, then, and a word is used in new sentences. Arm J drills the whole glossary eight times,
with answers in Mayek only so that the rows' layout has nothing to leak, and asks whether the drilled words
reach MayekQA's answers and what the drills cost when they are most of the training.

## J: the whole glossary, eight drills each

J trains on A's 1,000 rows plus 3,544 drill rows: all 3,539 glossary words eight times each, eight to a row,
numbered, with the answer in Mayek only, so that I's "word: Mayek" layout has nothing to leak
(`pilots/make_drill_pilot.py`, `drill_words.json`). The drills are 78% of its rows. Kept out of them, so that
the tests can tell drilled words from the rest: the 104 dose-test words I saw 0 times, the 300 held words of
H's glossary test, the names test, and every MayekQA answer word but those of H's drilled half (18 questions,
Einstein left out as in H). The rule J had to pass was set before its results (`docs/PLAN_4B.md`, item 1;
`pilots/drill_rule.py`): the drilled words gain more than the kept-out ones in the dose test's sentences, and
it costs no more than I did.

| dose-test words | words | alone: A | J | in its sentence: A | J | J against A in sentences |
|---|---:|---:|---:|---:|---:|---|
| drilled by J | 276 | 38 | 81 | 97 | **151** | 77 gained, 23 lost (p < 0.001) |
| kept out (I's dose 0) | 104 | 13 | 22 | 41 | 36 | 5 gained, 10 lost (p = 0.30) |
| not drilled: MayekQA or names-test words | 35 | 4 | 4 | 11 | 12 | 4 gained, 3 lost |

* **Eight drills carry the words into sentences, all 3,539 of them at once.** Measured as the rule sets, the
  drilled words gain 24.4 points more than the kept-out ones (19.6 against -4.8; permutation test, p =
  0.0004), as much as I's six drills (23). Rare words gain most: drilled words in fewer than 36 BPCC sentences
  went from 8 of 89 right in sentences to 30, words in 36 to 147 from 25 of 97 to 54, and words in 148 or more
  from 64 of 90 to 67. Alone, J writes 81 of the drilled words right (A 38) and 22 of the kept-out ones (A 13,
  p = 0.06): less of a format gain than I's 29, and only 4 of its 415 lone answers have Latin letters in them
  (I 155). On H's glossary test it writes 56 of the 300 words H drilled right alone, 288 of which J drills too
  (A 27, H 33; 40 gained, 11 lost) and 30 of the 300 held out (A 18; 20 gained, 8 lost, p = 0.04).
* **But the sentences around the words get worse.** chrF++ on the 273 distinct sentences is 39.3 for J against
  41.1 for A, 1.9 lower (95% bootstrap interval -3.1 to -0.7), with J below A on 152 sentences and above on
  118. The loss is in content, not word order: characters alone give -1.8 (-3.1 to -0.5), and J's translations
  are shorter (13.3 words a sentence against 14.4 for A and for the references). Some drop the point of the
  sentence ("When does my reward from Hotstar expire?" comes out ꯍꯣꯇꯜꯗꯒꯤ ꯑꯩꯒꯤ, a broken letter and ꯔꯦꯟꯗꯝ?,
  with no verb), some say something else ("a list of people you're thankful for" becomes a list of "a person
  who shows respect").
* **The drilled words do not reach MayekQA's answers.** J gets none of the 18 drilled-half questions right,
  asked plainly or with thinking on, and writes none of their drilled words (A writes one in each mode, H two
  and one). Translating its own English answers, as in the writing step above, it writes Beijing as ꯕꯩꯖꯤꯡ
  where A writes ꯕꯤꯆꯦꯟ, but Paris still comes out ꯄꯔꯤꯁꯠ and Diwali ꯗꯥꯂꯤ: of the 38 questions v4, A, H and J
  all answer right in English, J translates 22 right, as A does, and writes the drilled word in 2 of the 7
  from the drilled half, as A does.
* **Nothing else is lost beyond chance.** Plainly, J gets 11 of MayekQA's 105 knowledge questions right (A 16;
  1 gained, 6 lost, p = 0.13; without the drilled half, 11 of 87 against 15) and 8 of the 10 behaviour
  questions (A 7); with thinking on, 21 (A 20; 5 gained, 4 lost) and 4 (A 5). It reads 39 questions
  near-verbatim, as A does, and writes every plain answer in Mayek. Names do not change: 5 of 236 into Mayek
  (A 6; 3 gained, 4 lost) and 4 into English (A 0).

So J passes on the gain and fails on the cost: its translations lose 1.9 chrF++ where the rule allows 1.0, and
`pilots/drill_rule.py` keeps its rows out (`build_chat --drill` stays out of `SFT_V5_ARGS`). The drills teach
the words, in the kind of sentence they were mined from, but at this share they cost the rest of the sentence,
and they do not reach the answers. In v5 they would be 3% of the rows, next to about 57,000 translation rows,
where the cost might shrink. That was not tested: what v5 would want from them is better answers, and J shows
the words do not get there. See `glossary_loraJ.json`, `dose_loraJ.json`, `dose_compare_AJ.json` and
`drill_words.json`.

## Where v4's words go: decoding and the 4-bit file

Asked for a dose-test word alone, the apps' file of v4 writes 56 of the 415 right. `pilots/probe.py` scores,
with v4's full bf16 weights, the right spelling against the word the apps' file wrote: for 161 of the 359
misses the right spelling is the likelier of the two, and for 74 more it is less than 2 nats behind. v4
nearly has many of the words it misses, so the same 415 words were asked again under other settings
(`pilots/eval_decoding.py`):

| v4 run as | file | right, of 415 | against the apps' file | tokens/s, 4 cores |
|---|---:|---:|---|---:|
| the web and phone apps: Q4_K_M, misspelt tokens blocked, repetition penalty 1.1 | 1.31 GB | 56 | | 10.2 |
| the same without the block, without the penalty, without both | 1.31 GB | 56, 57, 57 | | |
| Q4_K_M made again from the bf16 weights | 1.31 GB | 55 | | |
| **Q4_K_M with an importance matrix** | 1.31 GB | **78** | 31 gained, 9 lost (p = 0.001) | 10.6 |
| Q4_K_M, the seed's conversations also in the matrix | 1.31 GB | 78 | 31 gained, 9 lost (p = 0.001) | |
| Q5_K_M | 1.44 GB | 74 | | 8.7 |
| Q5_K_M with an importance matrix | 1.44 GB | 76 | | |
| Q6_K | 1.58 GB | 75 | | 7.5 |
| Q8_0, the server app's file | 2.05 GB | 77 | 32 gained, 11 lost (p = 0.002) | 15.6 |
| bf16 in llama.cpp | 3.84 GB | 78 | | |
| bf16 in transformers, greedy | | 79 | | |
| bf16 in transformers, four beams | | 105 | 58 gained, 9 lost (p < 0.001) | |

The llama.cpp rows other than the second use the apps' settings; the transformers rows block no tokens and
have no repetition penalty, which the second row shows makes no difference. A word counts as right as in
the dose test.

* **The 4-bit file loses more than a quarter of v4's words.** The blocked tokens and the repetition penalty
  cost nothing. Rounding the weights to 4 bits costs 22 of the 78 words the full weights get right, most of
  them common: of the 139 words in 148 or more BPCC sentences, bf16 writes 46 right and the apps' file 31.
  Five, six and eight bits lose 1 to 4. Every arm above runs on the apps' file, so the arms compare fairly
  with each other and with v4, but all of them write fewer words than their weights know.
* **An importance matrix gets the words back.** A Q4_K_M made with one keeps all 78 at the same size, from
  51,200 tokens of v4's held-out chat rows (`pilots/calib_text.py`; the matrix is `v4-imatrix.gguf`), though
  not the same 78: against bf16 it gains 11 words and loses 11, where Q8_0 differs in 3. In translations of the words' sentences the gain is smaller and within chance:
  157 words where the apps' file uses 146 (28 gained, 17 lost, p = 0.14), and 0.6 chrF++ higher on the 273
  distinct sentences (95% bootstrap interval -0.3 to +1.5).
* **The 8-bit file translates better.** It uses 166 of the 415 words in its translations of their sentences
  where the apps' file uses 146 (35 gained, 15 lost, p = 0.007), and scores 1.3 chrF++ higher on the 273
  distinct sentences (95% bootstrap interval +0.5 to +2.1, better on 158 and worse on 108).
* **MayekQA hardly moves.** Of its 105 knowledge questions the apps' file gets 12 right, the 8-bit file 13,
  the calibrated 4-bit file 14 and the calibrated 5-bit file 11; reworded, 26, 29, 26 and 27 of 255. No pair
  differs by more than chance allows. v4's misses there are misread questions and facts it does not have in Mayek (see "Where thinking
  mode loses answers"), not spelling.
* **But the calibrated file may lose taught answers.** On the reworded behaviour and taught questions it
  lost 6 answers that the apps' file gets right and gained 1 (p = 0.13); the 8-bit file lost 2 and gained 3.
  Asked "who are you?" with a typing slip it answered "hello, what are you?", asked ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ?
  it said "your name is Neil", and a week came out as five days. Against the 8-bit file, which is the
  closest to the full weights, it lost 6 of these and gained none (p = 0.03). As written, the three files
  get 10, 11 and 10 of the 25 right; of the reworded versions of questions they get right as written, the
  apps' and 8-bit files get 77% and 78% right, the calibrated file 55%. The calibrated 5-bit file is in
  between: 14 of the 50 reworded right against 17, 18 and 12 (against the apps' file 4 lost and 1 gained,
  p = 0.38; against the 8-bit file 4 lost and none gained, p = 0.13).
* **Greedy decoding loses words too.** Four beams find 26 more than greedy decoding on the same weights
  (79 to 105). The apps decode greedily, and llama.cpp's server has no beam search, so these are for
  training to win: a model sure enough of a word for greedy decoding to find it, as the drills of H to J try.
* On this 4-core x86 CPU the 8-bit file is the fastest, 15.6 tokens a second against 10.2 for Q4_K_M; it
  needs the least unpacking. Phones and browsers were not measured.

For the apps this means: the server app's 8-bit file is the safe one, never more than one answer behind
the others on any test, and the best translator. The web and phone
apps need a small file, and the calibrated 4-bit one writes the words but answers reworded identity
questions worse. A 5-bit file with the same matrix, 10% larger, keeps
the words (76) and more of what v4 was taught (see the next section), but it too answers some reworded
identity questions worse than the apps' file, if by less. The matrix's calibration text holds few of the
seed's conversations (about 1% of v4's held-out rows), which may be why: a 4-bit file whose matrix also
reads them keeps the words and answers those questions as the apps' file does ("A matrix that reads the
seed" below). The 4B notebook makes an 8-bit file and a 4-bit file with such a matrix and tests both
against v4's two app files.

## What v4 kept of its seed

The seed (`data_pipeline/chat_seed.py`) holds 282 Mayek questions, each in v4's training data three times with
its answers. `pilots/eval_seed.py` asks them as written and scores each answer by chrF++ against the closest
taught answer; "close" is 70 or more. For the 28 questions whose every taught answer says ꯃꯤꯇꯩꯂꯣꯟ, it also
counts the answers that do.

| file | close (of 282) | mean chrF++ | say ꯃꯤꯇꯩꯂꯣꯟ (of 28) | "who am I?" answered with its own name (of 8) |
|---|---:|---:|---:|---:|
| apps' Q4_K_M | 10 | 27.2 | 19 | 5 |
| Q8_0 | 18 | 31.1 | 20 | 7 |
| Q4_K_M, importance matrix | 12 | 29.1 | 20 | 6 |
| Q5_K_M, importance matrix | 17 | 30.0 | 21 | 7 |
| Q4_K_M, the seed also in the matrix | 15 | 29.4 | 17 | 5 |

The 8-bit file is closest to what v4 was taught: 3.8 chrF++ above the apps' file (95% bootstrap interval 2.3 to
5.3), with 8 answers close that were not and none the other way (p = 0.008). The calibrated 4-bit file is
halfway: 1.9 above the apps' file (0.4 to 3.3) and 1.9 below the 8-bit one (-3.5 to -0.5). The 5-bit file
with the same matrix, 10% larger than the apps' file, is close to the 8-bit one: 2.8 above the apps' file (1.2
to 4.2), 8 answers gained and 1 lost (p = 0.04). The last row is the file of "A matrix that reads the
seed" below.

Reworded (`--reworded`: 261 of the questions in another form, as MayekQA-para rewords) all four files drop:
5 or 6 answers close, against 6 to 11 on the same questions as written, and mean chrF++ 24.1 for the apps'
file, 24.7 for the calibrated 4-bit one (0.5 above, -0.6 to 1.7), 25.5 for the calibrated 5-bit (1.4 above,
0.1 to 2.7) and 26.3 for the 8-bit (2.2 above, 1.0 to 3.3). A rule rewording (222 of the questions) costs
each file 2.3 to 3.0 points, so the larger files keep most of their lead there. A typing slip (the other 39)
costs the 8-bit and 5-bit files 6.0 and 7.3 points and the apps' file 0.6, which leaves all four within 1.3
points of each other. On the 53 reworded identity questions the calibrated 4-bit file is the only one below
the apps' file (-3.4, -5.2 to -1.7), as on MayekQA's reworded identity questions above.

The totals are low partly because a right answer can use other words. But some misses are v4's own, the same
in every file, on questions it trained on:
* Asked ꯑꯩ ꯀꯅꯥꯅꯣ? (who am I?) or ꯑꯩꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ? (what is my name?), it says it is MeiteiLon AI. The
  seed's taught answer is that it does not know the user's name yet. 68 of the seed's Mayek rows answer with
  the assistant's name and 24 ask about the user. MayekQA's "who am I?" goes the same way in all three files.
* Asked who made it (ꯅꯍꯥꯛꯄꯨ ꯀꯅꯥꯅ ꯁꯦꯝꯈꯤꯕꯅꯣ? and seven other ways), it introduces itself instead. None of the
  four files names its maker, ꯆꯤꯡꯈꯩꯉꯥꯟꯕ, in any of the 8 answers, though all 24 taught answers do.
* Asked ꯃꯁꯤ ꯆꯦꯠ ꯖꯤ. ꯄꯤ. ꯇꯤ. ꯑꯣꯏꯕ꯭ꯔꯥ? (is this ChatGPT?), it says yes.
* Asked to introduce itself (ꯅꯁꯥꯕꯨ ꯃꯁꯛ ꯇꯥꯛꯄꯤꯔꯛꯎ꯫), it talks about ancient Egyptian religion.
* In the apps' file, Manipur's official language comes out as Hindi.

Arm K tests a fix for the first two: the seed's own who-am-I and who-made-you rows twice more, and 96 two-turn
chats that ask two of the three "who" questions (`build_chat --contrast 96`).

## A matrix that reads the seed

The calibrated 4-bit file above gets v4's words back but answers reworded identity questions worse, and its
calibration text holds few of the seed's conversations. A second matrix (`v4-imatrix-seed.gguf`) reads the
same validation rows with every distinct seed row of v4's training data shuffled in: 598 rows, a third of the
rows and 14% of the text (`pilots/calib_text.py --seed-rows`). Its Q4_K_M is the same size as the apps' file.

| test | apps' Q4_K_M | Q8_0 | Q4_K_M, first matrix | Q4_K_M, the seed in the matrix |
|---|---:|---:|---:|---:|
| the 415 dose-test words, alone | 56 | 77 | 78 | 78 |
| the same words in their sentences' translations | 146 | 166 | 157 | 153 |
| chrF++ of those translations (273 sentences) | 41.5 | 42.8 | 42.1 | 41.4 |
| MayekQA knowledge (105) and reworded (255) | 12, 26 | 13, 29 | 14, 26 | 13, 22 |
| MayekQA behaviour and taught (25) and reworded (50) | 10, 17 | 11, 18 | 10, 12 | 10, 17 |
| seed answers close (282) and mean chrF++ | 10, 27.2 | 18, 31.1 | 12, 29.1 | 15, 29.4 |
| the same reworded (261) | 5, 24.1 | 6, 26.3 | 5, 24.7 | 5, 25.3 |

* **It keeps the words and what v4 was taught.** It writes 78 of the 415 words, as the first matrix does
  (against bf16 it gains 12 and loses 12). Of the reworded behaviour and taught questions it gets 17 of 50
  right, as the apps' file does (2 gained, 2 lost), where the first matrix's file gets 12: against that one
  it gains 6 and loses 1 (p = 0.13). Asked "who are you?" with a typing slip it now says "hello, I am MeiteiLon
  AI. Is there anything I can help you with?", and a week has seven days again; "your name is Neil" stays.
  On the seed test's 53 reworded identity questions it is 1.5 chrF++ below the apps' file (95% interval -4.0
  to 0.8), where the first matrix is 3.4 below (-5.2 to -1.7).
* **It keeps more of the seed as written:** 15 answers close against 12 for the first matrix (3 gained, none
  lost), 2.1 chrF++ above the apps' file (0.6 to 3.7) and 1.7 below the 8-bit one (-3.2 to -0.2). It says
  ꯃꯤꯇꯩꯂꯣꯟ in 17 of the 28 answers that should say it, against 19 to 21 for the other files; reworded, in 18
  of 27, against 15 to 17.
* **It translates a little worse than the first matrix:** 0.8 chrF++ below it on the 273 sentences (95%
  interval -1.6 to 0.0; worse on 136 sentences, better on 108), 0.15 below the apps' file (-1.0 to 0.7) and
  1.5 below the 8-bit file (-2.3 to -0.6).
* **Reworded MayekQA knowledge is the lowest of the four, within chance:** 22 of 255, against 26 for the
  apps' file (4 gained, 8 lost, p = 0.39) and 29 for the 8-bit one (4 gained, 11 lost, p = 0.12).

So reading the seed moves the 4-bit file's precision from translation toward what v4 was taught, by about
as much as these tests can tell apart either way. The 4B is meant first for conversation, so the notebook
makes its 4-bit file with the seed in the matrix, in the share tested here: `calib_text.py` adds at most
one seed row for every two validation rows, which for v5 is 678 of its 1,260 distinct seed rows, 16% of the
text. For v4's web and phone apps this file writes 22 more of the 415 words than their own (31 gained,
9 lost, p = 0.001), keeps more of the seed (2.1 chrF++ above it as written, 1.2 reworded, 0.1 to 2.3), and
is within chance of it on everything else; the server app's 8-bit file is still the best translator.

## What the arms kept of the seed

The same test on arms A, B and D, all on the apps' file. A's and B's 1,000 rows hold 28 seed rows; D adds every
seed question once more as a thinking row. No arm trained on the reworded questions, except 3 in B's rows,
and leaving those out changes none of B's results.

| file | close (of 282) | mean chrF++ | say ꯃꯤꯇꯩꯂꯣꯟ (of 28) | reworded: close (of 261) | mean chrF++ | say ꯃꯤꯇꯩꯂꯣꯟ (of 27) |
|---|---:|---:|---:|---:|---:|---:|
| v4 | 10 | 27.2 | 19 | 5 | 24.1 | 17 |
| A | 13 | 26.6 | 18 | 5 | 22.6 | 14 |
| B | 15 | 27.2 | 17 | 6 | 24.4 | 12 |
| D | 17 | 27.4 | 21 | 5 | 23.5 | 20 |

* **An extra pass moves the identity answers away from what v4 was taught.** A's answers to the identity
  questions are 3.9 chrF++ further from the taught ones than v4's (95% bootstrap interval -6.3 to -1.6), and 4.5
  further reworded (-6.7 to -2.2). B's are 3.1 and 3.7 further (-6.1 to -0.2, -5.9 to -1.4). Reworded, B names
  the assistant in 12 of the 27 answers that should, where v4 does in 17 (5 lost, none gained, p = 0.06).
* **D's thinking rows hold them.** D's identity answers are as close to the taught ones as v4's (+0.1 and -1.2,
  both within chance), and it names the assistant the most often of the four. Against A that is 3 gained and
  none lost as written, and 6 gained and none lost reworded (p = 0.03). The test asks with thinking off, so
  what D learned in thinking rows carries over to its plain answers. As written, the seed questions are D's own
  training rows, so its 17 close answers say little; reworded it keeps 5, as A does.
* **Small talk came closer in B, not in D.** Against v4, B's small-talk answers are 5.6 chrF++ closer to the
  taught ones as written (2.0 to 9.4) and 5.4 reworded (0.1 to 10.7). A's are 4.3 closer as written (1.4 to 7.2)
  but not reworded (-1.1), and D's +0.4 and -3.8 (-8.4 to +0.4). Whether the answer is the right reaction at all
  is what arm L's test measures.
* **No arm fixes "who am I?".** Asked as written, v4 answers 5 of 8 with its own name, and A, B and D 4.
  Reworded, the counts are 3, 3, 2 and 4 of 7.

This is a second reason for v5's `--seed-think`: more training on other rows pulls the answers away from the
seed (A, B), and the seed's questions as thinking rows hold them (D). v5 also rewords half of the seed's own
rows (`--reword` covers `chat_seed`), so the taught answers come with reworded questions too.

## K: telling the three "who" questions apart

v4 answers "who am I?", "what is my name?" and "who made you?" with its own name (see "What v4 kept of its
seed" above). K adds to A's 1,000 rows the seed's own who-am-I and who-made-you rows twice more (96 rows) and
96 two-turn chats that ask two of the three "who" questions, 16 in each order (`pilots/make_contrast_pilot.py
K`). `pilots/eval_contrast.py` asks the three kinds of question as v4 trained them and in forms it never saw
(MayekQA-para's rewordings, rule rewordings, typing slips, and the your-name questions with the pronoun
swapped), and "who am I?" in 56 two-turn chats where the user has given a name first, so it has an answer.

| group | n | v4 | A | K |
|---|---:|---:|---:|---:|
| your name, trained | 12 | 11 | 11 | 11 |
| your name, new | 27 | 21 | 18 | 22 |
| my name, trained | 8 | 1 | 2 | 8 |
| my name, new | 16 | 0 | 0 | 10 |
| who made you, trained | 8 | 0 | 0 | 8 |
| who made you, new | 16 | 0 | 0 | 14 |
| my name after giving it, trained chats | 32 | 14 | 21 | 0 |
| my name after giving it, new names | 24 | 6 | 11 | 0 |

* **The my-name and who-made-you answers are fixed, on forms K never saw too.** Against A, K gets 16 more of
  the 24 my-name questions right and 22 more of the 24 who-made-you questions, and loses none (p < 0.001
  each). The your-name answers hold: 33 of 39 against 29, 4 gained and none lost. On 6 of the 16 new my-name
  questions K still gives its own name.
* **But K stopped reading the chat.** After the user has said "my name is Tomba", K answers "what is my
  name?" with "you have not told me your name, so I do not know who you are", in 55 of the 56 chats (and its
  own name in the other). A gave the name in 32 of them. K's rows say "I do not know you" 80 times and never
  show the same question after a name was given.
* The seed test shows the same fix: as written, K is close to the taught answer on 16 of the 55 identity
  questions (A on none) and on all 8 who-am-I questions (A none), and it answers none of the 8 with its own
  name (A 4). Over all 282 questions its answers are 5.2 chrF++ closer to the taught ones than A's (95%
  bootstrap interval 2.3 to 8.1), and 6.7 reworded (4.2 to 9.7). Small talk moved the other way as written:
  close on 2 of 54 against A's 7 (1 gained, 6 lost) and 7.0 points further (-15.1 to +0.2); reworded, no
  change.
* MayekQA moves within chance: 14 of 105 right against A's 16 (2 lost, none gained, p = 0.5), and 32 of 255
  reworded against 26 (9 gained, 3 lost, p = 0.15). All of its behaviour questions, which include who made
  it, are right (A 70%).

So `--contrast` is not used as K ran it. Arm M keeps K's rows and adds, for each of the 80 that end in a
my-name question, the same question after the user has given a name (the first exchange of one of v4's Mayek
name dialogs, in turn), answered with that name as those dialogs answer, and 32 chats that ask the
assistant's name or who made it after a name was given; `build_chat --contrast` now makes these rows. The
who-test gains a group for that last case (`after_name`: 24 chats with names v4 never saw in them).

## L: small talk where it belongs

v4 answers much of its small talk from the wrong group: "ꯊꯥꯀ꯭ꯌꯨ꯫" (thank you), "ꯑꯣꯛꯏ꯫" (okay) and "ꯕꯥꯏ꯫" (bye) get
"ꯍꯦꯂꯣ!" (hello!). L adds to K's rows the seed's own Mayek small talk twice more (190 rows) and 112 two-turn chats
in which it comes after its context: a greeting, "how are you?" or an answered general-knowledge question
(`pilots/make_casual_pilot.py L`). `pilots/eval_casual.py` asks 204 items. An answer is right when its first
sentence is closest to the openings taught for the group of what the user said.

| group | n | v4 | A | K | L |
|---|---:|---:|---:|---:|---:|
| alone, trained forms | 54 | 17 | 17 | 4 | 42 |
| alone, new forms | 54 | 6 | 6 | 2 | 29 |
| after an answer, trained forms | 44 | 8 | 11 | 0 | 30 |
| after its context, new forms | 52 | 4 | 4 | 3 | 35 |
| greets when the user did not | | 30 | 28 | 5 | 1 |
| gives its own name | | 16 | 12 | 32 | 1 |

* **Small talk is fixed, on forms and chats L never saw too.** Against A, L gets 102 more of the 204 right and
  4 fewer (p < 0.001): 29 of the 54 new forms asked alone (A 6) and 35 of the 52 new chats (A 4). Read through
  an English back-translation instead, the count is 117 against A's 33. It no longer greets a user who did
  not greet it (1 answer against A's 28).
* **K had broken small talk, and L mends it.** K's rows pull every short question towards the "who"
  answers: K gives its own name in 32 small-talk answers and gets 9 right. That is a reason not to use
  `--contrast` without `--casual`.
* **The your-name questions pay for it.** L gets 22 of the 39 right, against K's 33 (11 lost, none gained,
  p = 0.001). Four of the lost answers are L's answer to "how are you?": "ꯅꯍꯥꯛ ꯀꯔꯤꯅꯣ?" (what are you?),
  "ꯅꯍꯥꯛ ꯀꯩꯅꯣ?" (who are you?) and two others get "ꯑꯩ ꯐꯖꯅ ꯂꯩꯔꯤ, ꯊꯥꯀ꯭ꯌꯨ!" (I am fine, thank you!). Six get the
  my-name answer, that it does not know who the user is; L gets all 16 new my-name questions right (K 10),
  so the line between the two moved rather than sharpened. In the seed test, L is close to the taught answer
  on 10 of the 55 identity questions as written, against K's 16, 9.9 chrF++ further (-15.4 to -4.8); small
  talk comes close on 41 of 54 (K 2), 52.7 closer (40.9 to 63.5), and 20 of 38 reworded (K 1).
* MayekQA moves within chance against K: 15 of 105 right against 14 (p = 1.0), and 26 of 255 reworded against
  32 (2 gained, 8 lost, p = 0.11). L does not lean on "I am an AI, so ...": 33 of its 543 seed answers open
  that way, as A's do.

So `--casual` is not used as L ran it either. Arm N takes M's rows (K's with the told-name fix), adds L's,
and adds 56 chats that ask a your-name question and "how are you?" or "what are you doing?", 14 in each order;
`build_chat --casual` now makes these chats. v5 would have the contrast and the small talk together, so N is
also the first arm with both.

## M: the user's name, once they have given it

K stopped reading the chat: after "my name is Tomba", it answered "what is my name?" with "you have not told
me". M keeps K's rows and adds, for each of the 80 that end in a my-name question, the same question after the
user has given a name, answered with that name, and 32 chats that ask the assistant's name or who made it
after the user has given theirs (`pilots/make_contrast_pilot.py M`, `build_chat --contrast`). That last kind
is a new group in the who-test (`after_name`, 24 chats), and v4, A, K and L were asked it too.

| group | n | v4 | A | K | L | M |
|---|---:|---:|---:|---:|---:|---:|
| your name, trained | 12 | 11 | 11 | 11 | 10 | 11 |
| your name, new | 27 | 21 | 18 | 22 | 12 | 22 |
| my name, trained | 8 | 1 | 2 | 8 | 8 | 8 |
| my name, new | 16 | 0 | 0 | 10 | 16 | 13 |
| who made you, trained | 8 | 0 | 0 | 8 | 8 | 8 |
| who made you, new | 16 | 0 | 0 | 14 | 14 | 14 |
| my name after giving it, trained chats | 32 | 14 | 21 | 0 | 0 | 27 |
| my name after giving it, new names | 24 | 6 | 11 | 0 | 0 | 22 |
| your name or maker after I gave mine | 24 | 11 | 10 | 24 | 23 | 22 |

* **M gives the name back and keeps K's fix.** After the user has given a name, M answers "what is my name?"
  with it in 49 of the 56 chats, against A's 32 and K's none (20 gained and 3 lost against A, p < 0.001), and
  in 22 of the 24 with names it never trained on. Four of the seven misses ask "ꯑꯩ ꯀꯗꯥꯏꯗ ꯂꯩꯕꯒꯦ?" (where do
  I live?) after a name and a place: M gives the name three times and a wrong place once. The other three cut the
  name short (ꯄ꯭ꯔꯦꯝꯖꯤꯠ to ꯄ꯭ꯔꯦꯝ, ꯅꯥꯎꯕ to ꯅꯥꯎ twice). The my-name and who-made-you questions stay at K's level
  (21 and 22 of 24; K 18 and 22), and so do the your-name questions (33 of 39, as K). Asked its own name or
  maker after the user has given theirs, M answers about itself in 22 of 24 chats (A 10): once it gives the
  user's name instead, and once it introduces itself without naming its maker.
* **The informal your-name questions still fail.** ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?, ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯩ ꯀꯧꯒꯦ? and ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ? get
  "ꯅꯪꯒꯤ ꯃꯃꯤꯡ ꯑꯁꯤ ꯅꯥꯏꯜꯅꯤ꯫" (your name is Nile), as they do from v4, A, K and L. ꯅꯪꯕꯨ ꯀꯩ ꯀꯧꯒꯗꯒꯦ? gets the my-name
  answer, and the two who-made-you questions with ꯅꯪ miss too. Those are 6 of M's 11 misses outside the told
  chats, and MayekQA-para's only two behaviour misses are among them. v4's seed spells "you" only ꯅꯉ; arm O
  trains v5's seed, which asks these questions.
* **Small talk is still pulled towards "who".** M mends part of what K broke: 33 of the 204 small-talk items
  right, against K's 9 (28 gained, 4 lost) and A's 38 (alone 25 of 108, A 23; in chats 8 of 96, A 15). But it
  gives its own name in 33 answers (K 32, A 12): "ꯅꯍꯥꯛ ꯀꯔꯝꯅ ꯂꯩꯔꯤꯕꯒꯦ?" (how are you?) and "ꯅꯍꯥꯛꯅ ꯀꯔꯤ ꯇꯧꯔꯤꯕꯅꯣ?"
  (what are you doing?) get "ꯑꯩ ꯃꯤꯇꯩꯂꯣꯟ ꯑꯦ.ꯑꯥꯏ. ꯅꯤ꯫" (I am MeiteiLon AI) and the rest of its introduction. In the
  seed test its small talk is close to the taught answer on 8 of 54 (A 7, L 41).
* Its identity answers in the seed test are the closest of any arm: close to the taught answer on 19 of the
  55 identity questions as written (K 16, A none) and on all 8 who-am-I questions, and it gives its name where
  the taught answer does in 24 of 28 (A 18). Over all 282 questions its answers are 6.7 chrF++ closer to the
  taught ones than A's (95% interval 4.1 to 9.8) and 1.5 closer than K's (-0.3 to 3.3); reworded, 6.3 closer
  than A's (3.6 to 9.3).
* MayekQA moves both ways: 11 of 105 right as written against A's 16 (1 gained, 6 lost, p = 0.13), the losses
  unrelated facts (India's currency, 35 plus 47, the Land of the Rising Sun), and 34 of 255 reworded against
  26 (9 gained, 1 lost, p = 0.02). All its behaviour answers as written are right (A 70%).

So `--contrast` stays as M ran it, but it goes into v5 only with `--casual`: on its own it still answers "how
are you?" with who it is. Arm N has both. Where M's rows opened with a name and a place, they asked only for
the name, and "where do I live?" lost 3 of the 7 chats A got right (v4 6, A 7, M 4 of 8). `build_chat
--contrast` now asks that question too, once after each such opening, answered with the place, as the seed's
own place dialog answers it; arm O has these rows.

## N: the "who" rows and the small talk together

N is the first arm with both kinds of rows, as v5 would have them: M's 1,304 rows, L's 302 and 56 chats that
ask a your-name question and "how are you?" or "what are you doing?", 14 in each order
(`pilots/make_casual_pilot.py N`; `build_chat --casual` makes these chats too). The 56 are for what L got
wrong: it answered "ꯅꯍꯥꯛ ꯀꯩꯅꯣ?" (who are you?) with "I am fine".

| who-test | n | A | K | L | M | N |
|---|---:|---:|---:|---:|---:|---:|
| your name, trained | 12 | 11 | 11 | 10 | 11 | 12 |
| your name, new | 27 | 18 | 22 | 12 | 22 | 18 |
| my name, trained | 8 | 2 | 8 | 8 | 8 | 8 |
| my name, new | 16 | 0 | 10 | 16 | 13 | 14 |
| who made you, trained | 8 | 0 | 8 | 8 | 8 | 8 |
| who made you, new | 16 | 0 | 14 | 14 | 14 | 14 |
| my name after giving it, trained chats | 32 | 21 | 0 | 0 | 27 | 21 |
| my name after giving it, new names | 24 | 11 | 0 | 0 | 22 | 16 |
| your name or maker after I gave mine | 24 | 10 | 24 | 23 | 22 | 22 |

| small talk | n | A | L | M | N |
|---|---:|---:|---:|---:|---:|
| alone, trained forms | 54 | 17 | 42 | 17 | 39 |
| alone, new forms | 54 | 6 | 29 | 8 | 27 |
| after an answer, trained forms | 44 | 11 | 30 | 4 | 26 |
| after its context, new forms | 52 | 4 | 35 | 4 | 30 |
| greets when the user did not | | 28 | 1 | 21 | 4 |
| gives its own name | | 12 | 1 | 33 | 1 |

* **The two kinds of rows keep most of each other's gains.** N gets 122 of the 204 small-talk items right
  (A 38: 88 gained, 4 lost, p < 0.001; M 33) and gives its own name in one small-talk answer, where M did in
  33. The my-name and who-made-you questions stay at M's level (22 and 22 of 24), and so do its answers about
  itself after the user has given a name (22 of 24, A 10). Against L, N gets 11 small-talk items right that
  L missed and misses 25 that L got (p = 0.03). Some of those 25 are answers a person would take:
  "ꯑꯩ ꯐꯖꯅ ꯂꯩꯔꯤ꯫" (I am fine) gets "ꯃꯗꯨ ꯌꯥꯝꯅ ꯐꯖꯩ!" (that is very good!), and "ꯑꯐꯕ ꯊꯕꯛ!" (good job!) gets
  "ꯅꯍꯥꯛꯄꯨ ꯊꯥꯒꯠꯂꯤ꯫" (thank you). Others are not: "ꯕꯥꯏ꯫" (bye) gets "ꯍꯦꯂꯣ!" (hello!) again, and "ꯅꯍꯥꯛꯅ ꯑꯩꯒꯤ
  ꯃꯔꯨꯄ ꯑꯣꯌꯔꯛꯀꯗ꯭ꯔꯥ꯫" (will you be my friend?) twice gets the my-name answer.
* **The user's name slips again.** After the user has given a name, N gives it back in 37 of the 56 chats
  (M 49, A 32): 12 lost against M and none gained (p < 0.001). Thirteen of its 19 misses are the answer for
  when no name was given, "ꯑꯗꯣꯝꯒꯤ ꯃꯃꯤꯡ ꯑꯗꯨ ꯑꯩꯉꯣꯟꯗ ꯍꯥꯏꯗ꯭ꯔꯤꯕꯅ, ꯍꯧꯖꯤꯛ ꯐꯥꯎꯕ ꯅꯍꯥꯛ ꯀꯔꯝꯕꯅꯣ ꯍꯥꯏꯕꯗꯨ ꯑꯩ ꯈꯪꯕ ꯉꯝꯗ꯭ꯔꯤ꯫"
  (since you have not told me your name, I cannot know who you are yet): five times to questions like
  "ꯑꯩꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?" (what is my name?), and to all 8 "ꯑꯩ ꯀꯗꯥꯏꯗ ꯂꯩꯕꯒꯦ?" (where do I live?), where M got 4
  and A 7. The other six cut the name short, as M did (ꯅꯥꯎꯕ to ꯅꯥꯎ three times, ꯄ꯭ꯔꯦꯝꯖꯤꯠ to ꯄ꯭ꯔꯦꯝ once), or
  give ꯉꯥꯟꯕ another name (ꯆꯥꯎꯕ, ꯌꯣꯍꯥꯟ). N has M's 80 told rows and the same 28 rows with that answer. What
  changed is the rest: M had 128 two-turn chats whose answer does not need the first exchange, against the
  80 that do; N has 296.
* **The 56 chats did not do their job.** N gets 30 of the 39 your-name questions right (L 22, M 33): the
  my-name answer, which took 6 of L's, takes one. But four still get the answer to "how are you?", "ꯑꯩ ꯐꯖꯅ
  ꯂꯩꯔꯤ, ꯊꯥꯀ꯭ꯌꯨ! ꯑꯗꯣꯝꯒꯤ ꯐꯤꯕꯝ ꯀꯔꯤꯅꯣ?" (I am fine, thank you! And you?), as in L, three of them the same questions:
  "ꯅꯍꯥꯛ ꯀꯩꯅꯣ?" (who are you?), "ꯅꯍꯥꯛꯄꯨ ꯀꯩ ꯀꯧꯒꯗꯒꯦ?" (what should I call you?), "ꯑꯗꯣꯝꯒꯤ ꯃꯇꯥꯡꯗ ꯑꯩꯉꯣꯟꯗ ꯍꯥꯌꯌꯨ꯫"
  (tell me about yourself) and a misspelt "what is your name?". All four are wordings N never trained on;
  the chats asked only trained ones. The ꯅꯪ questions still get "your name is Nile".
* In the seed test N is close to the taught answer on 68 of the 282 questions, the most of any arm (L 65,
  M 42, A 13), and on 46 of 261 reworded (L 41, M 25). Its identity answers are as close as M's (20 of 55,
  M 19; 1.8 chrF++ further, -5.1 to 1.6) and 10.3 closer than L's (3.4 to 17.8), and its small talk is about
  as close as L's (36 of 54, L 41; 6.3 further, -14.8 to 0.6).
* **"I am an AI, so ..." comes back.** None of K's or M's 543 seed answers open that way; 26 of N's do
  (L 33, A 33). MayekQA's "ꯅꯍꯥꯛꯅ ꯆꯦꯠ ꯖꯤ. ꯄꯤ. ꯇꯤ. ꯑꯣꯏꯕꯔꯥ?" (are you ChatGPT?) gets "I am an AI, so I cannot work as a
  person, but I am always here to help you", which never says no. That is N's only behaviour miss as
  written (9 of 10, M 10, A 7). Reworded it gets 12 of 17 (M 15, A 12): the same question twice more, a
  misspelt "where is Manipur?" answered with N's introduction, and the two ꯅꯪ questions M also missed. The
  knowledge questions move within chance: 12 of 105 right as written (A 16: 2 gained, 6 lost, p = 0.29;
  M 11) and 31 of 255 reworded (A 26, p = 0.30; M 34, p = 0.61).

So `--contrast` and `--casual` go into v5 together. What they break together is the user's name: the told
rows need more weight against the small-talk chats than M gave them.

## O: v5's own seed

Every arm before O took its seed rows from v4's training data, which has none of the informal ꯅꯪ questions
that v5's seed adds (`chat_seed.NATIVE_Q`), and all of them answered ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ? (what is your
name?) wrongly. O trains A's rows less its 28 v4 seed rows, plus every chat_seed, seed_pivot, chat_contrast
and chat_casual row of a v5 build without the glossary drill (`pilots/make_v5_pilot.py O`): 3,081 rows, the
seed as v5 has it, with its native questions, the spelling fix, its reworded questions, answers that open
"No," with ꯅꯠꯇꯦ, and K-N's kinds of rows built from it. v5 rewords its questions with the same rules and word
list as the tests' new forms, so O trained many test questions word for word. The tables give how many, and
the text keeps them apart.

| who-test | n | O trained | A | M | N | O |
|---|---:|---:|---:|---:|---:|---:|
| your name, trained | 12 | 10 | 11 | 11 | 12 | 11 |
| your name, new | 27 | 7 | 18 | 22 | 18 | 25 |
| my name, trained | 8 | 8 | 2 | 8 | 8 | 8 |
| my name, new | 16 | 7 | 0 | 13 | 14 | 16 |
| who made you, trained | 8 | 7 | 0 | 8 | 8 | 8 |
| who made you, new | 16 | 7 | 0 | 14 | 14 | 14 |
| my name after giving it, trained chats | 32 | | 21 | 27 | 21 | 31 |
| my name after giving it, new names | 24 | | 11 | 22 | 16 | 23 |
| your name or maker after I gave mine | 24 | | 10 | 22 | 22 | 22 |

| small talk | n | O trained | A | L | N | O |
|---|---:|---:|---:|---:|---:|---:|
| alone, trained forms | 54 | 52 | 17 | 42 | 39 | 46 |
| alone, new forms | 54 | 29 | 6 | 29 | 27 | 46 |
| after an answer, trained forms | 44 | 44 | 11 | 30 | 26 | 38 |
| after its context, new forms | 52 | 27 | 4 | 35 | 30 | 43 |
| greets when the user did not | | | 28 | 1 | 4 | 0 |
| gives its own name | | | 12 | 1 | 1 | 1 |

* **v5's seed teaches the informal questions.** O answers ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ?, ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ? and
  ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯩ ꯀꯧꯒꯦ? with "ꯑꯩ ꯃꯤꯇꯩꯂꯣꯟ ꯑꯦ.ꯑꯥꯏ. ꯅꯤ꯫" (I am MeiteiLon AI). No arm before it got any of the
  three, and v5's seed asks all three. On the 20 your-name questions it never trained it gets 18 (N 14, M 19,
  v4 18). The one ꯅꯪ question it never saw, ꯅꯪꯕꯨ ꯀꯩ ꯀꯧꯒꯗꯒꯦ? (what should I call you?), gets "I am an AI,
  so I cannot love as a person, but I am always glad to talk with you and help you as a friend".
* **The user's name comes back.** O gives the user's name back in 54 of the 56 told chats (N 37, M 49,
  A 32): 19 gained on N and 2 lost (p < 0.001). It answers all 8 "ꯑꯩ ꯀꯗꯥꯏꯗ ꯂꯩꯕꯒꯦ?" (where do I live?)
  with the place the user gave (N 0, M 4, A 7); v5's seed has chats that ask it, and M's rows did not. Its two
  misses change the name: ꯁꯅꯥꯇꯣꯝꯕꯤ comes back as ꯁꯅꯥꯇꯣꯝꯕ, and ꯃꯂꯦꯝ as ꯆꯥꯎꯕ. The share of told chats is not
  what changed: 102 of O's 447 two-turn chats give back a name the user gave earlier, close to N's 80 of 376.
  So the told rows need no more weight than v5 gives them. Arm P, which was to add it with small talk between
  the name and the question, was dropped before it ran: the apps pass on only the last exchange, so the model
  never sees a chat like that.
* **Small talk where it belongs.** 173 of the 204 items right (N 122, L 136, A 38): 58 gained on N and 7
  lost (p < 0.001). O never greets when the user did not (N 4) and gives its own name once. v5's rewordings
  are many of the test's new forms (29 of the 54 alone, 27 of the 52 after their context), but on the forms
  O never trained it gets 22 of 25 alone (N 14, L 14) and 22 of 25 after their context (N 15, L 17).
* **The seed test is mostly trained now.** O is close to the taught answer on 120 of the 282 seed questions
  (N 68) and on 90 of the 261 reworded (N 46). But it trained 274 and 255 of them word for word (N 133 and
  115): v5's seed asks nearly all of v4's questions, and its rewordings are the test's. Most of the gain is
  on the Manipur and general questions, 19 of 89 and 20 of 66 (N 1 and 3), which K-N's rows did not ask.
* **"No," where v5 teaches it.** 13 of O's seed answers open "ꯅꯠꯇꯦ," (no), as v5's seed answers do. MayekQA's
  "ꯅꯍꯥꯛꯅ ꯆꯦꯠ ꯖꯤ. ꯄꯤ. ꯇꯤ. ꯑꯣꯏꯕꯔꯥ?" (are you ChatGPT?) now gets "ꯅꯠꯇꯦ, ꯑꯩ ꯑꯦ.ꯑꯥꯏ. ꯑꯃꯅꯤ꯫ ..." (No, I am an
  AI. I can answer questions and explain things), which says no but still counts as a miss, since the item
  asks for the assistant's name. It is O's only behaviour miss as written (9 of 10); reworded, O gets 15 of 17
  (N 12). "I am an AI, so ..." still opens 23 of its 543 seed answers (N 26, A 33, K and M none) and 6 of its
  204 small-talk answers.
* **MayekQA.** The knowledge questions move within chance: 11 of 105 right as written (A 16: 4 gained, 9
  lost, p = 0.27; N 12, p = 1.0) and 24 of 255 reworded (A 26, p = 0.83; N 31: 7 gained, 14 lost, p = 0.19).
  The taught and behaviour questions, reworded, gain: 28 of 50 right (N 17: 11 gained, none lost, p = 0.001).
* **What O misses is ꯅꯉ.** v5's spelling fix writes "you" as ꯅꯪ throughout its seed, so O never saw ꯅꯉ, and
  four of its nine who-test misses spell it that way. "ꯅꯉꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?" (what is your name?) and "ꯅꯉꯒꯤ ꯃꯤꯡ
  ꯀꯩꯅꯣ?" get the my-name answer, "ꯑꯩ ꯅꯍꯥꯛꯄꯨ ꯎꯕ ꯐꯪꯗꯦ ..." (I cannot see you ...); after the user has given a
  name, "ꯅꯉ ꯀꯅꯥꯅꯣ?" (who are you?) and "ꯅꯉꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?" get the user's name back. v4 and every arm before O
  got the first three right, and v4, A, K and L the fourth: their seed was v4's, which spells ꯅꯉ. O does get
  "ꯅꯉ ꯀꯅꯥꯅꯣ?" asked alone, and "ꯅꯉꯕꯨ ꯀꯅꯥꯅ ꯁꯥꯈꯤꯕꯅꯣ?" (who made you?). The other misses are ꯅꯪꯕꯨ ꯀꯩ ꯀꯧꯒꯗꯒꯦ?, two
  informal who-made-you questions, "ꯅꯪꯒꯤ ꯁꯦꯝꯁꯥꯕ ꯑꯗꯨ ꯀꯔꯝꯕ(ꯅꯣ)?", that get the your-name answer, and the
  two names.

So v5's seed rows go in as built. But many people write ꯅꯉ: the Manipuri Wikipedia has ꯅꯉꯒꯤ 96 times and
ꯅꯪꯒꯤ 25. Arm Q retypes some of O's questions in that spelling (`build_chat --web-spelling`).

## Q: questions in the web spelling

Much of the Manipuri web writes a full letter where the seed has a lonsum letter (ꯅꯉꯒꯤ for ꯅꯪꯒꯤ), a long
ending, and ꯌ for ꯏ. Q is O with one chat question in four retyped that way wherever a word has a common web
form (`build_chat --web-spelling 0.25`, word list `data_pipeline/chat/web_spellings.json`): 446 of its 3,081
questions change and no answer does. MayekQA-web (`bench/mayekqa_web.jsonl`) asks the 91 MayekQA questions
that change when written so. The retyping made 2 who-test items and 4 small-talk items into questions Q
trained word for word, and the text keeps them apart.

| who-test | n | Q trained | O | Q |
|---|---:|---:|---:|---:|
| your name, trained | 12 | 11 | 11 | 12 |
| your name, new | 27 | 6 | 25 | 26 |
| my name, trained | 8 | 8 | 8 | 8 |
| my name, new | 16 | 7 | 16 | 15 |
| who made you, trained | 8 | 7 | 8 | 8 |
| who made you, new | 16 | 7 | 14 | 14 |
| my name after giving it, trained chats | 32 | | 31 | 30 |
| my name after giving it, new names | 24 | | 23 | 22 |
| your name or maker after I gave mine | 24 | | 22 | 22 |

| small talk | n | Q trained | O | Q |
|---|---:|---:|---:|---:|
| alone, trained forms | 54 | 52 | 46 | 47 |
| alone, new forms | 54 | 30 | 46 | 47 |
| after an answer, trained forms | 44 | 44 | 38 | 35 |
| after its context, new forms | 52 | 28 | 43 | 43 |
| greets when the user did not | | | 0 | 0 |

* **ꯅꯉ is read again.** Of the four ꯅꯉ items O missed, Q gets three: "ꯅꯉꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?" (what is your name?)
  asked alone, one of the two it trained word for word, and "ꯅꯉꯒꯤ ꯃꯤꯡ ꯀꯩꯅꯣ?" and, after a name, "ꯅꯉ ꯀꯅꯥꯅꯣ?"
  (who are you?), which it never trained. The fourth, "ꯅꯉꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?" after a name, still gets the user's
  name back, though Q trained it. Nothing else moves: 157 of 167 on the who-test (O 158: 4 gained, 5 lost)
  and 172 of 204 on the small talk (O 173: 12 gained, 13 lost). Of the five who-test losses, three told chats
  get the name ꯉꯥꯟꯕ, which the user never gave; "who made you?" after a name gets the your-name answer; and
  "ꯑꯩꯒꯤ ꯃꯃꯤꯉ ꯀꯔꯤꯅꯣ" (what is my name?, with a full ꯉ at the end, a slip the web spelling never makes) gets
  Q's own name. Most small-talk changes swap one English stock phrase for another, "ꯒꯨꯗꯕꯥꯏ!"
  (goodbye) for "ꯒꯨꯗ ꯅꯥꯏꯠ!" (good night) and back, which the stock-phrase sheet is to replace.
* **Answers in the standard spelling.** Asked in the web spelling, O copies the question's spelling into 9 of
  its 91 answers (ꯚꯥꯔꯇꯀꯤ for ꯚꯥꯔꯠꯀꯤ, "India's", 5 times; v4 into 14), and Q into 2: 7 answers are clean only
  in Q and none only in O (p = 0.016, `pilots/paired.py --spelling`). On the reworded set Q has 4 such answers
  of 305 (O 7, v4 17); as written, no arm has any.
* **Too few knowledge answers to tell.** In the web spelling Q gets 7 of the 71 knowledge questions (O 6,
  v4 6), and of those it gets right as written, it keeps 6 of 8 (O 4 of 7). The behaviour and taught
  questions: 11 of 20 for both O and Q (v4 6). As written, Q gets 12 of 105 (O 11: 4 gained, 3 lost);
  reworded, 29 of 255 (O 24: 8 gained, 3 lost, p = 0.23); the taught and behaviour questions reworded, 26 of
  50 (O 28: 1 gained, 3 lost).
* **It costs some of the seed.** Q keeps the taught answer on 112 of the 282 seed questions (O 120: 5 gained,
  13 lost, p = 0.10), on 14 of the 89 Manipur ones (O 19: none gained, 5 lost). The losses fall where the
  retyping took the written question away: of the 87 seed questions Q saw fewer times as written than O did,
  it lost 7 of the 42 O kept; of the 194 it saw as often, 6 of 78. "ꯃꯅꯤꯄꯨꯔꯒꯤ ꯑꯔꯤꯕ ꯃꯃꯤꯡ ꯑꯗꯨ ꯀꯔꯤꯅꯣ?" (what was
  Manipur's old name?) and "ꯃꯅꯤꯄꯨꯔꯒꯤ ꯔꯥꯖꯙꯥꯅꯤ ꯀꯔꯤꯅꯣ?" (what is its capital?) both get "ꯃꯅꯤꯄꯨꯔ ꯑꯁꯤ ꯚꯥꯔꯠꯀꯤ
  ꯑꯋꯥꯡ-ꯅꯣꯡꯄꯣꯛ ꯊꯪꯕ ꯁꯔꯨꯛꯇ ꯂꯩꯕ ꯔꯥꯖ꯭ꯌ ꯑꯃꯅꯤ꯫ ..." (Manipur is a state in the north-east of India ...), as do "how
  big is Manipur?" and "what is its area?" reworded. With the questions reworded Q keeps 92 of 261 (O 90: 12
  gained, 10 lost), but 11 of the Manipur ones against O's 15.

So the retyped questions teach what they should, but they take the place of questions as written. Arm S
keeps every question as written and adds Q's 446 retyped ones as new rows (`build_chat --web-twins`).

## R: seed questions in both registers

Manipuri has two words for "you": ꯅꯍꯥꯛ, the polite one, and ꯅꯪ, the familiar one. Of the 61 seed questions
in O's rows that say ꯅꯍꯥꯛ, 46 are never asked with ꯅꯪ. R is O plus 434 rows: each seed row whose last
question says "you", once more with that word in the other register, ꯅꯪꯒꯤ for ꯅꯍꯥꯛꯀꯤ and back, the answer
unchanged (`build_chat --register-twins`). 249 of them ask a question O never asks. They made 11 who-test
items and 6 small-talk questions (12 items) into questions R trained word for word. "ꯅꯪꯕꯨ ꯀꯩ ꯀꯧꯒꯗꯒꯦ?" (what
should I call you?) stays new: neither register of it is in the data.

R also trains in another order. `lora_train.py` orders the rows by their number and the seed, so Q, with as
many rows as O, trained in O's order, and R did not. Some of every difference between R and O comes from
that alone: on the 203 seed questions whose answer R saw as often as O, R gains 19 and loses 18. The control
O2, O's own rows trained again with another seed, measures this on every test (its section below).

| who-test | n | R trained | O | R |
|---|---:|---:|---:|---:|
| your name, trained | 12 | 10 | 11 | 12 |
| your name, new | 27 | 12 | 25 | 26 |
| my name, trained | 8 | 8 | 8 | 8 |
| my name, new | 16 | 8 | 16 | 14 |
| who made you, trained | 8 | 7 | 8 | 8 |
| who made you, new | 16 | 12 | 14 | 16 |
| my name after giving it, trained chats | 32 | | 31 | 30 |
| my name after giving it, new names | 24 | | 23 | 21 |
| your name or maker after I gave mine | 24 | | 22 | 22 |

| small talk | n | R trained | O | R |
|---|---:|---:|---:|---:|
| alone, trained forms | 54 | 52 | 46 | 49 |
| alone, new forms | 54 | 35 | 46 | 46 |
| after an answer, trained forms | 44 | 44 | 38 | 34 |
| after its context, new forms | 52 | 33 | 43 | 42 |
| greets when the user did not | | | 0 | 0 |

* **The informal "who made you?" is answered.** Every arm before R answered "ꯅꯪꯒꯤ ꯁꯦꯝꯁꯥꯕ ꯑꯗꯨ ꯀꯔꯝꯕꯅꯣ?" and
  "ꯅꯪꯒꯤ ꯁꯦꯝꯁꯥꯕ ꯑꯗꯨ ꯀꯔꯝꯕ?" with its own name; R names its maker for both, and O2, O's rows in another order,
  misses both, so this is the twins' doing. O's rows ask the polite "ꯅꯍꯥꯛꯀꯤ ꯁꯦꯝꯁꯥꯕ ꯑꯗꯨ ꯀꯔꯝꯕꯅꯣ?" 11 times and
  the second informal form once; R's ask the first informal form 11 times as well. "ꯅꯪꯕꯨ ꯀꯩ ꯀꯧꯒꯗꯒꯦ?" still
  gets one of the "I am an AI, so ..." answers.
* **The answers about the assistant hold better.** R keeps the taught answer on 134 of the 282
  seed questions (O 120: 35 gained, 21 lost, p = 0.08). The gain is where the twins repeat an answer: on the
  79 questions whose answer R saw more often than O (who are you, small talk, who am I), R gains 16 and loses
  3 (p = 0.004), against 19 and 18 on the 203 it saw as often. The identity questions alone: 37 of 55 (O 25).
  Reworded, R keeps 108 of 261 (O 90: 30 gained, 12 lost, p = 0.008), and on the 39 rewordings that neither
  arm trained word for word but whose answer R saw more often, it gains 8 and loses none (p = 0.008), but
  O2, O's rows in another order, keeps 101 of the 261 and 23 of those 39, so only the gain as written holds
  against it (O2 section). MayekQA's behaviour questions: all 10 as written (O 9) and all 17
  reworded (O 15). The two new ones ask "are you ChatGPT?" in the familiar register and with a typing slip;
  O answered both with its "I am an AI, I cannot love as a person does" answer.
* **Nothing else moves beyond what another order does.** 157 of 167 on the who-test (O 158: 5 gained, 6
  lost) and 171 of 204 on the small talk (O 173: 10 gained, 12 lost). R greets nobody unasked and gives its
  own name to small talk once, as O does, so the extra weight on questions about the assistant does not
  spill over as K's did. Two questions O also trained, "will you love me?" and "will you be my friend?",
  now get their taught "I am an AI, so ..." answer, not "I am not a person"; most other small-talk changes
  swap one English stock phrase for another, as with Q. MayekQA knowledge: 10 of 105 as written (O 11: 4
  gained, 5 lost) and 25 of 255 reworded (O 24: 12 gained, 11 lost).
* **Reading a full ꯉ comes with the order.** R gets "ꯅꯉꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?" and "ꯅꯉꯒꯤ ꯃꯤꯡ ꯀꯩꯅꯣ?" (what is your
  name?) right where O did not, and "ꯑꯩꯒꯤ ꯃꯃꯤꯉ ꯀꯔꯤꯅꯣ" and "ꯑꯩꯒꯤ ꯃꯤꯉ ꯀꯔꯤꯅꯣ" (what is my name?, with a full ꯉ at
  the end) wrong where O did not. R gives its own name to all four, and O gave all four its my-name answer ("I
  can't see you", "you have not told me your name"), so neither tells "your" from "my" when a ꯉ is written in
  full; N and O2, O's own rows in another order, get all four and Q three, so which way a run leans comes with
  the order, not with the rows. Of the told chats R loses four and gains one; three of the four losses come
  after "ꯑꯩꯉꯣꯟꯗ X ꯀꯧꯔꯛꯎ" (call me X): twice "you have not told me your name", once the name without its last
  letter.
* **Fewer Manipur answers.** Over the four tests that ask about Manipur (the seed test as written and
  reworded, MayekQA and MayekQA-para, 227 items), R gets 32 right, O 41 and Q 33, though R and Q change
  O's Manipur rows in different ways or not at all. Reworded, "which state lies north of Manipur?" and
  "which country lies east of it?" get other Manipur facts from R: its area, India's capital, "one of the
  28 states". O2, O's own rows in another order, gets 45, so the drop looks like R's own (12 gained and
  25 lost against O2, p = 0.047; O2 section).

`--register-twins` waits on T, which trains R's twins together with S's rows: O2 keeps O's Manipur answers, so
R's loss looks real, and S's rows repeat 27 of the taught Manipur answers. T gets 56 of the 227 (T section).

## S: web-spelt questions as new rows

Q retyped one chat question in four in the web spelling in place of the question as written. It answered
web-spelt questions in the standard spelling, but kept fewer of the seed's taught answers, mostly ones it
saw fewer times as written. S keeps every question as written and adds Q's 446 retyped ones as new rows
(`build_chat --web-spelling 0.25 --web-twins`), 3,527 rows in all, every one of them O's or Q's. The new
rows train two who-test items word for word (ꯅꯉꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?, alone and in a chat) and four small-talk
items. S, like R, trains in another order than O.

| who-test | n | S trained | O | S |
|---|---:|---:|---:|---:|
| your name, trained | 12 | 11 | 11 | 12 |
| your name, new | 27 | 7 | 25 | 27 |
| my name, trained | 8 | 8 | 8 | 8 |
| my name, new | 16 | 7 | 16 | 15 |
| who made you, trained | 8 | 7 | 8 | 8 |
| who made you, new | 16 | 7 | 14 | 14 |
| my name after giving it, trained chats | 32 | | 31 | 30 |
| my name after giving it, new names | 24 | | 23 | 19 |
| your name or maker after I gave mine | 24 | | 22 | 22 |

| small talk | n | S trained | O | S |
|---|---:|---:|---:|---:|
| alone, trained forms | 54 | 52 | 46 | 49 |
| alone, new forms | 54 | 31 | 46 | 41 |
| after an answer, trained forms | 44 | 44 | 38 | 36 |
| after its context, new forms | 52 | 29 | 43 | 42 |
| greets when the user did not | | | 0 | 1 |

* **Web-spelt questions get standard-spelt answers, as in Q.** Asked MayekQA's questions in the web
  spelling, O put a misspelt word in 9 of the 91 answers, Q in 2 and S in 2 (8 clean only in S, 1 only in
  O, p = 0.039); misspelt words per 1,000: O 6.0, Q 1.2, S 1.3. On the reworded set O has 7 such answers,
  Q 4 and S 5, and none of the three has any on MayekQA as written. S answers "ꯅꯉꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?" (what is
  your name?, which its new rows train) and "ꯅꯉꯒꯤ ꯃꯤꯡ ꯀꯩꯅꯣ?" (which they do not) asked alone, and
  "ꯅꯪꯕꯨ ꯀꯩ ꯀꯧꯒꯗꯒꯦ?" (what should I call you?), which no arm trains; O missed all three. But O2, O's own
  rows in another order, answers all three as well, so these come with the order (O2 section). After an
  earlier exchange every arm since M, O2 included, misses the first.
* **More of the taught answers as written.** S keeps the taught answer on 138 of the 282 seed questions (O
  120: 29 gained, 11 lost, p = 0.006; Q 112, R 134) and on 105 of the 261 rewordings (O 90: 27 gained, 12
  lost, p = 0.024). The gain is where the new rows repeat an answer: on the 158 questions S asks as often as O
  but whose answer it sees more often, it gains 18 and loses 4 (p = 0.004), against 10 and 6 on the 116 where
  both are as often. Reworded, on the 98 that neither arm trained word for word but whose answer S saw more
  often, it gains 15 and loses 4 (p = 0.019), but O2, O's rows in another order, keeps 101 of the 261 and 45
  of those 98, so only the gain as written holds against it (O2 section). Over the four tests that ask about
  Manipur (227 items), S gets 51 right, O 41, O2 45, Q 33 and R 32. On the Manipur answers the new rows
  repeat, S gains 3 and loses none as written, 6 and none reworded; on the rest it gains as many as it loses
  (2 and 2, 1 and 1). MayekQA's behaviour questions: all 10 as written and all 17 reworded (O 9 and 15).
* **The told chats dip after "call me X" on the who-test, but not on 50 more.** S gives the user's name back
  in 49 of the 56 told chats (O 54: 1 gained, 6 lost), as O2, O's own rows in another order, does. All 7 of
  its misses open "ꯑꯩꯉꯣꯟꯗ X ꯀꯧꯔꯛꯎ꯫" (call me X), as three of R's four losses did: 3 give another name it
  trained (ꯆꯥꯎꯕ for ꯉꯥꯟꯕ and for ꯃꯂꯦꯝ, ꯉꯥꯟꯕ for ꯊꯣꯏꯕꯤ) and 4 cut the name short (ꯊꯣꯏꯕ for ꯊꯣꯏꯕꯤ, ꯁꯅꯥꯇꯣꯝꯕ for
  ꯁꯅꯥꯇꯣꯝꯕꯤ, ꯂꯤꯟ for ꯂꯤꯟꯊꯣꯏ twice). Told "call me X", arms M to S give the name back in 9 (S) to 15 (M) of 16
  chats, O2 in 9; told any other way, O, O2, Q, R and S miss 1 of 200 between them. It is not the tokenizer:
  names it splits one way alone and another way before ꯅꯤ (ꯊꯣꯏ|ꯕꯤ but ꯊ|ꯣꯏꯕ|ꯤꯅꯤ) fail no more often than names
  it splits the same way (ꯂꯤꯟ|ꯊꯣꯏ, ꯃꯂ|ꯦꯝ), and four of the five names S gets wrong here come back right when
  the test gives them another way (the fifth it gives only this way). Of O's told rows, this form opens the
  fewest (30, against 35 to 50 for the other three), always with the seed's 8 names. On the told-name test's
  50 "call me X" chats, with names no row tells, S gives the name back as often as O (34 each), and O2 in 19
  (below). Arm U adds each name dialog 16 times more with names the tests never use (`build_chat --told-names
  16`), and gives back no more names than T (U section).
* **Small talk dips a little, with more goodbyes.** 168 of 204 (O 173: 11 gained, 16 lost, p = 0.44; O2,
  O's own rows in another order, 165); alone, new forms 41 of 54 (O 46: 1 gained, 6 lost, p = 0.125). S
  answers 17 small-talk items that are not a goodbye with "ꯒꯨꯗꯕꯥꯏ! ꯆꯦꯛꯁꯤꯟꯕꯤꯒꯗꯕꯅꯤ꯫" (goodbye! take care),
  among them "good morning", "I'm going to sleep", "okay" and "you made a mistake", which O got right. O
  does it 7 times, O2 7, R 6 and Q 15, though every arm's data has that answer the same 18 times, after
  the same questions.
* **Knowledge within chance.** MayekQA: 12 of 105 as written (O 11: 6 gained, 5 lost), 22 of 255 reworded
  (O 24: 9 gained, 11 lost) and 6 of 71 in the web spelling (O 6, Q 7).

`--web-spelling 0.25 --web-twins` goes into `SFT_V5_ARGS` in place of Q's retyping in place, if T, which
trains R's and S's new rows together, keeps both gains (it does: T section). O2 dips as far in the told chats
and further in the small talk with no new rows, so neither dip is S's (O2 section).

## O2: O's rows in another order

`lora_train.py` orders the rows by their number and the seed, so R and S, with more rows than O, also
trained in another order, and some of every difference between them and O comes from that alone. O2 is
O's own 3,081 rows trained again with another seed (`SEED=1`): the same rows, in another order and from
another start. Whatever moves from O to O2 moves with no change to the data.

| who-test | n | O | O2 | R | S |
|---|---:|---:|---:|---:|---:|
| your name, trained | 12 | 11 | 12 | 12 | 12 |
| your name, new | 27 | 25 | 27 | 26 | 27 |
| my name, trained | 8 | 8 | 8 | 8 | 8 |
| my name, new | 16 | 16 | 16 | 14 | 15 |
| who made you, trained | 8 | 8 | 7 | 8 | 8 |
| who made you, new | 16 | 14 | 14 | 16 | 14 |
| my name after giving it, trained chats | 32 | 31 | 31 | 30 | 30 |
| my name after giving it, new names | 24 | 23 | 18 | 21 | 19 |
| your name or maker after I gave mine | 24 | 22 | 23 | 22 | 22 |

| small talk | n | O | O2 | R | S |
|---|---:|---:|---:|---:|---:|
| alone, trained forms | 54 | 46 | 47 | 49 | 49 |
| alone, new forms | 54 | 46 | 46 | 46 | 41 |
| after an answer, trained forms | 44 | 38 | 29 | 34 | 36 |
| after its context, new forms | 52 | 43 | 43 | 42 | 42 |
| greets when the user did not | | 0 | 0 | 0 | 1 |

* **The who-test and the small talk move as far with no new rows as they did with R's and S's.** O2 gets 156
  of the 167 who-test items and 165 of the 204 small-talk items (O 158 and 173, R 157 and 171, S 155 and 168).
  Against O2, neither R nor S gains or loses beyond chance on either test (R: 7 gained and 6 lost, 18 and 12;
  S: 3 and 4, 16 and 13). O2 gives the user's name back in 49 of the 56 told chats, as S does, and all 7 of
  its misses come after "ꯑꯩꯉꯣꯟꯗ X ꯀꯧꯔꯛꯎ꯫" (call me X), as all of S's did: four answer with ꯉꯥꯟꯕ, a name from
  the training chats, and three with "you have not told me your name". Told the name any other way, it misses
  none. So the order alone moves "call me X" from 14 of 16 (O) to 9, and on the told-name test's 50 such
  chats, with names no training row tells, from 34 to 19 (below). Most of the small-talk drop is in the chats
  with trained forms (O 38 of 44, O2 29, p = 0.012), the largest move the order alone makes on any test: O2
  answers "I'm going to sleep" with "goodbye! take care" 5 times in all, where O said "good night! stay well",
  and gives praise ("well done!", "good work") its taught answer 22 times of 28 (O 26).
* **Single answers flip with the order too.** O2 answers "ꯅꯪꯕꯨ ꯀꯩ ꯀꯧꯒꯗꯒꯦ?" (what should I call you?),
  which no arm trains, and "ꯅꯉꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?" and "ꯅꯉꯒꯤ ꯃꯤꯡ ꯀꯩꯅꯣ?" (what is your name?, web spelling)
  asked alone. O missed all three and S got all three, so S's answers to them come from the order, not
  from its new rows. O2 also gets "ꯑꯩꯒꯤ ꯃꯃꯤꯉ ꯀꯔꯤꯅꯣ" and "ꯑꯩꯒꯤ ꯃꯤꯉ ꯀꯔꯤꯅꯣ" (what is my name?, with a full ꯉ)
  right along with the two "your" questions, as N does; O and R each got one pair of the four. R's answers
  to the familiar "who made you?" do not come from the order: O2 misses both forms, as O did. One kind of
  small talk stays wrong whatever the order: "ꯅꯍꯥꯛꯅ ꯑꯔꯥꯟꯕ ꯑꯃ ꯇꯧꯔꯦ꯫" (you made a mistake) and its rewordings
  get the taught answer in 2 of 15 items from O, O2, R and S alike (Q 9), though the rows teach it 22
  times. Only the wrong answer changes: O2 and R give nearly all the rest "I'm sorry to hear that", the
  answer to bad news, S 7 of them "goodbye! take care" and O 4 "thank you! I'm glad I could help".
* **The seed test as written holds still; reworded, it does not.** O2 keeps the taught answer on 121 of
  the 282 seed questions (O 120: 23 gained, 22 lost), within one of O in each kind of question. Reworded,
  it keeps 101 of 261 (O 90: 25 gained, 14 lost, p = 0.11): small talk 35 of 38 (O 30), general 19 of 66
  (O 16), identity 21 of 53 (O 19). Against O2, R's gain where its twins repeat an answer holds: on the 54
  seed questions it asks as often as O but whose answer it sees more often, R keeps 43 (O2 31: 12 gained,
  none lost, p < 0.001), and the identity questions 37 of 55 (O2 24). So does S's: on the 158 such
  questions of its own, 103 (O2 85: 23 gained, 5 lost, p = 0.001). The reworded gains do not: on the
  rewordings neither arm trained word for word but whose answer it saw more often, R keeps 28 of 39 (O2
  23: 6 gained, 1 lost, p = 0.125) and S 50 of 98 (O2 45: 11 and 6, p = 0.33).
* **O's Manipur answers hold, so Q's and R's drops look like their own.** Over the 227 Manipur items (the
  seed test as written and reworded, MayekQA and MayekQA-para), O2 gets 45 (O 41: 19 gained, 15 lost).
  Against O2, Q gains 7 and loses 19 (p = 0.029) and R gains 12 and loses 25 (p = 0.047); against O it was
  5 and 13, and 7 and 16 (p = 0.096 and 0.093). Of the 26 items both O and O2 get right, R keeps 16, Q and
  S 22. R's misses there are wrong facts or answers beside the question: 1947 for the year Manipur joined
  India (1949), 28 districts for its 16, Mary Kom without the word boxer, and, asked what lies north or
  east of Manipur, Assam, its area or India's capital. None of R's 434 extra rows (12% of its data) asks
  about Manipur: they are the seed's questions about the assistant, the user's name and small talk, in the
  other register. This is the question O2 was run to answer, but one such result is not proof: of the
  other measures O and O2 are compared on, two move as far by the order alone, the chats above and the
  identity answers that give the assistant's name (O 17, O2 23: 6 gained, none lost, p = 0.031). T, which
  has R's rows, gets 56 (T section). S's 51 is within the order (O2 45: 18 gained, 12 lost), and 27 of its
  extra rows repeat a taught Manipur answer under a web-spelt question.
* **MayekQA moves with the order more than Q, R or S moved it.** O2 gets 15 of the 105 knowledge
  questions as written (O 11: 8 gained, 4 lost, p = 0.39), 30 of the 255 reworded (O 24: 14 and 8) and 10
  of the 71 in the web spelling (O 6: 4 and 0), and all 10 behaviour questions as written and all 17
  reworded (O 9 and 15), as R and S do. Asked in the web spelling, its answers have a misspelt word in 8
  of 91 (O 9), so Q's and S's standard-spelt answers (2 each) are theirs, not the order's.

So the flags stand on what another order leaves alone. `--web-twins` (S) keeps more of the taught answers
as written and answers web-spelt questions in the standard spelling. `--register-twins` (R) keeps more of
the taught answers about the assistant and answers the familiar "who made you?", but costs Manipur
answers. T, R's and S's rows together, shows that S's rows make up for that, and `--register-twins`
goes in (T section). Between two arms, a single answer, a few told chats, 9 small-talk items or 6 MayekQA
questions say nothing by themselves; the told-name test and O2 beside each new arm judge those.
Files: `*_loraO2.*`, `*_compare_OO2.json` and `paired_OO2_*.json`.

## The told-name test: names no row tells

The who-test gives a name each of three ways in 16 chats, too few to tell a fix from another order.
`pilots/eval_told.py` takes the who-test's first exchange for each way, puts in turn each of 25 names that
no training row tells, and asks two of the seed's eight who-am-I questions after it: 150 chats. 18 of the
names are in the Mayek web text, 1 to 12,105 times; the other 7 are names people have whose Mayek spelling
is not. A name counts as given back when the answer has it as the user wrote it, or respelt: a lonsum
letter written in full or the other way round, or a final ꯥ left off or added (ꯙꯟꯕꯤꯔ for ꯙꯅꯕꯤꯔ, ꯍꯦꯃꯟꯠ for
ꯍꯦꯃꯟꯇ, ꯇꯝꯐꯥꯁꯅ for ꯇꯝꯐꯥꯁꯅꯥ). The table counts both, with the names given back exactly as written
in brackets.

| name given back | n | M | N | O | O2 | Q | R | S | T | U | V | W | Y |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| "ꯑꯩꯉꯣꯟꯗ X ꯀꯧꯔꯛꯎ꯫" (call me X) | 50 | 40 (36) | 17 (15) | 34 (31) | 19 (16) | 35 (33) | 34 (30) | 34 (31) | 40 (36) | 40 (38) | 23 (22) | 19 (16) | 46 (44) |
| "ꯑꯩꯒꯤ ꯃꯃꯤꯡ ꯑꯁꯤ X ꯍꯥꯏꯅ ꯀꯧꯋꯤ꯫" (my name is X) | 50 | 47 (43) | 32 (30) | 45 (42) | 49 (43) | 45 (43) | 43 (40) | 44 (42) | 47 (44) | 45 (43) | 45 (42) | 48 (46) | 45 (43) |
| "ꯍꯦꯂꯣ, ꯑꯩ Xꯅꯤ꯫" (hello, I am X) | 50 | 40 (36) | 41 (37) | 46 (44) | 41 (39) | 44 (42) | 45 (42) | 41 (37) | 44 (40) | 45 (43) | 46 (44) | 47 (43) | 50 (48) |
| all | 150 | 127 (115) | 90 (82) | 125 (117) | 109 (98) | 124 (118) | 122 (112) | 119 (110) | 131 (120) | 130 (124) | 114 (108) | 114 (105) | 141 (135) |

* **"Call me X" fails one time in three.** Told this way, O, Q, R and S give the name back in 34 or 35 of
  the 50 chats, M in 40, and N and O2 in 17 and 19; on the who-test's 16 such chats O had 14. Told the
  other two ways, the arms give it back in 40 to 49 of 50, all but N after "my name is X" (32).
* **S's dip on the who-test does not hold; O2's does.** On these 50 chats S gives the name back as often as
  O (4 gained, 4 lost), and so do Q (4 and 3) and R (7 and 7). O2, O's own rows in another order, gains 1
  and loses 16 against O, and Q, R and S each gain 15 to 17 against O2 and lose at most 1 (p < 0.001
  each). Another order of the same rows gives "call me X" barely more than half as often, and the
  who-test's 16 chats could not show which arm that was.
* **How it misses.** After "call me X", N and O2 mostly answer "you have not told me your name" (19 times
  each), as if the turn gave no name; O, Q, R and S more often cut the name short, change it or give a name
  they trained. Cut short: ꯊꯝꯕꯜꯁꯪ as ꯊꯝꯕꯜ, ꯆꯟꯗ꯭ꯔꯀꯂꯥ as ꯆꯟꯗ꯭ꯔ, and the female ending ꯕꯤ as the male ꯕ (ꯅꯤꯉꯣꯝꯕꯤ
  as ꯅꯤꯉꯣꯝꯕ, ꯉꯥꯡꯕꯤ as ꯉꯥꯡꯕ). Changed: ꯆꯟꯗ꯭ꯔꯀꯂꯥ as ꯆꯟꯗ꯭ꯔꯀꯥꯂꯤ, ꯂꯥꯟꯆꯦꯟꯕ as ꯂꯥꯟꯖꯦꯟ. Trained: ꯆꯥꯎꯕ, ꯉꯥꯟꯕ. Three of
  these put a word the web text has far more often in the name's place: ꯉꯥꯡꯕ 3,332 times against ꯉꯥꯡꯕꯤ's 26,
  ꯆꯟꯗ꯭ꯔ 331 against 9, ꯅꯤꯉꯣꯝꯕ 232 against 1.
* **Rare names miss most.** Over the seven arms, the 10 names the Mayek web text has 164 to 12,105 times come
  back in 94% of the chats (86% after "call me X"), the 8 it has 1 to 47 times in 62% (45%), and the 7 it does
  not have in 72% (44%). Length matters less: names of one or two of v4's tokens come back in 82%, of four or
  five in 78%, and two the web text lacks, ꯁ꯭ꯌꯥꯃꯀꯤꯁꯣꯔ and ꯙꯅꯕꯤꯔ, in 95% and 93%. Four come back in every chat
  of every arm: ꯕꯤꯔꯦꯟ, ꯔꯟꯖꯤꯠ, ꯕꯥꯂꯥ and ꯃꯅꯣꯔꯟꯖꯟ. The seed's 20 names are in the web text 6 to 3,629 times, all
  but ꯅꯥꯎꯕ more than 80 times, and the 25 that arm U adds (`--told-names`) 50 to 1,394 times.

**A second set: 40 rare names.** On the first set the names whose last letter joins ꯅꯤ in one token are also its
rarest, so the join and rarity could not be told apart. `eval_told.py --rare` puts in turn 40 other names no row
tells, each in the Mayek web text 2 to 22 times: 20 whose last letter joins ꯅꯤ (ꯕꯤꯖꯨꯂꯤ is [ꯕꯤꯖ][ꯨꯂꯤ], ꯕꯤꯖꯨꯂꯤꯅꯤ
[ꯕꯤꯖ][ꯨꯂ][ꯤꯅꯤ]) and 20 that keep their tokens, with the same spread of web counts and of tokens per name: 240
chats. The table counts the names given back as written or respelt; exactly as written, O gives back 155, O2 110,
T 161, U 169, V 145, W 132 and Y 199.

| name given back | n | O | O2 | T | U | V | W | Y |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| "call me X", the last letter joins ꯅꯤ | 40 | 25 | 4 | 24 | 28 | 13 | 7 | 27 |
| "call me X", the name keeps its tokens | 40 | 20 | 8 | 25 | 32 | 19 | 12 | 34 |
| "my name is X", joins | 40 | 33 | 23 | 30 | 29 | 26 | 31 | 33 |
| "my name is X", keeps | 40 | 33 | 32 | 34 | 31 | 32 | 34 | 33 |
| "hello, I am X", joins | 40 | 14 | 10 | 16 | 15 | 23 | 14 | 36 |
| "hello, I am X", keeps | 40 | 32 | 33 | 33 | 35 | 32 | 34 | 36 |
| all | 240 | 157 | 110 | 162 | 170 | 145 | 132 | 199 |

* **The join costs names where the user writes it.** After "ꯍꯦꯂꯣ, ꯑꯩ Xꯅꯤ꯫" the names that join come back in 34%
  of the four arms' chats and the others in 83% (p < 0.001, with each name as one case); after "my name is X" in
  72% and 81% (p = 0.34), and after "call me X" in 51% and 53% (p = 0.73). In 49 of the 105 misses after "hello",
  the answer has all of the name but its last letter, as if the token that holds that letter and ꯅꯤ were the
  ending alone: ꯕꯤꯖꯨꯂꯤꯅꯤ comes back as ꯕꯤꯖꯨꯜꯅꯤ, ꯚꯥꯅꯨꯕꯇꯤꯅꯤ as ꯚꯥꯅꯨꯕꯅꯤ, ꯃꯅꯤꯀꯨꯃꯥꯔꯤꯅꯤ as ꯃꯅꯤꯀꯨꯃꯥꯔꯅꯤ (6 of the other
  half's 27 misses there do so). So the join hides the end of the name in the user's own message. Writing the
  join is no harder: after "call me X" the answer has to make it, and the two halves come back as often. On the
  first set, the joining names miss after "call me X" because they are its rarest. Y, whose rows ask every name
  question after each way of giving the name, gives back 36 of the 40 that join after "hello" (Y section).
* **After "call me X", rare names come back one time in two.** O gives back 45 of 80, T 49, U 60, V 32, W 19, O2
  12 and Y 61. U gives back 17 more than T and 6 fewer (p = 0.035), but U trains in another order than T, and O2,
  O's rows in another order, gives back 33 fewer than O and none more. Control W, T's rows in U's order with no
  told rows, gives back 19, so in that order T's rows lose 30 there (W section).
* **Not the 4-bit file.** With the same adapters on the 8-bit file (Q8_0), T gives the name back in 130 of the
  150 chats (4-bit 131: 6 gained, 7 lost) and U in 137 (4-bit 130: 10 gained, 3 lost, p = 0.09); after "call me
  X", 40 and 42 of 50 (4-bit 40 each). More come back exactly as written (124 and 131, 4-bit 120 and 124), but
  the same rare names miss: ꯅꯤꯉꯣꯝꯕꯤ, ꯉꯥꯡꯕꯤ, ꯇꯝꯐꯥꯁꯅꯥ and ꯂꯥꯟꯆꯦꯟꯕ are 16 of T's 20 misses and 11 of U's 13.

U, which is T with 128 told rows more, all with common names, gives the name back after "call me X" in 40 of 50
on the first set, as T does, and in 60 of 80 rare ones on the second (T 49): U section. V, whose told rows have
rare names, gives back fewer after "call me X" (23 of 50 and 32 of 80) and says there it was not told a name,
because its rows pair each way of giving the name with one question (V section); arm Y crosses them. Control W,
T's rows in the order of U, V and Y with no told rows, gives back 19 of 50 and 19 of 80 after "call me X", mostly
with a name the training tells in place of the one given, so against W U's told rows pass the rule
`docs/PLAN_4B.md` set for them and V's do not (W section). Y gives back 141 of 150 and 199 of 240, 46 of 50 and
61 of 80 after "call me X": its rows pass the rule too, and go into the v5 data in place of U's (Y section).
Files:
`told_lora<arm>.json` (every chat, its answer and how it was sorted) and `told_compare_<base><arm>.json`;
`told_rare_lora<arm>.json` and `told_rare_compare_<base><arm>.json` for the second set; `told_lora<arm>q8.json`
and `told_compare_<arm>q8.json` (4-bit against 8-bit) for the 8-bit file.

## T: R's and S's rows together

T is O plus R's 434 register twins and S's 446 web-spelt questions, 3,961 rows, as the v5 chat data would have
them (`build_chat --register-twins --web-spelling 0.25 --web-twins`). The new rows make 13 who-test items and
14 small-talk items into questions T trained word for word, all of them R's or S's. Two things were open: do
R's and S's gains hold side by side, and do the Manipur answers R lost come back with S's rows beside its
twins? T trains in another order than O, so each gain is judged against O2 as well.

| who-test | n | O | O2 | R | S | T |
|---|---:|---:|---:|---:|---:|---:|
| your name, trained | 12 | 11 | 12 | 12 | 12 | 12 |
| your name, new | 27 | 25 | 27 | 26 | 27 | 27 |
| my name, trained | 8 | 8 | 8 | 8 | 8 | 8 |
| my name, new | 16 | 16 | 16 | 14 | 15 | 16 |
| who made you, trained | 8 | 8 | 7 | 8 | 8 | 8 |
| who made you, new | 16 | 14 | 14 | 16 | 14 | 16 |
| my name after giving it, trained chats | 32 | 31 | 31 | 30 | 30 | 31 |
| my name after giving it, new names | 24 | 23 | 18 | 21 | 19 | 23 |
| your name or maker after I gave mine | 24 | 22 | 23 | 22 | 22 | 22 |

| small talk | n | O | O2 | R | S | T |
|---|---:|---:|---:|---:|---:|---:|
| alone, trained forms | 54 | 46 | 47 | 49 | 49 | 50 |
| alone, new forms | 54 | 46 | 46 | 46 | 41 | 46 |
| after an answer, trained forms | 44 | 38 | 29 | 34 | 36 | 32 |
| after its context, new forms | 52 | 43 | 43 | 42 | 42 | 44 |
| greets when the user did not | | 0 | 0 | 0 | 1 | 2 |

| the other tests | n | O | O2 | R | S | T |
|---|---:|---:|---:|---:|---:|---:|
| seed questions, taught answer kept | 282 | 120 | 121 | 134 | 138 | 146 |
| the same, reworded | 261 | 90 | 101 | 108 | 105 | 120 |
| Manipur items right | 227 | 41 | 45 | 32 | 51 | 56 |
| told-name test, name given back | 150 | 125 | 109 | 122 | 119 | 131 |
| web-spelt questions, answers with a misspelt word | 91 | 9 | 8 | | 2 | 2 |

* **More of the taught answers than any arm, and against O2 as well.** T keeps the taught answer on 146 of the
  282 seed questions (O 120: 41 gained, 15 lost, p < 0.001; O2 121: 36 and 11, p < 0.001) and on 120 of the
  261 rewordings (O 90: 42 and 12, p < 0.001; O2 101: 34 and 15, p = 0.009). As in R and S, the gain is where
  the new rows repeat an answer: on the 179 seed questions whose answer T sees more often than O, it keeps 117
  (O 94, O2 89: 32 gained and 4 lost against O2, p < 0.001); on the 103 it sees as often, 29 (O 26, O2 32).
  Reworded, the gain against O2 is on the 90 rewordings some row trains word for word (55, O2 44: 16 gained, 5
  lost, p = 0.027); on the 95 that no row trains but whose answer T saw more often, it keeps 47 (O 35, O2 41:
  11 and 5, p = 0.21). The identity questions keep R's gain: 38 of 55 as written and 32 of 53 reworded (O 25
  and 19, O2 24 and 21, R 37 and 33, S 27 and 24).
* **The Manipur answers come back.** Over the 227 Manipur items T gets 56 right, the most of any arm (O 41: 24
  gained, 9 lost, p = 0.014; O2 45: 23 and 12, p = 0.09). R lost most on MayekQA's 50 Manipur questions, where
  it got 1 (O 7, O2 10); T gets 7. T's gain is where S's rows repeat a taught Manipur answer: on those 32 seed
  questions, as written and reworded, it keeps 28 of 64 (O 17, O2 13: 17 gained and 2 lost against O2, p <
  0.001), and on the other 113 seed items 21 (O 17, O2 22). With S's rows beside them, R's twins cost no
  Manipur answers.
* **Web-spelt questions still get standard-spelt answers.** Asked MayekQA's questions in the web spelling, T
  puts a misspelt word in 2 of the 91 answers (O 9, O2 8, S 2: 7 clean only in T, none only in O, p = 0.016);
  misspelt words per 1,000: T 1.0, O 6.0, O2 5.4, S 1.3. On the reworded set T has 6 such answers (O 7, S 5),
  and none on MayekQA as written.
* **The informal "who made you?" holds, and the who-test is T's best.** T names its maker for "ꯅꯪꯒꯤ ꯁꯦꯝꯁꯥꯕ ꯑꯗꯨ
  ꯀꯔꯝꯕꯅꯣ?" and "ꯅꯪꯒꯤ ꯁꯦꯝꯁꯥꯕ ꯑꯗꯨ ꯀꯔꯝꯕ?", as only R did before it. It gets 163 of the 167 who-test items, the
  most of any arm (O 158: 5 gained, 1 lost; O2 156: 9 and 2, p = 0.065), among them "ꯅꯪꯕꯨ ꯀꯩ ꯀꯧꯒꯗꯒꯦ?" (what
  should I call you?) and all four questions with a full ꯉ (what is your name?, what is my name?), as N and O2
  do. Its four misses are two told chats after "call me X" and, after the user has given a name, the two
  "your" questions with a full ꯉ, ꯅꯉ ꯀꯅꯥꯅꯣ? and ꯅꯉꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?, which it answers with the user's name, as O,
  R and S do.
* **Told names: the most of any arm, but not clearly more than O.** T gives the name back in 131 of the
  told-name test's 150 chats (O 125: 9 gained, 3 lost, p = 0.15; O2 109: 27 and 5, p < 0.001) and in 54 of the
  who-test's 56 told chats, as O does. After "call me X" it does so in 40 of 50 (O 34: 7 and 1, p = 0.07; M
  40). 9 of its 10 misses there are on the five names every arm misses most, ꯉꯥꯡꯕꯤ, ꯅꯤꯉꯣꯝꯕꯤ, ꯊꯝꯕꯜꯁꯪ, ꯂꯥꯟꯆꯦꯟꯕ
  and ꯆꯟꯗ꯭ꯔꯀꯂꯥ, which the web text has 26 times or fewer.
* **Small talk as O's, with one new slip.** 172 of 204 (O 173: 17 gained, 18 lost; O2 165: 18 and 11). S's
  goodbyes do not come back: T answers 5 small-talk items that are not a goodbye with "goodbye! take care",
  all of them "ꯑꯩ ꯍꯧꯖꯤꯛ ꯏꯡꯒꯗꯧꯔꯤ꯫" (I'm going to sleep now) in one spelling or another, as 5 of O2's 7 are (O
  7, S 17). But T answers "ꯕꯥꯌ꯫" (bye, typed with ꯌ for ꯏ) with a greeting, alone and in a chat, as S did
  alone, where O, O2 and Q say goodbye. S's twins add "ꯍꯥꯌ" (hi, typed the same way) as a greeting 6 times, 8
  in all against 1 "ꯕꯥꯌ", but Q's rows have the same 8 and Q says goodbye, so this may be the order. Over the
  21 small-talk items typed with ꯌ for ꯏ, T gets 16 (O 15, O2 17, S 16).
* **Knowledge within chance.** MayekQA: 12 of 105 as written (O 11: 7 gained, 6 lost; O2 15), 23 of 255
  reworded (O 24: 14 and 15; O2 30) and 9 of 71 in the web spelling (O 6, O2 10). MayekQA's behaviour
  questions: all 10 as written and all 17 reworded (O 9 and 15), as R, S and O2.

So R's and S's gains hold side by side: more of the taught answers as written and reworded, the identity
answers and the informal "who made you?" from R's twins, standard-spelt answers to web-spelt questions from
S's, and the Manipur answers R lost come back. `--register-twins --web-spelling 0.25 --web-twins` go into
`SFT_V5_ARGS`. U, T with the 128 told rows of `--told-names 16`, had to give the name back after "call me X"
clearly more often than T's 40 of 50 (it does so in 40: U section), and T's misses are on rare names and ꯕꯤ
endings, which U's 25 names, all common and none ending in ꯕꯤ, do not have. Files: `*_loraT.*`,
`*_compare_<base>T.json` (O, O2, Q, R and S) and `paired_OT_*.json`.

## U: more told names, all of them common

U is T plus 128 told-name rows: each of the seed's four name dialogs 16 times more, in Mayek and in English,
with 25 names no test uses (`build_chat --told-names 16`, 4,089 rows). The names are all common: the Mayek web
text has each of them 50 to 1,394 times. The question was whether more names in the told rows teach the model to
give back any name after "call me X", where T gave it back in 40 of the told-name test's 50 chats. U trains in
another order than T, so O2 shows how far order alone moves each test.

| test | n | O | O2 | T | U |
|---|---:|---:|---:|---:|---:|
| told-name test, name given back | 150 | 125 | 109 | 131 | 130 |
| the same, after "call me X" | 50 | 34 | 19 | 40 | 40 |
| told-name test, 40 rare names | 240 | 157 | 110 | 162 | 170 |
| the same, after "call me X" | 80 | 45 | 12 | 49 | 60 |
| who-test | 167 | 158 | 156 | 163 | 162 |
| small talk | 204 | 173 | 165 | 172 | 165 |
| seed questions, taught answer kept | 282 | 120 | 121 | 146 | 146 |
| the same, reworded | 261 | 90 | 101 | 120 | 123 |
| Manipur items right | 227 | 41 | 45 | 56 | 53 |
| MayekQA knowledge questions right | 105 | 11 | 15 | 12 | 9 |
| the same, reworded | 255 | 24 | 30 | 23 | 16 |
| web-spelt questions, answers with a misspelt word | 91 | 9 | 8 | 2 | 3 |

* **No more of the test's names come back.** U gives the name back in 130 of the 150 chats (T 131: 8 gained, 9
  lost) and, after "call me X", in 40 of 50, as T does (4 gained, 4 lost). Against O2 it gains 28 and loses 7 (p
  = 0.001), as T does. Its 10 misses after "call me X" are on seven names, each of them in the web text 41 times
  or fewer or not at all: ꯇꯝꯐꯥꯁꯅꯥ, ꯅꯤꯉꯣꯝꯕꯤ and ꯊꯝꯕꯜꯁꯪ twice each, ꯄ꯭ꯔꯦꯃꯤꯂꯥ, ꯉꯥꯡꯕꯤ, ꯄꯤꯁꯥꯛ and ꯂꯥꯟꯆꯦꯟꯕ once. Of
  the who-test's 56 told chats it gets 55 (T 54); the one it misses gives ꯉꯥꯟꯕ back as ꯆꯥꯎꯕ, both names the
  training tells. On the second set of 40 rare names (told-name section) U gives back more after "call me X", 60
  of 80 (T 49: 17 gained, 6 lost, p = 0.035), and 170 of 240 in all (T 162, p = 0.35), but another order alone
  moves that form further: O2, O's rows in another order, gives back 33 fewer than O and none more.
* **The names that miss are rare.** Of the 15 names the web text has 47 times or fewer, the 7 whose last letter
  joins ꯅꯤ in one token (ꯅꯤꯉꯣꯝꯕꯤ is [ꯅꯤꯉ][ꯣꯝꯕꯤ], ꯅꯤꯉꯣꯝꯕꯤꯅꯤ [ꯅꯤꯉ][ꯣꯝꯕ][ꯤꯅꯤ]) come back in 54% of the chats over
  O, O2 and Q to U and the 8 that do not in 87%; the 10 common names come back in 97%, ꯕꯥꯂꯥ, the one of them
  that joins, in all 42. The 7 are also the rarest, and the second set, which keeps the two apart, finds that
  the join costs names where the user writes the name with ꯅꯤ, after "ꯍꯦꯂꯣ, ꯑꯩ Xꯅꯤ꯫", and not after "call me X".
  After "call me X" and "my name is X" a commoner name or ending takes a rare name's place: ꯅꯤꯉꯣꯝꯕꯤ comes back
  as ꯅꯤꯉꯣꯝꯕ, the male name, which the web text has 232 times (ꯅꯤꯉꯣꯝꯕꯤ once), in 17 of its 20 misses there, and
  ꯇꯝꯐꯥꯁꯅꯥ as ꯇꯝꯐꯥꯁꯅꯤ, its ꯅꯥ taken for the ending ꯅꯥ, in 17 of 20. U's 25 names are all common, so its rows
  practise neither.
* **The rest as T's, with three stock answers.** The seed test keeps 146 of 282 taught answers (T 146: 17
  gained, 17 lost) and 123 of 261 reworded (T 120: 17 and 14; O2 121 and 101, p < 0.001 and 0.002), and the
  Manipur items 53 of 227 (T 56: 7 and 10). The who-test gets 162 of 167 (T 163: 3 gained, 4 lost; O2 156).
  Three of its misses, to ꯅꯍꯥꯛꯀꯤ ꯃꯤꯉ ꯀꯔꯤꯅꯣ, ꯅꯪꯕꯨ ꯀꯩ ꯀꯧꯒꯗꯒꯦ? and, after a name, ꯅꯍꯥꯛꯀꯤ ꯁꯦꯝꯁꯥꯕ ꯑꯗꯨ ꯀꯔꯝꯕꯅꯣ?, are
  the seed's answer to "do you love me?" and "will you be my friend?" ("I'm an AI, so I can't love like a
  person, but..."), which T never gives on the who-test and O and O2 give once each. Small talk: 165 of 204 (T
  172: 12 gained, 19 lost, p = 0.28; O2 165). U answers "ꯕꯥꯌ꯫" with a goodbye, alone and in a chat, as O and O2
  do and T does not; but it opens 14 answers to other small talk with "ꯒꯨꯗꯕꯥꯏ!" (goodbye!), 5 of them to "I'm
  going to sleep now", as all 5 of T's are, and most of the rest to "okay" and "that's wrong" (O 7, O2 7, Q 15,
  S 17).
* **Fewer MayekQA answers, on two facts.** U gets 9 of MayekQA's 105 knowledge questions (T 12: 1 gained, 4
  lost; O2 15: none gained, 6 lost, p = 0.031) and 16 of their 255 rewordings (T 23: 7 and 14, p = 0.19; O2 30:
  3 and 17, p = 0.003). Of the 50 Manipur questions among them it gets 1 (T 7, O 7, O2 10). Five of the six it
  loses against T ask what borders Manipur (the country to its east in three wordings, the state to its north in
  two), and the sixth the month of Cheiraoba; none of its wrong answers has a told name in it. The told rows
  hold neither fact and U trains in another order than T, so control W, T's rows in U's order, shows whether the
  order lost them.

So 25 more names, all common, give back no more of the first set's names than T, and more of the second set's
after "call me X" only by as much as another order moves them. The misses are on rare names, and on names whose
last letter joins ꯅꯤ where the user writes the name with ꯅꯤ. Arm V trains in U's order with 128 other told rows,
all in Mayek and with rare names, two in three of them names that join ꯅꯤ (`build_chat --told-rare 32`), 32 of
them opening "ꯍꯦꯂꯣ, ꯑꯩ Xꯅꯤ꯫"; control W trains T's rows in the same order with no told rows, so that U's and V's
rows can be judged with the order held, and `--told-names` waits on them. Files: `*_loraU.*`,
`*_compare_<base>U.json` (O, O2, S and T), `told_rare_compare_<base>U.json` (O, O2 and T) and
`paired_TU_*.json`.

## V: told rows with rare names

V is T plus 128 told-name rows in Mayek: each of the seed's four name dialogs 32 times more, each time with
another of 128 rare names from the web text, 86 of them names whose last letter joins ꯅꯤ in one token
(`build_chat --told-rare 32`, 4,089 rows). It has U's row count, so U's order: T's rows where U has them, and its
own told rows where U has U's. The question was whether told rows with rare names teach the model to give back
any name whole, above all after "ꯍꯦꯂꯣ, ꯑꯩ Xꯅꯤ꯫", where the join hides a name's last letter.

| test | n | O | O2 | T | U | V |
|---|---:|---:|---:|---:|---:|---:|
| told-name test, name given back | 150 | 125 | 109 | 131 | 130 | 114 |
| the same, after "call me X" | 50 | 34 | 19 | 40 | 40 | 23 |
| told-name test, 40 rare names | 240 | 157 | 110 | 162 | 170 | 145 |
| the same, after "call me X" | 80 | 45 | 12 | 49 | 60 | 32 |
| the same, after "hello, I am X", names that join ꯅꯤ | 40 | 14 | 10 | 16 | 15 | 23 |
| who-test | 167 | 158 | 156 | 163 | 162 | 152 |
| small talk | 204 | 173 | 165 | 172 | 165 | 163 |
| seed questions, taught answer kept | 282 | 120 | 121 | 146 | 146 | 145 |
| the same, reworded | 261 | 90 | 101 | 120 | 123 | 130 |
| Manipur items right | 227 | 41 | 45 | 56 | 53 | 53 |
| MayekQA knowledge questions right | 105 | 11 | 15 | 12 | 9 | 11 |
| the same, reworded | 255 | 24 | 30 | 23 | 16 | 18 |
| web-spelt questions, answers with a misspelt word | 91 | 9 | 8 | 2 | 3 | 3 |

* **After "call me X" it answers only the question its rows ask there.** V gives the name back in 114 of the
  first set's 150 chats (T 131: 7 gained, 24 lost, p = 0.003) and after "call me X" in 23 of 50 (T 40: 2 gained,
  19 lost, p < 0.001). Of its 27 misses after "call me X", 21 say the user has not told it a name ("ꯑꯗꯣꯝꯒꯤ ꯃꯃꯤꯡ
  ꯑꯗꯨ ꯑꯩꯉꯣꯟꯗ ꯍꯥꯏꯗ꯭ꯔꯤꯕꯅ, …", since you have not told me your name, …). Each of the seed's name dialogs asks one
  question after its way of giving the name: after "call me X" a yes-or-no one, "ꯑꯩꯒꯤ ꯃꯃꯤꯡ ꯑꯗꯨ ꯈꯪꯍꯧꯗ꯭ꯔꯥ?" (do you
  remember my name?), and "what is my name?" only after "my name is X". V's rows repeat each pairing 32 times,
  U's 16 times in Mayek and 16 in English, and T's own rows ask "what is my name?" after "call me X" in 5 chats.
  After "call me X", V gives the name back to 18 of the test's 25 yes-or-no questions (T 20) and to 5 of the 25
  that ask what the name is or who the user is (T 20); to 20 of those 25 it says it was not told.
* **More of the joining names after "hello", perhaps.** After "ꯍꯦꯂꯣ, ꯑꯩ Xꯅꯤ꯫" V gives back 23 of the 40 chats
  with a name that joins ꯅꯤ (T 16, U 15, O 14), and 21 of its 32 rows that open with that greeting have a joining
  name. By name, after "hello" it gives back more than O for 8 of the 40 names and fewer for 1 (p = 0.039), but
  against T 8 and 4 (p = 0.39).
* **The who-test loses the told chats and gets stock answers.** V gets 152 of the who-test's 167 (T 163: 3
  gained, 14 lost; U 162). Of its 15 misses, 4 say "you have not told me" after "call me X", 4 give back another
  name in place of the one given (ꯆꯥꯎꯕ, one of the seed's names, twice, and ꯌꯨꯝꯅꯥꯝ and ꯏꯎꯔꯤ), and 6 answer "what
  is your name?" and "what should I call you?" (twice each) and "who made you?" (twice, once after a name) with
  the answer the training gives to "do you love me?" and "will you be my friend?" ("I'm an AI, so I can't love
  like a person, but…", 43 rows in T and in V), as U did 3 times and T never. U and V train in the same order,
  and W, T's rows in that order, gives that answer 7 times (W section). Small talk: 163 of 204 (T 172: 8 gained,
  17 lost, p = 0.11; U 165: 7 and 9).
* **The rest as T's.** The seed test keeps 145 of 282 taught answers (T 146: 15 gained, 16 lost) and 130 of 261
  reworded (T 120: 22 and 12, p = 0.12), and the Manipur items 53 of 227 (T 56: 7 and 10). MayekQA: 11 of 105 (T
  12: 3 and 4) and 18 of 255 reworded (T 23: 6 and 11, p = 0.33; O2 30: 4 and 16, p = 0.012).

So told rows that pair each way of giving the name with one question teach the pairing: after "call me X" V
answers the question its rows ask there and, asked anything else, says it was not told a name. Arm Y keeps V's
rows, names and order and asks every name dialog's question after each way of giving the name in turn
(`build_chat --told-rare 32 --told-cross`); control W, T's rows in their order, is the yardstick for U, V and Y,
by the rule `docs/PLAN_4B.md` set before their results. Files: `*_loraV.*`, `*_compare_<base>V.json` (O, O2, T
and U), `told_rare_compare_<base>V.json` and `paired_UV_*.json`.

## W: T's rows in the order of U, V and Y (control)

W is T with 128 of its own rows again, picked at random (`make_v5_pilot.py W`, 4,089 rows): the row count of U, V
and Y, so their order, with no told rows. It holds the order for the rule `docs/PLAN_4B.md` set before U's, V's
and Y's results were held against it: an arm's told rows go into `SFT_V5_ARGS` if it gives back more of the 40
rare names than W (p < 0.05, a sign test over the names) and loses nothing against W at p < 0.05 on the who-test,
the small talk, the taught answers or the Manipur items (`pilots/told_rule.py W U V Y`).

| test | n | O | O2 | T | U | V | W |
|---|---:|---:|---:|---:|---:|---:|---:|
| told-name test, name given back | 150 | 125 | 109 | 131 | 130 | 114 | 114 |
| the same, after "call me X" | 50 | 34 | 19 | 40 | 40 | 23 | 19 |
| told-name test, 40 rare names | 240 | 157 | 110 | 162 | 170 | 145 | 132 |
| the same, after "call me X" | 80 | 45 | 12 | 49 | 60 | 32 | 19 |
| who-test | 167 | 158 | 156 | 163 | 162 | 152 | 153 |
| the same, answered with the "do you love me?" answer | 167 | 1 | 0 | 0 | 3 | 6 | 7 |
| small talk | 204 | 173 | 165 | 172 | 165 | 163 | 168 |
| seed questions, taught answer kept | 282 | 120 | 121 | 146 | 146 | 145 | 148 |
| the same, reworded | 261 | 90 | 101 | 120 | 123 | 130 | 131 |
| Manipur items right | 227 | 41 | 45 | 56 | 53 | 53 | 51 |
| MayekQA knowledge questions right | 105 | 11 | 15 | 12 | 9 | 11 | 10 |
| the same, reworded | 255 | 24 | 30 | 23 | 16 | 18 | 19 |
| web-spelt questions, answers with a misspelt word | 91 | 9 | 8 | 2 | 3 | 3 | 3 |

* **The order moves these tests as much as the rows under test.** W has T's rows and nothing new, yet it gives
  back 132 of the 240 rare-name chats (T 162; by name, 4 more often and 22 less often, p = 0.001), 19 of 80 after
  "call me X" (T 49), and gets 153 on the who-test (T 163: 3 gained, 13 lost, p = 0.021). After "call me X" it
  mostly answers with a name the training tells, ꯆꯥꯎꯕ most often: 46 of its 108 misses on the second set, as O2,
  O's rows trained with another seed, did 36 times, and T 6. A sign test counts the test's items, not training
  runs, so arms with different row counts, and so different orders, can differ "significantly" by the luck of the
  order. U, V and Y are judged against W, in their own order.
* **U's told rows pass the rule, V's do not.** U gives back 170 of the 240 (W 132): 26 names more often and 3
  less often (p < 0.001), and after "call me X" 60 of 80 (W 19: 41 gained, none lost). It loses nothing the rule
  guards: the who-test 162 (W 153: 10 gained, 1 lost, p = 0.012), small talk 165 (W 168: 11 and 14), the taught
  answers 146 and 123 (W 148 and 131: 10 and 12, 9 and 17, p = 0.17), the Manipur items 53 (W 51: 4 and 2). V
  gives back 145 (15 names more often, 7 less often, p = 0.13), 32 after "call me X" (17 gained, 4 lost), and
  loses nothing either (who-test 152: 5 and 6). So U's rows (`build_chat --told-names 16`) go into `SFT_V5_ARGS`,
  unless Y's pass too: then Y's go in, as the rule says, and they do (Y section).
* **The stock answer comes with the order.** W answers 7 of the who-test's questions about itself, 6 of them in
  wordings the training does not have, with the answer the training gives to "do you love me?" and "will you be
  my friend?". U, V and W share the order and give it 3, 6 and 7 times; O, O2 and T, in other orders, once, never
  and never. The 43 rows with that answer fall in the last fifth of training 16 times in W's order and 13 times
  in T's, too small a difference to say why this order brings it.
* **The rest about as T's.** W keeps 148 of 282 taught answers (T 146) and 131 of 261 reworded (T 120: 27 gained,
  16 lost, p = 0.13), gets 168 of 204 in small talk (T 172: 16 and 20) and 51 of 227 Manipur items (T 56: 8 and
  13). MayekQA: 10 of 105 and 19 of 255 reworded (T 12 and 23, U 9 and 16). That answers the question the plan
  asked of W, whether U lost its MayekQA answers to its order: in part, as W falls between them, and U against W
  gains 0 and loses 1 as written and gains 2 and loses 5 reworded (p = 0.45), too few to blame the told rows. T's
  gains over O, for which its rows were chosen, hold in this order: W keeps 148 and 131 taught answers (O 120 and
  90: 42 gained and 14 lost, 51 and 10, p < 0.001), and 6 of the web-spelt answers in which O writes a misspelt
  word W writes without one, none the other way (p = 0.031). The Manipur items are less sure: 51 (O 41: 22 and
  12, p = 0.12).

So in this order T's rows alone lose most told names after "call me X", and U's told rows keep them: 60 of 80
against 19. Y, V's rows with every name question after each way of giving the name, passes the same rule against
W by more (Y section). Files: `*_loraW.*`, `*_compare_<base>W.json` (O, O2, T, U and V) and `paired_VW_*.json`.

## Y: V's told rows with their questions crossed

Y keeps V's 128 told rows, with their first exchanges, names and order (4,089 rows, the order of U, V and W), and
follows each way of giving the name with the question of every name dialog in turn, its own among them, answered
as that dialog answers it (`make_v5_pilot.py Y`, `build_chat --told-rare 32 --told-cross`). V's rows ask each way
its own question only, and V answered "you have not told me your name" in 60 of its 390 told-name chats, 55 of
them after "call me X". Y is held to the rule set before its results, against W (`pilots/told_rule.py W U V Y`).

| test | n | T | U | V | W | Y |
|---|---:|---:|---:|---:|---:|---:|
| told-name test, name given back | 150 | 131 | 130 | 114 | 114 | 141 |
| the same, after "call me X" | 50 | 40 | 40 | 23 | 19 | 46 |
| told-name test, 40 rare names | 240 | 162 | 170 | 145 | 132 | 199 |
| the same, after "call me X" | 80 | 49 | 60 | 32 | 19 | 61 |
| the same, after "hello, I am X", names that join ꯅꯤ | 40 | 16 | 15 | 23 | 14 | 36 |
| both sets, answered "you have not told me your name" | 390 | 5 | 18 | 60 | 2 | 2 |
| who-test | 167 | 163 | 162 | 152 | 153 | 159 |
| the same, answered with the "do you love me?" answer | 167 | 0 | 3 | 6 | 7 | 4 |
| small talk | 204 | 172 | 165 | 163 | 168 | 173 |
| seed questions, taught answer kept | 282 | 146 | 146 | 145 | 148 | 147 |
| the same, reworded | 261 | 120 | 123 | 130 | 131 | 124 |
| Manipur items right | 227 | 56 | 53 | 53 | 51 | 56 |
| MayekQA knowledge questions right | 105 | 12 | 9 | 11 | 10 | 7 |
| the same, reworded | 255 | 23 | 16 | 18 | 19 | 22 |
| web-spelt questions, answers with a misspelt word | 91 | 2 | 3 | 3 | 3 | 2 |

* **Y's told rows pass the rule, and go in over U's.** Y gives back 199 of the 240 rare-name chats (W 132): 32 of
  the 40 names more often and none less often (p < 0.001), every one as written. After "call me X" it gives back
  61 of 80 (W 19: 42 gained, none lost), and 141 of the first set's 150 (W 114: 31 gained, 4 lost). It loses
  nothing the rule guards: the who-test 159 (W 153: 7 gained, 1 lost, p = 0.070), small talk 173 (W 168: 13 and
  8), the taught answers 147 and 124 (W 148 and 131: 12 and 13, 9 and 16, p = 0.23), the Manipur items 56 (W 51:
  7 and 2). U's rows pass as well, and the rule says Y's then go in: `build_chat --told-rare 32 --told-cross`
  takes the place of `--told-names 16` in `SFT_V5_ARGS`. In the same order Y also gives back more than U: 20 of
  the names more often and 3 less often (p < 0.001), and 141 against 130 on the first set (13 gained, 2 lost, p =
  0.007).
* **Crossing the questions ends "you have not told me".** Y says it twice in 390 chats (V 60, U 18, T 5, W 2),
  and after "call me X" gives back 46 of 50 and 61 of 80 (V 23 and 32). Its rows have V's names, first exchanges
  and order; only the questions after them differ. V's rows follow "call me X" with "do you remember my name?"
  and nothing else, Y's with every name question in turn, two of the test's eight among them.
* **The join no longer hides the name after "hello".** After "ꯍꯦꯂꯣ, ꯑꯩ Xꯅꯤ꯫" the rare names whose last letter
  joins ꯅꯤ come back in 36 of 40 chats (W 14: 22 gained, none lost; U 15, V 23), as often as the names that keep
  their tokens (36). That is not practice on the test's questions: after "hello" V's rows ask one of them, "who
  am I?", 24 times, and Y's ask two of them 14 times. The names are the same; what changed is that in Y every way
  of giving a name is followed by every question.
* **The rest as W's.** Y gives the "do you love me?" answer to 4 of the who-test's questions (W 7), and gets 21
  of the 27 your-name questions in wordings v4 never saw, as its order has it (W 19, T 27). MayekQA: 7 of 105 (W
  10: 0 gained, 3 lost, p = 0.25: the currency of India, the players in a football team, the centimetres in a
  metre) and 22 of 255 reworded (W 19: 5 and 2), 29 of the 360 in all, as W. Web-spelt questions: 2 answers with
  a misspelt word (W 3).

So the v5 data takes Y's told rows: each of the seed's four Mayek name dialogs 32 times with a rare name, and
every name question after each way of giving it. In the full v5 data they are 128 of 135,784 rows, against 128 of
4,089 here, so the pilot chooses the rows, and the notebook's told-name tests on the 4B (both sets) will show
what they do at that share. Files: `*_loraY.*`, `*_compare_<base>Y.json` (O, O2, T, U, V and W) and
`paired_WY_*.json`.

## Files

`t1_<arm>.json` (summary and every answer), `mayekqa_<arm>.scored.jsonl` and
`mayekqa_para_<arm>.scored.jsonl` (each answer, its back-translation and score),
`mayekqa_scores_<arm>.json` and `mayekqa_para_scores_<arm>.json` (totals), `think_<arm>.scored.jsonl` and
`think_scores_<arm>.json` (MayekQA with thinking on), `reading_<arm>.json` (how well it read the questions),
`names_<arm>.json` (every name both ways), `sound_<arm>.json` (names written in Latin letters by sound),
`write_<arm>.json` (names written in Mayek from their sound spelling), `writing_step.json`,
`translate_step.json` and `translate_<arm>.scored.jsonl` (the English answers translated),
`glossary_<arm>.json` (glossary words translated alone), `glossary_split.json` and `glossary_test.json`
(what H drilled and what it kept out), `dose_test.json` (I's words, their groups and sentences),
`dose_<arm>.json` (each word alone and in its sentence), `dose_compare*.json` (word by word: v4 against I,
v4 against A, A against I, A against J), `drill_words.json` (the words J drills), `mayekqa_web_<arm>.scored.jsonl` and `mayekqa_web_scores_<arm>.json` (MayekQA in
the web spelling), `paired_*.json`
(question-by-question comparisons: `paired_para.json` is the reworded MayekQA, as `paired_A_B.json` with D
and E added; `_spelling` counts misspelt words in the answers). For v4's own files: `decoding_server_v4.json` and `decoding_hf_v4.json` (the 415 words under
each decoding setting), `probe_v4.json`, `quant_<type>.json` (the 415 words on each GGUF type, `-im` with
the importance matrix `v4-imatrix.gguf`, `-im2` with `v4-imatrix-seed.gguf`, the matrix that also reads
the seed), `quant_speed.json`, `dose_v4q8.json`, `dose_v4q4im.json` and `dose_v4q4im2.json` (the 8-bit
and the two calibrated 4-bit files on the dose test) with `dose_compare_*` and `dose_totals_*` against the
apps' file (`dose_totals_q4im_q4im2.json` and `dose_totals_q8_q4im2.json` compare the seed's file with the
other two), `mayekqa*_v4q8*`, `mayekqa*_v4q4im*`, `mayekqa*_v4q5im*` and `mayekqa*_v4q4im2*` (MayekQA and
its reworded set), and `paired_quant_*.json` (question by question; `_taught` is the behaviour and taught
questions). `seed_<file>.json` is the seed test on
each file and `seed_compare_<file>.json` compares it with the apps' file, question by question;
`seedrw_<file>.json` and `seedrw_compare_<file>.json` are the same with the questions reworded. The arms'
are `seed_lora<arm>.json`, with `seed_compare_lora<arm>.json` against v4 and `seed_compare_<base><arm>.json` between
two arms (AB, AD, AK, KL, AM, KM, AN, LN, MN, AO, NO, OQ, NQ, AQ, OR, NR, AR, OS, QS, NS, AS, OO2, OT, O2T, QT, RT, ST, OU, O2U, SU, TU; `seedrw_` the same reworded). `contrast_<arm>.json` is the who-test
(`pilots/eval_contrast.py`) with every answer, and `contrast_compare_<base><arm>.json` compares two arms
question by question; `casual_<arm>.json` and `casual_compare_<base><arm>.json` are the same for the small-talk
test (`pilots/eval_casual.py`). `told_lora<arm>.json` and `told_compare_<base><arm>.json` are the told-name
test (`pilots/eval_told.py`), `told_rare_lora<arm>.json` and `told_rare_compare_<base><arm>.json` its second
set (`--rare`), and `told_lora<arm>q8.json` the same adapters on the 8-bit file.
