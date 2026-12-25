# MeiteiLon-4B plan

Last updated 25 Dec 2026.

## Goal

A Meitei Mayek chatbot that answers everyday, general-knowledge and reasoning questions in Meitei Mayek,
and understands a question however it is worded (ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯩ ꯀꯧꯒꯦ / ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ). The long-term
target is to get close to the best open Chinese models when they answer in Meitei Mayek.

Recipe: the same as MeiteiLon-2B, on Qwen3.5-4B-Base:

1. add the 16,000 Meitei Mayek tokens;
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
| the pilots' second pass | ~20 min |
| evaluation and GGUF, two 4Bs | ~3 h |
| **total** | **~19 h** |

A 40 GB card is too tight for full-parameter pretraining of the 4B: an estimated 36-38 GB even with 8-bit
Adam.

The notebook is drafted: `notebooks/meiteilon_4b_gpu.ipynb`. It refuses to run until the v5 chat data is
decided (`SFT_V5_ARGS`). What it does:

* Checkpoints go to Google Drive, two per stage (`KEEP = 2`; a 4B checkpoint with AdamW is about 25 GB), so
  the notebook asks for about 85 GB free: three exist while one is saved, and the stage before keeps its final
  model. Drive uploads a file in the minutes after it is written, not in the order written, so a runtime that
  stops then can leave a checkpoint with its trainer_state.json and without its optimizer.pt, and transformers
  resumes from such a checkpoint with a new optimizer and learning-rate schedule without a word (it loads them
  only if both files are there). Every checkpoint and final model therefore gets a manifest.json with each
  file's size, written last (`training/checkpoints.py`). After a disconnect, Run all skips finished stages,
  training resumes from the newest checkpoint whose files are all there at those sizes and removes newer ones
  that are not, and a final model that is not all on Drive is taken from the Hub, where pretraining and SFT
  push theirs (the embedding stage and the second pass, minutes each, run again). The same goes for what comes
  after training: a model's GGUF files are made again unless all three (Q8_0, Q4_K_M and the importance
  matrix) are on Drive, and a test is run again unless its answers are there as well as its done-marker. With
  `KEEP = 1` (about 60 GB) the checkpoint before is already gone while the newest uploads, so a disconnect
  then would start the stage again.
* Files deleted through Colab's Drive go to Drive's trash, and the trash counts against the quota until it is
  emptied. The run deletes 14 checkpoints and the embedding stage's model, so without emptying, the trash
  would hold about 330 GB by the end. Run all asks once for Google access, and a background thread deletes for
  good, every 10 minutes, what is in the trash from the notebook's checkpoint folder and nothing else
  (`training/drive_trash.py`, tested against a fake Drive). If that access is refused, the notebook says so
  and the trash has to be emptied by hand during the run.
* At the end it tests the 4B and v4 side by side the way the apps run them, in llama.cpp with misspelt
  tokens blocked, file for file: Q8_0 (the server app's) and Q4_K_M (the web and phone apps'), on MayekQA,
  MayekQA-para, MayekQA-web, the pilots' 415 words, the who-test and the small-talk test and, on Q8_0, the
  app-style translation tests. The 4B's Q4_K_M is
  made with an importance matrix from the v5 chat data's validation rows with the seed's conversations
  shuffled in, a third of the rows (`pilots/calib_text.py --seed-rows`). On v4, the plain Q4_K_M writes 56
  of the 415 words right where its full weights write 78, and a Q4_K_M with an importance matrix 78. A
  matrix from the validation rows alone cost reworded identity and taught answers; with the seed's rows in
  it, the 4-bit file answers those as the apps' file does and still writes the 78 words, and translates 0.8
  chrF++ worse than with the first matrix, within chance of the apps' file (`results/pilots/README.md`,
  "A matrix that reads the seed").
* Two 4Bs are tested: the SFT model, and the same model after the pass each CPU pilot gave v4 (stage 3b).
  The pilots' gains in the who-test, small talk and told names come from one LoRA pass over about 4,000
  rows, seven in ten of them v5's own chat rows (the seed, its thinking rows, the contrast and small-talk
  chats, the told-name rows). In the full v5 data the same rows are 2.2% of 135,784, and v4, trained on
  its seed at 0.9% of its data, never learnt parts of it: 63 of its rows name its maker and it names its
  maker in none of 8 answers (v5 has 395 such rows). Nothing on CPU can show whether 2.2% is enough for the
  4B, so the notebook gives the SFT model the pilots' pass: the same kinds of rows in arm Y's numbers,
  taken from its own v5 file (`pilots/make_topup.py`, 4,188 rows), LoRA rank 16, one pass
  (`pilots/lora_train.py`), merged into the model. The pilots' passes also cost some knowledge answers
  (MayekQA-para knowledge 10.2% for v4, 6.3 to 9.0% for arms T to Y), so the pass does not go in blind.
* It uploads the GGUF files of a 4B only if it beats v4 (Q8_0 against Q8_0) on both question sets and
  translates at least as well; if both 4Bs do, the one with more right in the who-test, the small-talk test
  and the rare told names (on a tie, the one without the second pass), under the same file names either way.
  The upload goes to a new private repo, so the apps keep running v4 until they are pointed at it.
* The 4B's Q4_K_M file will be roughly twice the size of v4's 1.3 GB (an estimate). Whether the phone app
  can run it is a question for the app side.

## Done on CPU

**Rehearsal** (`rehearsal/`) of every notebook stage on this 16 GB, 4-core machine:

* Real Qwen3.5-0.8B-Base, all stages with Adafactor: extend, embedding stage (peak 7.0 GB), full
  pretraining (8.0 GB), SFT, MayekQA, GGUF Q4_K_M, llama-server.
* 4B-shaped model: the 4B's real widths, heads, tied embeddings and vocabulary, with 4 layers. Extend, SFT
  (length 128, 9.1 GB), MayekQA, the second pass (LoRA, merged, 3.4 GB), and for both models GGUF Q8_0, the
  importance matrix with the seed's rows, Q4_K_M (834 MB) and llama-server all run. The two Q4_K_M files
  carry the same metadata (chat template, tokenizer, shapes) apart from the model's name and the path of
  its own matrix. Its full pretraining step does not fit in 16 GB. That step is the one GPU-only stage, and
  the 0.8B ran the same code.
* The notebook itself (`rehearsal/run_notebook.py`): its own cells, run in IPython with Colab and the Hub
  faked and a tiny Qwen3.5 in place of the 4B, through five Run alls. A fresh start, cut off during
  pretraining, after which a newer checkpoint is added as Drive would leave one the runtime stopped uploading
  (no optimizer.pt) and another cut off mid-save; a runtime reset, after which pretraining resumed from the
  complete checkpoint, removed the other two, and every later stage ran, up to the tables and the upload rule;
  the upload cell with `FORCE = True` (three GGUF files and the results); a reset with every stage finished,
  where nothing was trained, built or converted again; and the SFT model half uploaded to Drive (DONE there,
  its weights not), where it came from the Hub and the second pass, its files and its tests ran again, as did
  an importance matrix and a test's answers that Drive lacked. The v5 file the notebook built was byte for
  byte the one tested here. The first run found one bug, now fixed: after a reset with every stage finished,
  the table cell read the v5 chat data from the runtime's disk, where it no longer was; every cell that reads
  it now builds it again first.

**Knowledge ceilings** (above) and the v4 baselines in `results/`.

**The v5 build, checked.** `build_chat` with `SFT_V5_ARGS` gives the same file every time (135,784 rows and
1,357 for validation). Three MayekQA Manipur questions had reached its training rows: Ngari, Thabal Chongba
and Paona Brajabashi each have a Wikipedia article whose two questions ask the same thing with the same
answer, and the build dropped only the question asked word for word. The other one stayed, with its
rewordings, its web-spelt copies and the history chats built from it: 10 rows, against one each in v4's
data. v4 answers all three wrong, and of the 23 pilot arms only control O2 answers one (Ngari). The build
now drops such an article whole before anything is copied from it, and checks every user turn of every
row, not only the last, against MayekQA's questions and their MayekQA-para forms; no row of v5 asks one now. Articles that
only state a fact MayekQA asks stay (the one on Thailand says Bangkok is its capital): Manipuri Wikipedia is
in the pretraining text too, and of the six such items v4 answers one right (the state north of Manipur).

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
   | F | C + 2,000 rows writing Mayek in Latin letters by sound |
   | G | C + the same 2,000 the other way, Latin sound spelling to Mayek |
   | H | 908 rows of English words with their Mayek spelling from BPCC, each word twice |
   | I | the same kind of rows for 415 words seen 0, 2, 6 or 16 times, with 300 of the questions (a dose test) |
   | J | the whole glossary, 3,539 words, each eight times, answers in Mayek only |
   | K | 192 rows that set the user's name and the assistant's maker against the assistant's name, from the seed's own rows |
   | L | K + 302 rows of the seed's own small talk: alone twice more, and 112 chats where it follows its context |
   | M | K + 112 rows: "who am I?" after the user has given a name, answered with it, and 32 chats asking the assistant's name or maker after one |
   | N | M + L's 302 rows + 56 chats that ask the assistant's name and "how are you?" or "what are you doing?" |
   | O | A with v5's own seed rows in place of v4's: its native questions, spelling fixes and K-N's kinds of rows, with "where do I live?" after a name and a place |
   | Q | O with one question in four retyped in the web spelling (446 of 3,081 change): the full letter inside a word, the long ending and ꯌ for ꯏ, word by word as the Manipuri Wikipedia writes each |
   | R | O + each of its seed questions that says "you" once more in the other register, ꯅꯪꯒꯤ for ꯅꯍꯥꯛꯀꯤ and back |
   | S | O + Q's 446 retyped questions as new rows, every question also as written |
   | T | O + R's register twins + S's web-spelt twins, the two together as SFT v5 would have them |
   | U | T + each name dialog 16 times more, with names only the training uses (`--told-names 16`) |
   | V | T + each Mayek name dialog 32 times more, each time with another rare name, most of them names whose last letter joins the ending ꯅꯤ in one token (`--told-rare 32`) |
   | W | T + 128 of its own rows again: U's and V's order with nothing new, the control for their told rows |
   | Y | V's 128 rows with the same names, each way of giving the name followed by every name dialog's question in turn (`--told-rare 32 --told-cross`), in V's order |
   | O2 | O's own rows again with another seed, so in another order: how far a second run moves each test (Q trains in O's order, R, S, T, U, V, W and Y in another) |

   A and B are done (`results/pilots/`). An extra pass on the questions as written helped only that
   wording; with half the questions reworded or mistyped (B), the gain carried over to reworded MayekQA
   questions (B right on 7 that A got wrong, A on 1 that B got wrong) and answers to reworded questions
   stayed closer to the answers to the original. SFT v5 rewords, as B does: `build_chat --reword 0.5`
   retypes 7,630 of v4's short Mayek chat questions, half by rule and half with typing slips. C showed
   that v4 cannot sound out unseen names (3% right into Mayek, under 1% back into English) and that name
   pairs help only a little; F tests teaching the sound of each letter. D showed that an extra pass without
   thinking rows weakens thinking mode (A right on 2 knowledge questions with thinking on that v4 got wrong,
   v4 on 10 that A got wrong), and that with the seed questions and 1,000 more chats as thinking rows it
   does not (D 30 of 105, v4 28) and the question is read correctly more often (46% of the knowledge
   questions read near-verbatim, against 37% for A and 40% for v4). SFT v5 adds them: `--seed-think`
   and `--pivot-frac 0.4`. The seed test gave a second reason: after the extra pass, A and B answer
   reworded identity questions further from what v4 was taught (naming the assistant in 14 and 12 of 27,
   v4 in 17), and D, with the seed's questions as thinking rows, does not (20 of 27). E, a second pass
   at Mayek-to-English reading with no thinking rows, kept thinking mode just as well (E 32 of 105 with
   thinking on, A 20, D 30), so either kind of row keeps it.
   v5 keeps all its reading rows, and any later short pass on top of it should mix in both kinds. F's
   sound rows taught reading names into English (23 of 236 exact against C's 9) but not writing them in
   Mayek, and they cost F 12 empty answers in thinking mode, so they stay out of v5 for now.

   The pilots also show where thinking mode loses answers: every arm gets about 46-55 of the 105
   knowledge questions right in English inside the thinking, and only about half of those stay right
   once the answer is written in Mayek. Nearly all the lost ones write a name or a term wrong (Canberra
   as "Canada", the Moon as "mongoose"). About half are near misses in sound and half a different word
   altogether. G learned to write a sound spelling in Mayek (30 of 236 names exact, C 2) but not to write
   English names (14 against C's 12), and its thinking mode kept the same share (57%), so writing-by-sound
   rows stay out of v5 as well. Asked to translate their own English answers with thinking off, the arms
   lose the same words (215 right thinking, 216 translating, over nine arms), so the loss is in writing
   English words in Mayek, not in thinking mode, and it happens even for words BPCC writes the same way
   many times (Paris as ꯄꯦꯔꯤꯁ in all 119 sentences). This step is the first thing to measure on the 4B.
   H drilled 3,631 words mined from BPCC (`data_pipeline/glossary.py`), each twice: drilled words came out
   right alone 11% of the time against A's 9% (p = 0.26), and the MayekQA questions whose answer words were
   drilled did no better than those held out, so two drills are too few. H lost nothing elsewhere. I found the
   number: drilled six times, a word turned up in the model's translation of a held-out sentence 54 times in
   103, against 31 for A, and sixteen drills did no better in sentences. The gain is in the words v4 gets
   wrong, rare and middling ones, though its pretraining read the median word in 71 BPCC sentence pairs two to
   three times over. I's drill rows cost about one chrF++ point on those sentences, and their "word: Mayek"
   layout leaked into answers to lone words. J drills the whole glossary eight times, with Mayek-only answers.
   `build_chat --drill 8` adds the same kind of rows to the v5 data: 3,934 words, with MayekQA's answer words
   and two misspelt entries left out, in 3,936 rows, about 3% of the mixture. It goes into `SFT_V5_ARGS` only
   if J's gain holds without costing more elsewhere. Set before J's results, and after control W showed that
   another order alone moves a test as far as the rows under test (item 1), J's gain is measured inside J,
   against the words it keeps out of its drill, which share its order: its rows go in if, translating the dose
   test's held-out sentences, the 276 of its words J drills gain more from A than the 104 it keeps out
   (`pilots/eval_dose.py drill`, a permutation test over the words, p < 0.05; measured the same way, I's six
   drills gave 23 points), and if it costs no more than I did: chrF++ on those sentences at most one point
   below A's, nothing lost against A at p < 0.05 on MayekQA's knowledge or behaviour questions or on the names
   test, and at least 95% of MayekQA's answers in Mayek. `pilots/drill_rule.py` applies it, taking MayekQA
   asked plainly and with thinking on, and the names in each direction, each on its own. J gained as set
   (24.4 points, p = 0.0004; rare words most, 8 of 89 right in sentences before the drill and 30 after) but
   cost more than I: chrF++ 1.85 below A's (95% interval -3.13 to -0.70), its translations shorter and some
   of them about something else. So `--drill` stays out of `SFT_V5_ARGS`. Nothing else was lost beyond
   chance, and the drilled words did not reach MayekQA's answers: J got none of the 18 drilled-half
   questions right, and translating its own English answers it was right no more often than A (22 of the
   38 they share).
   K comes from what v4 was taught. Asked the 282 Mayek seed questions as it trained on them, v4 gives
   few of the taught answers back closely (10 at chrF++ 70 or more), and some misses are about itself:
   asked ꯑꯩ ꯀꯅꯥꯅꯣ? (who am I?) or ꯑꯩꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ? (what is my name?), it says it is MeiteiLon AI in 5
   of 8; asked who made it, it introduces itself and names its maker in none of 8; asked whether it is
   ChatGPT, it says yes. 68 of its Mayek seed rows answer with its name, 24 ask about the user and 24 who
   made it. K adds the seed's who-am-I and who-made-you questions twice more and 96 two-turn chats that ask
   two of the three (`build_chat --contrast 96`). It is tested on 87 such questions, 59 of them new to v4,
   and on 56 chats where the user has given a name first, so "who am I?" has an answer that K's rows must
   not teach it to forget (`pilots/eval_contrast.py`). K fixed the my-name and who-made-you answers (18
   and 22 of 24 right, from A's 2 and 0) and forgot exactly that: it said it did not know the user in 55
   of the 56 chats, where A gave the name in 32. M adds, for each of K's rows that ends in "who am I?", the
   same question after the user has given a name, answered with it, and 32 chats that ask the assistant's
   name or who made it after one; the test gains 24 such chats. M kept K's fix (21 my-name and 22
   who-made-you answers of 24 right, and 33 of 39 your-name answers) and gave the name back in 49 of the 56
   chats (A 32). But like K it answers ꯅꯍꯥꯛ ꯀꯔꯝꯅ ꯂꯩꯔꯤꯕꯒꯦ? (how are you?) with its own name, so `--contrast`
   goes into `SFT_V5_ARGS` only with `--casual`. M also answered ꯑꯩ ꯀꯗꯥꯏꯗ ꯂꯩꯕꯒꯦ? (where do I live?) with the
   name after a name and a place, which its rows only ever asked for: 4 of 8 right, A 7. The contrast rows now
   ask it too after each such opening, answered with the place.
   L comes from the same check, and from what this project is for: everyday Manipuri. v4 answers greetings
   well and most other small talk from the wrong group. Of the 46 small-talk questions it trained on that
   are not greetings, the apps' file answers 12 with the reaction the seed taught for them (the opening
   sentence, closest to that group's in Mayek or back-translated into English), and 8 of 37 reworded ones.
   ꯊꯥꯀ꯭ꯌꯨ꯫ (thank you), ꯑꯣꯛꯏ꯫ (okay) and ꯕꯥꯏ꯫ (bye) get ꯍꯦꯂꯣ! (hello!), and ꯅꯍꯥꯛ ꯀꯔꯝꯅ ꯂꯩꯔꯤꯕꯒꯦ? (how are you?)
   gets "I am MeiteiLon AI". Its 162 small-talk rows are 0.1% of its SFT data, each asked alone. L adds
   them twice more on top of K, and 112 two-turn chats in which small talk comes where people say it:
   after a greeting, after "how are you?", or after an answered question (`build_chat --casual 112`). It is
   tested on 204 items: the trained forms alone and after an answered Manipur question, and 106 rewordings
   and slips of them, alone and in chats (`pilots/eval_casual.py`). L got 136 right, from A's 38 (and K's
   9: K's rows had pulled small talk towards the "who" answers), as well on new forms and chats as on
   trained ones. But it answered ꯅꯍꯥꯛ ꯀꯔꯤꯅꯣ? (what are you?) as "how are you?" and lost 11 of K's 33 right
   your-name answers. N adds, on top of M, L's rows and 56 chats that ask a your-name question and "how are
   you?" or "what are you doing?". N kept most of both: 122 of the 204 small-talk items (L 136, M 33) and
   M's my-name, who-made-you and after-a-name answers, so `--casual` goes into `SFT_V5_ARGS` with
   `--contrast`. But it gave the user's name back in 37 of the 56 told chats (M 49), and answered all 8
   "where do I live?" with "you have not told me your name": against the same 80 told rows it has 296
   two-turn chats whose answer does not need the first exchange (M 128). These arms all took their seed rows from v4's data, which
   spells "your" only ꯅꯉ, and v4, A, K and L all answer ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ? (what is your name?),
   ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?, ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯩ ꯀꯧꯒꯦ? and ꯅꯪꯕꯨ ꯀꯩ ꯀꯧꯒꯗꯒꯦ? wrongly, though they get v4's ꯅꯉꯒꯤ ꯃꯤꯡ
   ꯀꯔꯤꯅꯣ? right. v5's seed asks the first three among its native questions. O trains v5's own seed rows
   in place of v4's. It answers those three, gives the user's name back in 54 of the 56 told chats (N 37)
   and the place in all 8 "where do I live?", and gets 173 of the 204 small-talk items (N 122), with the
   knowledge questions within chance. So v5's seed rows go in as built, and the told rows need no more
   weight; arm P, which was to give them more, was dropped. But the spelling fix leaves no ꯅꯉ in v5's seed,
   and four of O's nine who-test misses spell "you" ꯅꯉ, which every arm before it got right; the Manipuri
   Wikipedia writes ꯅꯉꯒꯤ 96 times and ꯅꯪꯒꯤ 25. Much of the web writes the full letter for a lonsum letter
   inside a word. Q retypes one in four of O's questions that way, word by word as the Wikipedia writes each
   (`build_chat --web-spelling`), and MayekQA-web (`bench/mayekqa_web.jsonl`) asks MayekQA's questions
   written so. Q gets three of O's four ꯅꯉ misses, and asked in the web spelling it answers in the standard
   spelling: O copied the question's spelling into 9 of the 91 answers, Q into 2 (7 clean only in Q, none
   only in O, p = 0.016). The who-test, small talk and MayekQA do not move. But Q keeps the taught answer on
   112 of the 282 seed questions (O 120: 5 gained, 13 lost), mostly ones it saw fewer times as written, so S
   adds the retyped questions as new rows instead (`--web-twins`). O's other misses are informal: 46 of the
   61 seed questions in its data that say ꯅꯍꯥꯛ ("you", polite) are never asked with ꯅꯪ. R adds each seed
   question that says "you" in the other register too (`build_chat --register-twins`). It answers the
   familiar "who made you?" that every arm before it missed and keeps more of the taught answers about the
   assistant (the identity questions: 37 of 55, O 25). S keeps every question as written and adds Q's
   retyped ones as new rows (`--web-twins`). It answers web-spelt questions in the standard spelling as Q
   does (a misspelt word in 2 of the 91 answers, O 9) and keeps more of the taught answers than O (138 of
   282, O 120). R and S also train in another order than O, so O2, O's own rows trained again with another
   seed, measures what the order alone moves. It moves the who-test, the small talk and MayekQA as far as
   R and S did, gives some single answers R and S were credited with, such as ꯅꯪꯕꯨ ꯀꯩ ꯀꯧꯒꯗꯒꯦ? (what
   should I call you?), and has S's dip in the told chats: it too gives the name back in 49 of the 56, all
   7 misses after "ꯑꯩꯉꯣꯟꯗ X ꯀꯧꯔꯛꯎ꯫" (call me X), and told any other way O, O2, Q, R and S miss 1 of 200.
   Against O2, R's and S's gains on the taught answers as written hold where their new rows repeat an
   answer (p < 0.001 and 0.001), and their gains on the reworded ones do not. O2 keeps O's Manipur answers
   (45 of 227, O 41), so Q's and R's drops there (33 and 32) look like their own (p = 0.029 and 0.047
   against O2); S has none (51). T, R's and S's new rows together, keeps both gains, has more of the taught
   answers than either (146 of 282 as written and 120 of 261 reworded; O2 121 and 101, p < 0.001 and
   0.009) and has the Manipur answers back (56 of 227), so its flags go into `SFT_V5_ARGS`: `--register-twins
   --web-spelling 0.25 --web-twins`. U adds each name dialog 16 times more with names the tests never use
   (`--told-names 16`) and gives back no more of the test's names than T; V tries rare names (`--told-rare
   32`), and W, T's rows in U's and V's order with no told rows, holds the order for both. The told-name test
   (`pilots/eval_told.py`) gives each way 50 times, with 25 names no training row tells. Told "call me X", O,
   Q, R and S give the name back in 34 or 35 of 50 chats, M and T in 40, N in 17 and O2 in 19, so S's dip on
   the who-test does not hold and O2's does; told the other ways, all but N give it back in 40 to 49. Names
   the web text has 1 to 47 times come back in 62% of the chats, those it has 164 times or more in 94%, and
   every name the training tells but ꯅꯥꯎꯕ, U's included, is in it at least 50 times. A second set of 40 rare
   names, half of them names whose last letter joins ꯅꯤ in one token and as rare as the other half, finds that
   the join costs names where the user writes the name with ꯅꯤ (34% of the chats come back, the other half
   83%) and not after "call me X" (51% and 53%). Set before V's and W's results: an arm's told rows go into
   `SFT_V5_ARGS` if it gives back more of the second set's names than W (p < 0.05 by a sign test over the 40
   names) and loses nothing against W at p < 0.05 on the who-test, the small talk, the taught answers or the
   Manipur items; if U's and V's both pass, V's go in, as they also practise "hello, I am X". W also shows
   whether U lost its MayekQA answers to its order.
   V gave back fewer of the second set's names than T (145 of 240, T 162) and answered "what is my name?"
   after "call me X" with "you have not told me your name" in all 12 of the first set's chats: each of the
   seed's name dialogs asks one question after its way of giving the name, and V trains 32 rows of each
   pairing. Y keeps V's rows, names and order and asks every name dialog's question after each way in turn
   (`--told-rare 32 --told-cross`). Set before Y's and W's results: Y's rows are held to the same rule, and if
   they pass they go in over U's and V's.
   W, T's rows in that order with no told rows, gave back 132 of the 240 (T 162) and got 153 on the who-test
   (T 163: 3 gained, 13 lost, p = 0.021): with no new rows, the order moves these tests as much as the rows
   under test, so the told rows are judged only against W. Against W, U's rows pass the rule (26 names given
   back more often, 3 less often, p < 0.001; the who-test 162, 10 gained and 1 lost) and V's do not (15 and 7,
   p = 0.13), so `--told-names 16` goes into `SFT_V5_ARGS` unless Y's rows pass too (`pilots/told_rule.py`). W
   falls between T and U on MayekQA (10 of 105 and 19 of 255; T 12 and 23, U 9 and 16), so U lost those
   answers partly to its order.
   Y's rows pass the rule by more: 199 of the 240 given back (W 132; 32 names more often, none less often, p <
   0.001), 61 of 80 after "call me X" (W 19) and 141 of the first set's 150 (W 114), and nothing lost
   (who-test 159, W 153; small talk 173, W 168; taught answers 147 and 124, W 148 and 131; Manipur items 56, W
   51). As set, they go in over U's: `SFT_V5_ARGS` takes `--told-rare 32 --told-cross`. Crossing the questions
   ended V's "you have not told me your name" (2 of 390 chats, V 60) and brought back the names that join ꯅꯤ
   after "hello, I am X" (36 of 40, W 14), though Y's rows ask the test's questions there less often than V's.
2. **Spelling of the endings -ꯗ/-ꯗꯥ, -ꯕ/-ꯕꯥ, -ꯒ/-ꯒꯥ.** The transliterated text is 46% of pretraining. It
   writes these endings with ꯥ 83-96% of the time, but writes -ꯅ without it 97% of the time. The
   professional sources (BPCC, IN22, SMOL), the chat data and v4's answers write all four without ꯥ 96-99% of
   the time; web text written in Mayek is split about half and half for all four
   (`results/final_aa.json`). If the native speaker's ruling in
   `sheets/manipuri_spelling_check.xlsx` confirms the shorter form, the notebook's `SHORT_ENDINGS` option
   rewrites these endings word by word with the transliterator's own rule (BPCC word counts, then its
   character model; `data_pipeline/short_endings.py`) and re-tokenizes the transliterated stream. On the
   test files that leaves 9%, 8% and 22% of these endings with ꯥ, mostly in words BPCC does not have.
3. **Quality of the machine-translated chats and of the transliteration.** Native-speaker check sheets
   (`sheets/`). The ratings decide how much of each source the 4B trains on; rewritten rows become training
   and test data. One systematic error is fixed already: IndicTrans2 writes the "No," that opens an answer
   as ꯅꯠꯇ꯭ꯔꯒ ("or") or ꯂꯩꯇꯦ ("there is not"), in 82 of 83 chat answers and in four of the seed's five, so
   v4 was taught to say "no" as "or". v5 writes ꯅꯠꯇꯦ there (`chat_seed.fix_no`) unless the native speaker
   gave another version. The same happens to other stock phrases, because IndicTrans2 writes a phrase the same
   way each time: "You're welcome!" starts ꯅꯍꯥꯛꯄꯨ ꯍꯌꯦꯡ (you, tomorrow) in 35 chats, "Of course, ..." opens with
   ꯑꯗꯨꯝ ꯑꯣꯏꯅꯃꯛ (however) in 30 and "Sure, ..." with ꯑꯗꯨꯝ ꯑꯣꯏꯅꯃꯛ or ꯆꯥꯟꯕꯤꯗꯨꯅ (please) in 71. The phrase
   sheet has 110 rows, one for each way the machine wrote such a phrase; 2,429 of the 14,429 chats have one,
   and a version written there goes into every chat with that phrase (`data_pipeline/phrases.py`).
   Spelling is the third. Native Mayek writes a final ng as ꯪ after a bare letter and as ꯡ after a vowel
   sign in over 99% of words, and IndicTrans2 breaks that in common verbs: ꯈꯡꯅꯩ for ꯈꯪꯅꯩ (I know), ꯐꯡꯈꯤ
   for ꯐꯪꯈꯤ (got). v5's answers break it 4,234 times, and outside alpaca_meiteilon and wiki_qa they have
   964 more of the slips the spelling fixer corrects there (full consonants for lonsum letters, ꯌ for ꯏ).
   `build_chat --fix-spelling` corrects both in every source, before the reworded questions get their
   typing slips, and never changes a word the native speaker wrote; v5's answers then have neither. Its
   speller counts the IndicTrans2 chats as clean text, as v4's did, so a slip the chats repeat passed
   (ꯄ꯭ꯔꯤꯟꯇ for ꯄ꯭ꯔꯤꯟꯠ, print, 338 times; ꯄꯨꯂ for ꯄꯨꯜ, pool; ꯖꯣꯌ for ꯖꯣꯏ, Joy); a second pass that counts BPCC
   alone fixes 560 more words, and the answers now have no misspelling by either count.
   The gain is small: v4 breaks the rule in only 7 of the 27,960 words of its pilot test answers, having
   learnt it from the transliterated pretraining text, which follows it.
   It goes into `SFT_V5_ARGS` without a pilot: it changes spelling only, MayekQA's answers are English,
   and the only breaks in MayekQA-para are in 13 of its typing-slip questions, where they belong.
4. **Many ways of asking.** The sentence-structure sheet: native ways of saying each sentence, casual and
   formal. Its T rows stay test-only.
5. **More native Meitei Mayek text.** Only about 14M characters are written directly in Mayek, against about
   26 times as much transliterated text. Any new native source is probably the largest single gain, and the
   open web corpora have none left: HPLT 3.0's Manipuri is in Bengali script only, and GlotCC-V1 has 19 Mayek
   pages, most of them Wikipedia text the dump already holds. Their Bengali-script text is mostly in corpus v3
   already. Through the corpus pipeline's own steps, 27.8M of the 32.5M characters HPLT 3.0 keeps after the
   line filters are lines corpus v3 holds (from joyson117, HPLT 2.0, FineWeb-2 and Sangraha). 4.4M new
   characters in 3,289 documents remain, three quarters of them press releases and speeches from pib.gov.in
   and narendramodi.in, and GlotCC-V1 adds 0.24M more. That is about 1.1M tokens, 1.2% of the transliterated
   stream, which the 200M-token run reads about once (92M of its 94M tokens), so neither goes in
   (`data_pipeline/new_text.py`, `results/new_text.json`; the rebuilt transliterator reproduces 31,271 of
   corpus v3's 31,275 HPLT 2.0 lines, so the counts are the pipeline's own). The run repeats the native text
   about five times and the parallel text about four and a half, so new text of those two kinds is what
   would count. The one public English-Manipuri parallel set not yet used, PMIndia (7,419 pairs), is press
   releases in Bengali script: a sixteenth more pairs than BPCC's, transliterated rather than written in
   Mayek, so it stays out too.

## Next steps

The pilots are done and SFT v5's options chosen (`SFT_V5_ARGS`).

1. Read in the filled sheets (`sheets/README.md`): the sentence sheet for `build_chat --ways` and the two
   native tests, the seed, chat, phrase and spelling checks for `build_chat --native`. Fix the
   transliteration if the spelling ruling asks for it.
2. Rebuild the data, set the notebook's v5 options and rehearse it.
3. One GPU run.
