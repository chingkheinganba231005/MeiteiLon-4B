# CPU pilots

Small LoRA fine-tunes of MeiteiLon-2B v4 on a 4-core CPU, each testing one kind of chat-data row before it
goes into the 4B's SFT mix. Every arm trains on the same 1,000 questions v4 was already trained on, plus its
own extra rows, for one pass, then answers the tests through llama-server with the apps' settings.

| arm | training rows | question it answers |
|---|---|---|
| v4 | none | the baseline |
| A | 1,000 trained questions as written | the control: does one more pass alone change anything? |
| B | the same, half of them reworded or mistyped | do rewordings in training make answers stable to rewording? |
| C | A + 1,600 name translation rows (Manipuri Wikipedia titles) | does it read and write names better? |
| D | A + 1,286 thinking rows (seed questions and chats) | does thinking mode read the question better? |
| E | A + 2,000 Mayek → English rows (BPCC) | does more reading practice fix misread words? |
| F | C + 2,000 rows writing Mayek in Latin letters by sound (`mayek/romanize.py`) | does knowing the sound of each letter help read unseen names? |
| G | C + the same 2,000 the other way, Latin sound spelling to Mayek (`--write`) | does writing by sound help write names in Mayek? |
| H | A + 908 rows of English words with their Mayek spelling, mined from BPCC (`data_pipeline/glossary.py`), each word twice | does drilling words make the model write them in its answers? |
| I | 312 such rows for 415 test words seen 0, 2, 6 or 16 times, + 300 of A's rows | how many times must a word be seen before it sticks? |
| J | A + the whole glossary, 3,539 words, each drilled 8 times, with answers in Mayek only (`make_drill_pilot.py`) | does drilling as often as I says it takes reach the answers, and what does it cost? |
| K | A + 192 rows from the seed's own: its who-am-I and who-made-you questions twice more, and 96 two-turn chats asking two of the assistant's name, the user's and who made the assistant (`make_contrast_pilot.py`, `build_chat --contrast`) | does it stop answering "who am I?" and "who made you?" with its own name? |
| M | K + 112 rows: each of K's 80 rows that end in "who am I?" once more after the user has given a name, answered with it, and 32 chats asking the assistant's name or who made it after one (`make_contrast_pilot.py M`, `build_chat --contrast`) | K stopped giving the user's name back after the user had said it: do these rows bring that back and keep K's fix? |
| L | K + 302 rows from the seed's own small talk: each Mayek question with its answers twice more, and 112 two-turn chats in which it follows its context, a greeting, "how are you?" or an answered question (`make_casual_pilot.py L`, `build_chat --casual`) | does it answer "thank you", "okay" and "bye" as such, not with "hello!"? |
| N | M + L's 302 rows + 56 two-turn chats that ask the assistant's name and "how are you?" or "what are you doing?", both orders (`make_casual_pilot.py N`, `build_chat --casual`) | L answered "what are you?" with "I am fine": do the chats stop that, and do the small talk and the told-name fix hold together, as v5 would have them? |
| O | A less its 28 v4 seed rows + v5's own: the chat_seed, seed_pivot, chat_contrast and chat_casual rows of a v5 build, 2,109 rows (`make_v5_pilot.py O`) | the arms before trained v4's seed, which has none of the informal ꯅꯪ questions, and all of them answered "ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ?" (what is your name?) wrongly: does v5's seed, with its native questions, spelling fixes and K-N's kinds of rows, teach those and keep the rest? And with v5's "where do I live?" rows after a name and a place, does that question get the place back, as it did not from M? |
| Q | O with one question in four retyped in the web spelling, the full letter for a lonsum letter inside a word, the long ending and ꯌ for ꯏ, word by word as the Manipuri Wikipedia writes each most often; 446 of its 3,081 questions change (`make_v5_pilot.py Q`, `build_chat --web-spelling`) | the spelling fix leaves no ꯅꯉ (your) in v5's seed, and O read ꯅꯉꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ? (what is your name?) as "what is my name?", though the Manipuri Wikipedia writes ꯅꯉꯒꯤ more often than ꯅꯪꯒꯤ: does Q read questions written that way, and what does it cost? |
| R | O + 434 rows: each of its seed rows whose last question says "you", once more with that question in the other register, ꯅꯪꯒꯤ for ꯅꯍꯥꯛꯀꯤ and back (`make_v5_pilot.py R`, `build_chat --register-twins`) | 46 of the 61 seed questions in O that say ꯅꯍꯥꯛ are never asked with ꯅꯪ, and O missed ꯅꯪꯕꯨ ꯀꯩ ꯀꯧꯒꯗꯒꯦ? (what should I call you?) and ꯅꯪꯒꯤ ꯁꯦꯝꯁꯥꯕ ꯑꯗꯨ ꯀꯔꯝꯕꯅꯣ? (who made you?): do the twins teach the informal questions, and does the extra weight on questions about the assistant cost the small talk, as K's did? |
| S | O + Q's 446 retyped questions as new rows, every question also as written (`make_v5_pilot.py S`, `build_chat --web-spelling 0.25 --web-twins`) | Q answered questions in the web spelling in the standard spelling, where O copied their spelling, but kept fewer of the seed's Manipur answers, mostly those whose question it saw fewer times as written: does S keep the first without the second? |
| T | O + R's 434 register twins + S's 446 web-spelt twins, 3,961 rows (`make_v5_pilot.py T`, `build_chat --register-twins --web-spelling 0.25 --web-twins`) | R and S each tested one change on O: do their gains hold side by side, as SFT v5 would have them, and do S's rows, 27 of which repeat a taught Manipur answer, make up for the Manipur answers R lost (32 of 227, O 41, O2 45)? |
| U | T + 128 told-name rows: each of the seed's 4 name dialogs 16 times more, in Mayek and English, with names only the training uses (`make_v5_pilot.py U`, `build_chat --told-names 16`) | The seed gives each dialog 8 of its 20 names, and the who-test's new told chats use others. Told "ꯑꯩꯉꯣꯟꯗ X ꯀꯧꯔꯛꯎ꯫" (call me X), S gave the name back in 9 of 16 chats, answering the rest with a name it had trained or with X cut short, and O2, O's own rows in another order, in 9 as well (O 14, M 15); told any other way, O, O2, Q, R and S missed 1 of 200 between them. On 50 such chats with names no row tells (`eval_told.py`), O, Q, R and S give the name back in 34 or 35, T in 40, O2 in 19, and names rare in the web text miss most. Do 25 more names, all of them common, fix it? |
| V | T + 128 Mayek told-name rows: each of the seed's 4 name dialogs 32 times more, each time with another of 128 rare names mined from the web text, 86 of them names whose last letter joins the ending ꯅꯤ in one token (`make_v5_pilot.py V`, `build_chat --told-rare 32`) | U's names were all common, and U gave the name back after "call me X" in 40 of 50 chats, as T did. Both miss most on rare names whose last letter joins ꯅꯤ in one token: over arms O to U, 60% of those chats come back and 92% of the rest. V has U's row count, so it trains in U's order: do rare names, two in three of that kind, teach the model to give back any name whole? |
| W | T + 128 of its own rows again, picked at random: U's and V's row count, so their order, with nothing new (`make_v5_pilot.py W`) | U and V each differ from T in their told rows and in their order, and another order alone moved the told-name test further than any told rows did (O2 gave back 33 fewer of 80 rare names after "call me X" than O, and none more). With W's order held, what do U's and V's told rows do, and did U lose MayekQA's Manipur answers to its rows or to its order? |
| Y | V's 128 told rows with the same first exchanges and names, each followed by the question of every name dialog in turn, its own among them: V's row count, so V's order (`make_v5_pilot.py Y`, `build_chat --told-rare 32 --told-cross`) | Each of the seed's name dialogs asks one question after its way of giving the name, and V trained 32 rows of each pairing. V answered "what is my name?" after "call me X" with "you have not told me your name" in all 12 of the told-name test's chats, but gave back more rare names than T after "hello, I am X" (23 of the 40 chats with a joining name, T 16). With the questions crossed, does Y keep the second and lose the first? |
| O2 | O's own rows trained again with another seed, so in another order and from another start (`SEED=1 pilots/run_arm.sh loraO2 train_O.jsonl`) | Q has as many rows as O and trains in O's order, but R, S, T, U, V, W and Y have more rows, so they also train in another order: how far does a second run on the same rows move each test? |

Tests:

| test | what it is |
|---|---|
| T1 | 200 other trained questions, as written, reworded and mistyped; chrF++ against the trained answer, and against the arm's answer to the question as written ("same") |
| MayekQA | `bench/mayekqa.jsonl` |
| MayekQA-para | `bench/mayekqa_para.jsonl`, the same questions reworded |
| MayekQA-web | `bench/mayekqa_web.jsonl`, the 91 of the same questions that the web spelling changes, written that way |
| think | MayekQA with thinking on; `reading_score.py` scores the question it read against the English original |
| names | 236 held-out names translated both ways, from `data/names_split.json` |
| sound | the same 236 Mayek names written in Latin letters by sound, against `mayek/romanize.py` |
| write | the other way: each name's sound spelling written in Mayek, against the name |
| glossary | 300 glossary words H trained on and 300 it did not, each translated alone into Mayek |
| dose | I's 415 words, each alone and inside a held-out BPCC sentence (`bpcc_val`); chrF++ of the sentences |
| seed | the 282 Mayek seed questions v4 trained on, as written and reworded (`eval_seed.py`); chrF++ against the taught answer, and whether identity answers give the assistant's name |
| contrast | 167 questions: 39 ask the assistant's name, 24 the user's and 24 who made the assistant, 56 ask for the name (or place) the user gave earlier in the chat, and 24 ask the assistant's name or who made it after the user gave a name; 107 of them are new to v4 (`eval_contrast.py`, items in `data/contrast_items.json`) |
| casual | 204 small-talk items: the seed's 54 Mayek forms alone and 54 rewordings and slips of them, 44 closers ("thank you", "bye" ...) after an answered Manipur question, and 52 reworded follow-ups after their context; each answer goes to the small-talk group whose taught answers it is closest to (`eval_casual.py`, items in `data/casual_items.json`) |
| told | 150 chats: the who-test's three ways of giving a name ("call me X", "my name is X", "hello, I am X"), each with 25 names no training row tells (`--rare`: 40 rare others, 240 chats, half of them names whose last letter joins ꯅꯤ in one token), then a who-am-I question; right if the answer gives the name as written, or respelt (a lonsum letter in full or the other way round, a final ꯥ left off or added), and each other answer sorted (another trained name, the name cut short, "you have not told me", its own name) (`eval_told.py`) |

## Running

```
pilots/setup.sh            # llama.cpp, v4 weights and app file, BPCC, v4's SFT rows (~10 GB)
pilots/make_data.sh        # test_T1 and train_A..S into $PILOT_OUT (same seeds, same files every time)
pilots/run_arm.sh v4
pilots/run_arm.sh loraB "$PILOT_OUT/train_B.jsonl"
python pilots/summarize.py
python pilots/paired.py v4 loraA loraB   # reworded MayekQA question by question, with a sign test
python pilots/paired.py --set think v4 loraA loraD   # also --set qa, --set read, --set names, --set web
python pilots/writing_step.py v4 loraA loraD          # answers right in English but lost in Mayek
# with the arm's llama-server up (after its think test is scored): translate those English answers
python pilots/translate_step.py generate http://127.0.0.1:8090 loraD
python -m bench.mayekqa score "$PILOT_OUT/translate_loraD.jsonl"
python pilots/translate_step.py compare v4 loraD      # thinking against translating, question by question
python pilots/eval_dose.py compare $PILOT_OUT/dose_v4.json $PILOT_OUT/dose_loraI.json   # word by word, per dose
# v4 on the dose test's words under other decoding: llama.cpp settings on and off (server up), then bf16 greedy and beams
python pilots/eval_decoding.py server http://127.0.0.1:8090 $PILOT_OUT/decoding_server_v4.json
python pilots/eval_decoding.py hf $PILOT_OUT/decoding_hf_v4.json
# how likely v4's full weights find the right word, against the word the apps' file wrote
python pilots/probe.py $PILOT_OUT/dose_v4.json alone $PILOT_OUT/probe_v4.json
# other GGUF files of v4 (served one at a time): the apps' settings only, then speed, then word by word
python pilots/eval_decoding.py server http://127.0.0.1:8090 $PILOT_OUT/quant_Q8_0.json --only app
python pilots/eval_decoding.py speed http://127.0.0.1:8090 v4-Q8_0 $PILOT_OUT/quant_speed.json
python pilots/eval_decoding.py compare $PILOT_OUT/decoding_server_v4.json:app $PILOT_OUT/quant_Q8_0.json
# a Q4_K_M with an importance matrix from v4's held-out chat rows ($LLAMA/build/bin, targets llama-imatrix
# and llama-quantize; the matrix used is results/pilots/v4-imatrix.gguf)
python pilots/calib_text.py ${SFT_V4%.jsonl}.val.jsonl calib.txt
llama-imatrix -m v4-Q8_0.gguf -f calib.txt -o v4-imatrix.gguf -c 512 -b 512 --chunks 100 --no-ppl --parse-special
llama-quantize --imatrix v4-imatrix.gguf v4-bf16.gguf v4-Q4_K_M-imatrix.gguf Q4_K_M
# a file's dose test (eval_dose.py URL v4q8 ...) against the apps' file: all doses, and chrF++ with a bootstrap
python pilots/eval_dose.py totals $PILOT_OUT/dose_v4.json $PILOT_OUT/dose_v4q8.json
python pilots/paired.py --cats behaviour,taught v4 v4q8 v4q4im   # MayekQA-para's identity and taught questions
# what a file keeps of v4's training: the 282 Mayek seed questions as trained, then reworded (server up)
python pilots/eval_seed.py http://127.0.0.1:8090 v4q8 $PILOT_OUT/seed_v4q8.json
python pilots/eval_seed.py http://127.0.0.1:8090 v4q8 $PILOT_OUT/seedrw_v4q8.json --reworded
python pilots/eval_seed.py compare $PILOT_OUT/seed_v4.json $PILOT_OUT/seed_v4q8.json
# arms K and M: the user's name against the assistant's (train_K.jsonl, train_M.jsonl), and their test (server
# up, any adapter; run again on an older results file, it asks only the questions the file lacks)
python pilots/make_contrast_pilot.py K
python pilots/make_contrast_pilot.py M
python pilots/eval_contrast.py http://127.0.0.1:8090 loraM $PILOT_OUT/contrast_loraM.json
python pilots/eval_contrast.py compare $PILOT_OUT/contrast_loraK.json $PILOT_OUT/contrast_loraM.json
# arms L and N: small talk told apart (train_L.jsonl from train_K, train_N from train_M), and its test (server up,
# any adapter)
python pilots/make_casual_pilot.py L
python pilots/make_casual_pilot.py N
python pilots/eval_casual.py http://127.0.0.1:8090 loraN $PILOT_OUT/casual_loraN.json
python pilots/eval_casual.py compare $PILOT_OUT/casual_loraM.json $PILOT_OUT/casual_loraN.json
# arm O: v5's own seed rows in place of v4's (a v5 build without the glossary drill, then train_O.jsonl)
python -m data_pipeline.build_chat --base $MM_DATA/sft/sft_v3_nollama.jsonl --out $PILOT_OUT/sft_v5_O.jsonl \
  --reword 0.5 --seed-think --pivot-frac 0.4 --contrast 96 --casual 112 --fix-spelling
python pilots/make_v5_pilot.py O
# arm Q: O with a quarter of its questions in the web spelling (a second v5 build, with --web-spelling 0.25)
python -m data_pipeline.build_chat --base $MM_DATA/sft/sft_v3_nollama.jsonl --out $PILOT_OUT/sft_v5_Q.jsonl \
  --reword 0.5 --seed-think --pivot-frac 0.4 --contrast 96 --casual 112 --fix-spelling --web-spelling 0.25
python pilots/make_v5_pilot.py Q
# arm R: O + its seed rows asked in the other register (made from O's own rows)
python pilots/make_v5_pilot.py R
# arm S: O + Q's retyped questions as new rows (made from O's and Q's own rows)
python pilots/make_v5_pilot.py S
# arm T: O + R's twins + S's twins
python pilots/make_v5_pilot.py T
# arm U: T + each name dialog 16 times more, with names only the training uses
python pilots/make_v5_pilot.py U
# control W: T + 128 of its own rows again, so U's order with nothing new
python pilots/make_v5_pilot.py W
# arm Y: V's rare-name told rows, every name question after each way of giving the name
python pilots/make_v5_pilot.py Y
# the told-name test (server up, any adapter): 25 names no training row tells, in each way of giving a name
python pilots/eval_told.py http://127.0.0.1:8090 loraU $PILOT_OUT/told_loraU.json
python pilots/eval_told.py compare $PILOT_OUT/told_loraT.json $PILOT_OUT/told_loraU.json
python pilots/eval_told.py http://127.0.0.1:8090 loraU $PILOT_OUT/told_rare_loraU.json --rare   # 40 rare names
# the rule docs/PLAN_4B.md set for the told rows: control first, then the arms
python pilots/told_rule.py W U V Y   # --dir results/pilots reads the copies in the repo
# arm J (make_drill_pilot.py: A's rows and the whole glossary, eight drills a word), and the rule set for it
python pilots/eval_dose.py drill $PILOT_OUT/dose_loraA.json $PILOT_OUT/dose_loraJ.json $PILOT_OUT/drill_words.json
python pilots/drill_rule.py A J
# an importance matrix that also reads the seed's conversations
python pilots/calib_text.py ${SFT_V4%.jsonl}.val.jsonl calib2.txt --seed-rows $SFT_V4
# the GPU notebook's second pass (stage 3b): the pilots' kinds of rows in arm Y's numbers from a model's own
# v5 file, one LoRA pass, merged (on a GPU, lora_train.py runs there)
python pilots/make_topup.py $MM_DATA/sft/sft_v5.jsonl topup.jsonl
python pilots/lora_train.py --model <SFT model> --train topup.jsonl --out lora_top --merge <merged model dir>
```

`run_all.sh` does all of it, every test on every arm, in about two days on 4 cores. Paths are set in
`env.sh` and can be overridden from the environment. MayekQA scoring back-translates answers with
IndicTrans2: point `IT2PKGS` at its packages if they are not installed in the main environment.

Results so far are in `results/pilots/`.
