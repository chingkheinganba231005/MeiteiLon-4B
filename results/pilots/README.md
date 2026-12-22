# Pilot results

LoRA arms on MeiteiLon-2B v4, run on a 4-core CPU (see `pilots/README.md` for what each arm and test is).
Arms A and B, the wording arms, finished on 2026-12-22. C, D and E are still running.

| arm | T1 as written | T1 reworded | T1 mistyped | T1 same, reworded | T1 same, mistyped | MayekQA know. | MayekQA behav. | para know. | para behav. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v4 | 20.46 | 19.6 | 18.69 | 38.93 | 33.24 | 11.4 | 70.0 | 10.2 | 64.7 |
| A | 19.29 | 18.31 | 17.13 | 41.29 | 33.56 | 15.2 | 70.0 | 10.2 | 70.6 |
| B | 18.76 | 18.57 | 17.83 | **45.0** | **37.51** | 14.3 | 70.0 | **12.5** | 64.7 |

T1 columns are chrF++: the first three against the answer v4 was trained on, the "same" columns against the
arm's own answer to the question as written. MayekQA columns are percentages (`pilots/summarize.py`).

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

## Files

`t1_<arm>.json` (summary and every answer), `mayekqa_<arm>.scored.jsonl` and
`mayekqa_para_<arm>.scored.jsonl` (each answer, its back-translation and score),
`mayekqa_scores_<arm>.json` and `mayekqa_para_scores_<arm>.json` (totals).
