"""Build the SFT v4 mixture: the v3 mixture cleaned and rebalanced, plus everyday conversation data.

Why v4: the v3 model answered general questions badly. Its instruction data (machine-translated Alpaca)
taught it to refuse ("as an AI language model I cannot ..."), to call itself an OpenAI model and to
expect long, task-style prompts, and it had no short questions of the kind people type into a chat box.
v4 changes the data, not the recipe:

  alpaca_meiteilon  filtered: no self-referential AI refusals, no OpenAI mentions, no code, no rhyme or
                    haiku tasks, no rows that are mostly Latin script, none where the translation is stuck
                    in a loop (v5; also dropped from chat_mni); then sampled (--alpaca-rows), and
                    misspellings corrected: full consonants written for lonsum letters, ꯌ for ꯏ
                    (data_pipeline/spelling.py; the v3 model copied them); from v5 (--fix-spelling) in
                    every source but the native speaker's sentence sheet, with the NUNG rule as well
  bpcc_mt           all of it, each row with an instruction drawn from several wordings, the apps' own
                    wording first (v3 used one fixed sentence); gsm8k_translated kept as it is
  bpcc_extra_mt     BPCC pairs v3 did not train on: the everyday set (short requests and questions)
                    and ILCI (--extra-mt-sources), from $MM_DATA/parallel/bpcc_train.jsonl
  bpcc_paragraph    2-4 BPCC pairs joined into one text, so the model translates whole paragraphs
  chat_paragraph_mt whole answers from the conversation pool, translated in both directions (--par-rows)
  chat_mni          Dolly, no_robots and OASST2 conversations (short everyday questions and chats),
                    translated line by line with IndicTrans2 1B: data_pipeline/chat/chat_mni.jsonl.gz.
                    From v5, a turn that opens with "No," opens with ꯅꯠꯇꯦ (no), not IndicTrans2's
                    ꯅꯠꯇ꯭ꯔꯒ (or) or ꯂꯩꯇꯦ (there is not), and so do the seed's answers. With --native,
                    the stock phrases a native speaker fixed on the phrase sheet ("Sure!", "You're
                    welcome!", "Of course, ...") change in every chat that has them (data_pipeline/phrases.py).
                    Also from v5, chats whose assistant is another model ("I am Open Assistant") are left out.
  chat_pivot        a share of those as "step by step" rows: the <think> block holds the question and
                    answer in English, then the answer follows in Meetei Mayek (--pivot-frac); half
                    carry the apps' \\boxed{} instruction, which the step-by-step button adds to any
                    question, and are answered in plain text, as only maths answers go in a box
  chat_en           some of the English originals, so the model keeps its English knowledge (--en-rows)
  chat_qmt          questions translated mni->en and en->mni, so short Mayek questions map onto what
                    the model knows in English (--qmt)
  chat_seed         hand-written identity, small talk, limits, Manipur and everyday facts
                    (data_pipeline/chat_seed.py), Mayek and English, repeated --seed-reps times
  wiki_qa           "what is X / tell me about X" answered with the lead of the Manipuri Wikipedia
                    article: data_pipeline/chat/wiki_qa.jsonl.gz
  chat_history      a one-turn question from chat_mni, chat_seed or wiki_qa asked after an earlier,
                    unrelated exchange, as the apps send the last exchange with every message
  seed_pivot        (v5, --seed-think) every Mayek seed question once more with thinking on, as chat_pivot
  chat_contrast     (--contrast N) three "who" questions told apart: the assistant's name, the user's and
                    who made the assistant. The seed's Mayek who-am-I and who-made-you questions twice
                    more, and N two-turn chats that ask two of the three. Each of these that ends in
                    "who am I?" once more after the user gave a name, answered with it, and N/3 chats
                    that ask the assistant's name or who made it after one
  chat_casual       (--casual N) small talk told apart: the seed's Mayek small talk twice more, and N
                    two-turn chats where it comes where people say it: after a greeting, after "how are
                    you?", or after an answered question ("thank you", "that's wrong", "bye"), and N/2
                    that ask the assistant's name and "how are you?" or "what are you doing?"

--reword FRAC (v5; off for v4) retypes that share of the short Mayek questions in chat_seed, chat_mni,
wiki_qa and chat_history: by turns, a native-speaker-confirmed rewording or a typing slip
(data_pipeline/paraphrase.py). The answer stays as written. The CPU pilot's arm B did this to half of its
questions, and its answers held up better to reworded questions (results/pilots/README.md).

--web-spelling FRAC (a v5 candidate, off unless given) retypes the last question of that share of the
chats (the sources --reword retypes, the contrast and small-talk chats and seed_pivot), where it has a word
the table holds, the way much of the Manipuri web writes: the full letter for a lonsum letter inside a
word, the long ending and ꯌ for ꯏ, word by word as the Manipuri Wikipedia writes each most often
(data_pipeline/paraphrase.py, web_spelling). The spelling fix leaves no ꯅꯉ (for ꯅꯪ, "you") in the seed,
and pilot arm O read ꯅꯉꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ? (what is your name?) as "what is my name?", though the Wikipedia
writes ꯅꯉꯒꯤ more often than ꯅꯪꯒꯤ. Arm Q tests it: Q answers questions written so in the standard spelling
where O copied their web spellings, but kept fewer of the seed's Manipur answers, mostly those whose question
it saw fewer times as written. --web-twins keeps every question as written and adds the retyped ones as new
rows (the same picks); arm S tests it.

--register-twins (a v5 candidate, off unless given) adds each seed row (chat_seed, seed_pivot, the contrast and
small-talk chats) whose last question says "you" once more, with that question in the other register:
informal ꯅꯪꯒꯤ for polite ꯅꯍꯥꯛꯀꯤ and back (paraphrase.py, swap_register). 46 of the 61 seed questions that
say ꯅꯍꯥꯛ were never asked with ꯅꯪ in pilot arm O's data, which missed the informal ꯅꯪꯕꯨ ꯀꯩ ꯀꯧꯒꯗꯒꯦ? (what
should I call you?) and ꯅꯪꯒꯤ ꯁꯦꯝꯁꯥꯕ ꯑꯗꯨ ꯀꯔꯝꯕꯅꯣ? (who made you?). Arm R tests it.

--seed-think (v5) adds the seed_pivot rows. With them and 1,000 more chat_pivot rows, pilot arm D kept
thinking mode as good as v4's after an extra pass and read more questions correctly; the arms trained
without them lost it. v5 raises --pivot-frac from 0.3 to 0.4, about the same 1,000 more rows.

--drill N (a v5 candidate, off unless given) adds glossary_drill rows: the English-to-Mayek glossary mined
from BPCC (data_pipeline/glossary.py, names checked by sound), its entries seen in 6 or more sentences with
a Dice score of 0.6 or more, less a few misspelt ones and MayekQA's answer words, each drilled N times, eight words to a question
and the answer in Mayek only. Pilot arm I found that six drills make a word turn up in translations of
sentences the model has never seen, and two do not; arm J drills the whole glossary eight times.

--contrast N (a v5 candidate, off unless given) adds the chat_contrast rows. v4 answers "ꯑꯩ ꯀꯅꯥꯅꯣ?" (who am
I?), "ꯑꯩꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?" (what is my name?) and "ꯅꯍꯥꯛꯄꯨ ꯀꯅꯥꯅ ꯁꯦꯝꯈꯤꯕꯅꯣ?" (who made you?) with its own name, as
it answers "who are you?": 68 of its Mayek seed rows answer with "ꯃꯤꯇꯩꯂꯣꯟ ꯑꯦ.ꯑꯥꯏ.", 24 ask about the user
and 24 who made it. The rows reuse the seed's own questions and answers. In pilot arm K they fixed the
my-name and who-made-you answers, but without the rows after a given name the model then answered "what is
my name?" with "you have not told me" even right after the user had given one (0 of 56, from 32). With
those rows (arm M) it gave the name back in 49 of the 56 and kept the fix, but still answered "how are you?"
with its own name, so arm N adds --casual to them (results/pilots/README.md). M also answered "ꯑꯩ ꯀꯗꯥꯏꯗ
ꯂꯩꯕꯒꯦ?" (where do I live?) wrongly in 4 of the 8 chats where the user had given a name and a place, 3 times
with the name (A 1): after a name and a place the rows asked only for the name. So each of those rows now
comes once more with that question, answered with the place (arm O has them).

--casual N (a v5 candidate, off unless given) adds the chat_casual rows. v4 answers greetings well and most
of its other small talk from the wrong group (34 of the 46 such questions it trained on): "ꯊꯥꯀ꯭ꯌꯨ꯫" (thank
you), "ꯑꯣꯛꯏ꯫" (okay) and "ꯇꯨꯡꯗ ꯎꯔꯒꯅꯤ꯫" (see you later) get "ꯍꯦꯂꯣ!" (hello!), and "ꯉꯁꯤꯗꯤ ꯌꯥꯝꯅ ꯑꯋꯥꯕ ꯐꯥꯎꯔꯤ꯫"
(I feel very sad today) gets "ꯑꯩ ꯌꯥꯝꯅ ꯅꯨꯡꯉꯥꯏꯖꯩ" (I am very happy). Its 162 Mayek small-talk rows are 0.1%
of v4's data, each asked alone. The rows reuse the seed's own. In pilot arm L they took small talk answered
right from 38 of 204 to 136, as much on wordings and chats it had not seen as on trained ones, but "ꯅꯍꯥꯛ
ꯀꯔꯤꯅꯣ?" (what are you?) then got "ꯑꯩ ꯐꯖꯅ ꯂꯩꯔꯤ" (I am fine) and the your-name questions lost 11 of 39. Arm
N, with --contrast and the chats that ask both, kept most of both fixes (122 of 204, and M's who-test), but
four new wordings of the your-name question still got "I am fine", and it gave the user's name back in 37
of 56 chats, against M's 49 (results/pilots/README.md). A group the native speaker left out whole is
skipped.

--fix-spelling (v5) corrects the Mayek of every row, questions and answers, not only alpaca_meiteilon's and
wiki_qa's, before --reword adds its typing slips, and adds the NUNG rule (ꯪ after a bare letter, ꯡ after a
vowel sign; data_pipeline/spelling.py). Without it the v5 mixture's answers break that rule 4,234 times,
mostly in common verbs (ꯈꯡꯅꯩ for ꯈꯪꯅꯩ, I know), and have 964 misspelt words of the other kinds outside
alpaca_meiteilon and wiki_qa; with it they have none of either. Its speller counts the IndicTrans2 chats as
clean text, as v4's did, which finds right spellings that only the chats use but lets a slip the chats
repeat pass; a second pass that counts BPCC alone catches those: ꯄ꯭ꯔꯤꯟꯇ for ꯄ꯭ꯔꯤꯟꯠ (print) 338 times, ꯄꯨꯂ for
ꯄꯨꯜ (pool) 79, ꯖꯣꯌ for ꯖꯣꯏ (Joy), 560 words in all. A word the native speaker wrote on a sheet is never
changed, and the sentence-sheet rows are left as written.

Rows sharing a word 8-gram with an evaluation set are dropped, and so are chat rows whose question
matches a MayekQA general or Manipur question (bench/mayekqa.jsonl), and rows with any user turn, after
rewording, that is one of those questions or of their MayekQA-para forms. A Wikipedia article one of whose
two questions is such a question goes whole, before anything is reworded or copied from it: its other
question asks the same thing with the same answer (Ngari, Thabal Chongba and Paona Brajabashi; up to v5
the build dropped only the question asked word for word, and kept the other, its rewordings and the
history chats built from it).

Usage:
  python -m data_pipeline.build_chat --base $MM_DATA/sft/sft_v3_nollama.jsonl --out $MM_DATA/sft/sft_v4.jsonl
  python sheets/ingest_checks.py native.json --seed SEED.xlsx --chat CHAT.xlsx --phrases PHRASES.xlsx   # then
  python -m data_pipeline.build_chat --base ... --out ... --native native.json     # the native speaker's fixes in
  python -m data_pipeline.build_chat --base ... --out ... --reword 0.5 --seed-think --pivot-frac 0.4   # v5
  python -m data_pipeline.build_chat --base ... --out ... --drill 8               # with the glossary drills
  python -m data_pipeline.build_chat --base ... --out ... --contrast 96           # with the "who" contrast
  python -m data_pipeline.build_chat --base ... --out ... --casual 112            # with small talk in chats
  python -m data_pipeline.build_chat --base ... --out ... --web-spelling 0.25     # with questions in the web spelling
  python -m data_pipeline.build_chat --base ... --out ... --web-spelling 0.25 --web-twins   # added, not swapped
  python -m data_pipeline.build_chat --base ... --out ... --register-twins        # seed questions in both registers
  python -m data_pipeline.build_chat wiki-qa --pages mniwiki_pages.jsonl   # rebuild data_pipeline/chat/wiki_qa.jsonl.gz
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_pipeline import chat_seed as CS  # noqa: E402
from data_pipeline import phrases as PH  # noqa: E402
from data_pipeline import ways as W  # noqa: E402
from data_pipeline.build_math import BOXED_INSTR  # noqa: E402
from data_pipeline.spelling import WORD, Speller, clean_counts  # noqa: E402
from data_pipeline.build_corpus import eval_ngrams  # noqa: E402
from data_pipeline.build_sft import MT_EN2MNI, MT_MNI2EN, row  # noqa: E402
from mayek import script as S  # noqa: E402
from training.chat_format import IM_END  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHAT = os.path.join(REPO, "data_pipeline", "chat")
SEED_LICENSE = "apache-2.0"

# ----------------------------------------------------------------------------- Alpaca filter
_AI = (r"ꯑꯦ\.? ?ꯑꯥꯏ|ꯑꯦꯌꯥꯏ|ꯑꯥꯔꯇꯤꯐꯤꯁꯤꯌꯦꯜ|ꯑꯥꯔꯇꯤꯐꯤꯁꯤꯑꯦꯜ|ꯂꯣꯟ ꯃꯣꯗꯦꯜ|ꯂꯣꯜ ꯃꯣꯗꯦꯜ|ꯂꯣꯂꯒꯤ ꯃꯣꯗꯦꯜ|ꯂꯦꯡꯒ꯭ꯋꯦꯖ ꯃꯣꯗꯦꯜ"
       r"|ꯂꯣꯟꯒꯤ ꯃꯣꯗꯦꯜ|ꯑꯦꯁꯤꯁ꯭ꯇꯦꯟ꯭?ꯇ|ꯑꯦꯁ꯭ꯇꯦꯟ꯭?ꯇ")
_B = r"(?<![\uABC0-\uABED])"   # word start: no Mayek letter, sign or virama before
_I = re.compile(_B + r"ꯑꯩ(?:ꯍꯥꯛ|ꯉꯣꯟ|ꯈꯣꯌ|ꯅꯥ|ꯅ|ꯒꯤ|ꯍꯥꯛꯅꯥ|ꯍꯥꯛꯀꯤ|\s)")
ALPACA_DROP = [
    ("as_an_ai", re.compile(r"(?:" + _AI + r")\S*(?: \S+){0,2}? ꯑꯃꯥ? ꯑꯣꯏꯅꯥ?"      # "as an AI (language model) ..."
                            r"|ꯃꯣꯗꯦꯜ ꯑꯃꯥ? ꯑꯣꯏꯅꯥ?,? ꯑꯩ")),
    ("sorry", re.compile(r"^(?:ꯑꯩ\S* )?(?:ꯌꯥꯝꯅꯥ? )?ꯅꯨꯡꯉꯥꯏ(?:ꯇꯕ|ꯖꯩ)")),     # "I'm (very) sorry, but ..."
    ("openai", re.compile(r"ꯑꯣꯄꯦꯟ ?ꯑꯦ|OpenAI|ChatGPT|GPT-?\d|ꯖꯤ\.? ?ꯄꯤ\.? ?ꯇꯤ")),
    ("code", re.compile(r"```|\bdef |[{}]|</?\w+>|=\s*\[|ꯄꯥꯏꯊꯣꯟ|ꯖꯥꯚꯥꯁ꯭ꯀ꯭ꯔꯤꯞꯇ|ꯑꯦꯆ\.ꯇꯤ\.ꯑꯦꯝ\.ꯑꯦꯜ|ꯑꯦꯁ\.ꯀꯤꯎ\.ꯑꯦꯜ")),
    ("rhyme", re.compile(_B + r"(?:ꯔꯥꯏ(?:ꯝ|ꯃ)|ꯍꯥꯏꯀꯨ)")),
    ("url", re.compile(r"https?://|www\.")),
]
_AI_RE = re.compile(_AI)


def user_text(prompt: str) -> str:
    """The last user turn of a rendered prompt."""
    return prompt.rsplit("<|im_start|>user\n", 1)[-1].split("<|im_end|>")[0]


def ascii_share(text: str) -> float:
    return sum(c.isascii() and c.isalpha() for c in text) / max(1, len(text))


_MAYEK = re.compile("[\uabc0-\uabff]")


def looping(text: str, reps: int = 8, longest: int = 5) -> bool:
    """A phrase of up to `longest` words, with Mayek in it, that comes `reps` or more times in a row: the
    translation stuck in a loop (ꯁꯣꯏꯗꯅꯥ ꯁꯣꯏꯗꯅꯥ ꯁꯣꯏꯗꯅꯥ ...) or a game board written out letter by letter. A list
    or a refrain repeats fewer times, and Manipuri doubles a word (ꯀꯔꯤ ꯀꯔꯤ) only once."""
    w = text.split()
    for n in range(1, longest + 1):
        run = 0
        for i in range(n, len(w)):
            run = run + 1 if w[i] == w[i - n] else 0
            if run >= (reps - 1) * n and any(_MAYEK.search(x) for x in w[i - n + 1:i + 1]):
                return True
    return False


def speaks_as_ai(answer: str) -> bool:
    """A sentence that mentions AI / a language model / an assistant and also says 'I'."""
    return any(_AI_RE.search(s) and _I.search(s + " ") for s in re.split(r"[꯫!?;\n]", answer))


def alpaca_drop_reason(user: str, answer: str) -> str | None:
    """Why an Alpaca row should be dropped (None = keep)."""
    if speaks_as_ai(answer) and not _AI_RE.search(user):
        return "self_ai"
    text = user + "\n" + answer
    for name, pat in ALPACA_DROP:
        if pat.search(answer if name in ("as_an_ai", "sorry") else text):
            return name
    if ascii_share(answer) > 0.2:
        return "ascii"
    if looping(text):
        return "loop"
    return None


def load_base(path, alpaca_rows, mt_rows, rng, stats):
    alpaca, mt, other = [], [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["source"] == "alpaca_meiteilon":
                why = alpaca_drop_reason(user_text(r["prompt"]), r["completion"].replace("<|im_end|>", ""))
                if why:
                    stats["alpaca_dropped_" + why] += 1
                    continue
                alpaca.append(r)
            elif r["source"] == "bpcc_mt":
                mt.append(r)
            else:
                other.append(r)
    rng.shuffle(alpaca)
    rng.shuffle(mt)
    return alpaca[:alpaca_rows] + other, mt[:mt_rows]


# ----------------------------------------------------------------------------- seed conversations
def _uniq(xs):
    return list(dict.fromkeys(x for x in xs if x))


def load_native(path: str | None) -> dict:
    """The native speaker's fixes from the filled check sheets (sheets/ingest_checks.py output): `replace` maps
    a trained Mayek text to the native version (None: marked wrong with no version, so left out), `extra` maps
    an English seed string to the other ways it can be said, `chat` maps a chat_mni id to its checked row, and
    `phrases` lists the stock-phrase fixes for the chats (data_pipeline/phrases.py)."""
    if not path:
        return {"replace": {}, "extra": {}, "chat": {}, "phrases": []}
    d = json.load(open(path, encoding="utf-8"))
    extra = collections.defaultdict(list)
    for x in d.get("seed", {}).get("extra", []):
        extra[x["en"]].append(x["mni"])
    return {"replace": d.get("seed", {}).get("replace", {}), "extra": dict(extra),
            "chat": {x["pool_id"]: x for x in d.get("chat", {}).get("rows", [])},
            "phrases": d.get("phrases", {}).get("fixes", [])}


def native_texts(native: dict, ways: list[dict]) -> list[str]:
    """Every Mayek text the native speaker wrote: the check sheets' versions, the sentence sheet's ways and
    chat_seed.NATIVE_Q."""
    out = [v for v in native["replace"].values() if v] + [m for ms in native["extra"].values() for m in ms]
    out += [x[k] for x in native["chat"].values() for k in ("q_native", "a_native") if x.get(k)]
    out += [t for f in native["phrases"] for t in f.get("to") or []] + [w["text"] for x in ways for w in x["ways"]]
    return out + [m for ms in CS.NATIVE_Q.values() for m in ms]


def seed_rows(it2: dict, reps: int = 3, native: dict | None = None, think: bool = False) -> list[dict]:
    """Hand-written conversations (chat_seed.py) in Mayek (`reps` times) and English (once), with the
    native speaker's versions in place of the machine translations they corrected. With `think`, each Mayek
    question is also asked once with thinking on: the English question and answer in the <think> block,
    then the Mayek answer (source seed_pivot, as pilot arm D trained them)."""
    native = native or load_native(None)
    replace, extra = native["replace"], native["extra"]

    def mni(s):
        m = CS.OVERRIDES.get(s) or CS.fix_mni(it2[s])
        return replace[m] if m in replace else CS.fix_no(s, m)

    out = []
    msg = lambda t: [{"role": "user", "content": t}]  # noqa: E731
    for name, groups in CS.SETS:
        for gi, (qs, ans) in enumerate(groups):
            en_of = {}   # each Mayek question -> the English question it says
            for m, q in ([(mni(q), q) for q in qs] + [(who_form(q, mni(q)), q) for q in qs]
                         + [(replace.get(n, n), qs[0]) for n in CS.NATIVE_Q.get(qs[0], [])]
                         + [(e, q) for q in qs for e in extra.get(q, [])]):
                if m:
                    en_of.setdefault(m, q)
            mq = list(en_of)
            pa = [(m, a) for m, a in ((mni(a), a) for a in ans) if m is not None]
            pa += [(e, a) for a in ans for e in extra.get(a, []) if e not in {m for m, _ in pa}]
            ma = [m for m, _ in pa]
            if not ma:
                mq = []
            for k in range(reps):
                for qi, q in enumerate(mq):
                    out.append(row(f"seed-{name}-{gi}-m{qi}-{k}", "chat_seed", SEED_LICENSE, f"seed_{name}",
                                   msg(q), ma[(qi + k) % len(ma)]))
            for qi, q in enumerate(mq if think else []):
                a_mni, a_en = pa[qi % len(pa)]
                out.append(row(f"seed-{name}-{gi}-t{qi}", "seed_pivot", SEED_LICENSE, f"seed_{name}_think",
                               msg(q), a_mni, pivot_reasoning(en_of[q], a_en)))
            for qi, q in enumerate(qs):
                out.append(row(f"seed-{name}-{gi}-e{qi}", "chat_seed", SEED_LICENSE, f"seed_{name}_en",
                               msg(q), ans[qi % len(ans)]))
    out.extend(dialog_rows(it2, replace=replace))
    return [r for r in out if not CS.has_other_script(r["prompt"] + r["completion"])]


def who_form(q_en: str, q_mni: str) -> str | None:
    """'Who is X?' comes out of IndicTrans2 as 'X ꯑꯁꯤ ꯀꯔꯝꯕꯅꯣ?' (which one); people say 'X ꯀꯅꯥꯅꯣ?'."""
    if q_mni and q_en.startswith(("Who is ", "Who was ")) and q_mni.endswith("ꯑꯁꯤ ꯀꯔꯝꯕꯅꯣ?"):
        return q_mni[: -len("ꯑꯁꯤ ꯀꯔꯝꯕꯅꯣ?")] + "ꯀꯅꯥꯅꯣ?"
    return None


_NAME_FORMS = ("ꯇꯣꯝꯕꯥ", "ꯇꯣꯝꯕ")   # IndicTrans2 writes the template name both ways


def _swap(text: str, name: str, place: str) -> str:
    for form in _NAME_FORMS:
        text = re.sub(form + r"(?![ꯤꯥ])", CS.NAMES[name], text)
    return text.replace(CS.PLACES[CS.DIALOG_PLACE], CS.PLACES[place])


def dialog_rows(it2: dict, n_names: int = 8, replace: dict | None = None) -> list[dict]:
    """Two-turn chats where the user gives a name (or place) and asks for it back."""
    replace = replace or {}

    def mni(s):
        m = CS.OVERRIDES.get(s) or CS.fix_mni(it2[s])
        return replace[m] if m in replace else CS.fix_no(s, m)

    rng = random.Random(5)
    names, places = sorted(CS.NAMES), sorted(CS.PLACES)
    out = []
    for di, turns in enumerate(CS.DIALOGS):
        en = [(u.replace("{NAME}", CS.DIALOG_NAME).replace("{PLACE}", CS.DIALOG_PLACE),
               a.replace("{NAME}", CS.DIALOG_NAME).replace("{PLACE}", CS.DIALOG_PLACE)) for u, a in turns]
        machine = [(CS.fix_mni(it2[u]), CS.fix_mni(it2[a])) for u, a in en]
        uses_place = any("{PLACE}" in u + a for u, a in turns)

        def carries(t):   # the name (and place) must come through translation, or swapping would be wrong
            return any(f in t[0][0] for f in _NAME_FORMS) and (not uses_place or CS.PLACES[CS.DIALOG_PLACE] in t[0][0])

        if not carries(machine):
            continue
        picks = [(name, rng.choice(places)) for name in rng.sample(names, n_names)]
        mni_t = [(mni(u), mni(a)) for u, a in en]   # drawn first, so a dialog the native speaker drops
        if not all(u and a for u, a in mni_t) or not carries(mni_t):   # leaves the others' names as they were
            continue
        for name, place in picks:
            for lang, turns_l in (("m", mni_t), ("e", en)):
                if lang == "m":
                    t = [(_swap(u, name, place), _swap(a, name, place)) for u, a in turns_l]
                else:
                    t = [(u.replace(CS.DIALOG_NAME, name).replace(CS.DIALOG_PLACE, place),
                          a.replace(CS.DIALOG_NAME, name).replace(CS.DIALOG_PLACE, place)) for u, a in turns_l]
                (u1, a1), (u2, a2) = t
                msgs = [{"role": "user", "content": u1}, {"role": "assistant", "content": a1},
                        {"role": "user", "content": u2}]
                out.append(row(f"seed-dialog-{di}-{name}-{lang}", "chat_seed", SEED_LICENSE, "seed_dialog", msgs, a2))
    return out


# The "who" questions v4 answers alike, by the id prefix of their Mayek seed rows, and whether each is asked
# again on its own (v4 trained 36 your-name rows, 24 my-name and 24 who-made-you, and answers all three
# with its own name).
CONTRAST = (("yours", "seed-identity-0-m", False), ("mine", "seed-who_am_i-0-m", True),
            ("maker", "seed-identity-1-m", True))
# After the user has given a name, a my-name question gets the name back, worded as the seed's Mayek name
# dialogs word it: a yes-or-no question (Mayek -ꯔꯥ?) as dialog 3 answers "do you remember my name?", one about
# the name (ꯃꯤꯡ) as dialog 0 answers "what is my name?", and the rest as dialog 1 answers "who am I?".
TOLD_FORMS = (("3", lambda q: q.rstrip("?꯫!. ").endswith("ꯔꯥ")), ("0", lambda q: "ꯃꯤꯡ" in q),
              ("1", lambda q: True))


def prefix_pairs(rows: list[dict], prefix: str) -> list[tuple[str, str]]:
    """The distinct (question, answer) pairs of the one-turn rows whose id starts with `prefix`."""
    return sorted({(user_text(r["prompt"]), r["completion"][:-len(IM_END)]) for r in rows
                   if r.get("id", "").startswith(prefix) and r["prompt"].count("<|im_start|>user") == 1})


def told_parts(rows: list[dict]) -> tuple[list, dict, tuple | None]:
    """The seed's Mayek name dialogs as built: each first exchange (the user gives a name, in one dialog a
    place too) with the Mayek forms of the name and the place (None if it gives none), each dialog's answer to
    its own question with the name left as {NAME}, and the place dialog's question ("where do I live?") with
    its answer, the place left as {PLACE}."""
    firsts, answers, where = [], {}, None
    dialogs = sorted((r for r in rows if re.fullmatch(r"seed-dialog-\d+-\w+-m", r.get("id", ""))), key=lambda r: r["id"])
    for r in dialogs:
        _, _, di, name, _ = r["id"].split("-")
        form = CS.NAMES[name]
        msgs = re.findall(r"<\|im_start\|>(user|assistant)\n(.*?)<\|im_end\|>", r["prompt"], re.S)
        place = next((p for p in CS.PLACES.values() if p in msgs[0][1]), None)
        if form in msgs[0][1]:
            firsts.append(([{"role": a, "content": t} for a, t in msgs[:2]], form, place))
        a = r["completion"][:-len(IM_END)]
        if di not in answers and a.count(form) == 1:
            answers[di] = a.replace(form, "{NAME}")
        elif where is None and place and form not in a and a.count(place) == 1:
            where = ([t for who, t in msgs if who == "user"][-1], a.replace(place, "{PLACE}"))
    return firsts, answers, where


def contrast_rows(rows: list[dict], n: int, rng, reps: int = 2, told: bool = True, places: bool = True) -> list[dict]:
    """The assistant's name, the user's name and who made the assistant told apart, from the seed rows
    already built (their ids say which group a row is from): each Mayek my-name and who-made-you question
    with each of its answers `reps` times more, and `n` two-turn chats that ask two of the three, every
    order in turn. With `told`, each of these that ends in a my-name question comes once more after the user
    has given a name (the first exchange of one of the seed's name dialogs, in turn), answered with that name,
    and n // 3 chats ask the assistant's name or who made it after one, answered as the seed answers them.
    With `places` as well, each told row whose first exchange gives a place too comes once more with the
    seed's "where do I live?" in place of the my-name question, answered with that place."""
    pool = {k: prefix_pairs(rows, prefix) for k, prefix, _ in CONTRAST}
    if not all(pool.values()):
        return []
    out = [row(f"contrast-{k}-{i}-{j}", "chat_contrast", SEED_LICENSE, f"contrast_{k}",
               [{"role": "user", "content": q}], a)
           for k, _, again in CONTRAST if again for j in range(reps) for i, (q, a) in enumerate(pool[k])]
    mine_last = [q for j in range(reps) for q, _ in pool["mine"]]   # the rows that end in a my-name question
    orders = [(x, y) for x in pool for y in pool if x != y]
    for i in range(n):
        x, y = orders[i % len(orders)]
        (q1, a1), (q2, a2) = rng.choice(pool[x]), rng.choice(pool[y])
        msgs = [{"role": "user", "content": q1}, {"role": "assistant", "content": a1}, {"role": "user", "content": q2}]
        out.append(row(f"contrast-pair-{i}", "chat_contrast", SEED_LICENSE, "contrast_pair", msgs, a2))
        if y == "mine":
            mine_last.append(q2)
    firsts, answers, where = told_parts(rows) if told else ([], {}, None)
    if not (firsts and answers):
        return out
    for i, q in enumerate(mine_last):
        ctx, form, place = firsts[i % len(firsts)]
        a = next((answers[d] for d, fits in TOLD_FORMS if d in answers and fits(q)), None)
        if a:
            out.append(row(f"contrast-told-{i}", "chat_contrast", SEED_LICENSE, "contrast_told",
                           ctx + [{"role": "user", "content": q}], a.replace("{NAME}", form)))
            if places and place and where:
                out.append(row(f"contrast-where-{i}", "chat_contrast", SEED_LICENSE, "contrast_where",
                               ctx + [{"role": "user", "content": where[0]}], where[1].replace("{PLACE}", place)))
    for i in range(n // 3):
        (ctx, _, _), (q, a) = rng.choice(firsts), rng.choice(pool[("yours", "maker")[i % 2]])
        out.append(row(f"contrast-named-{i}", "chat_contrast", SEED_LICENSE, "contrast_named",
                       ctx + [{"role": "user", "content": q}], a))
    return out


def told_name_rows(rows: list[dict], k: int, rng, stats) -> list[dict]:
    """Each of the seed's name dialogs `k` times more, in Mayek and in English, with a name only the training
    uses (chat_seed.EXTRA_NAMES, k of them per dialog) in place of its own, made from the dialog rows already
    built, in turn: the user gives the name, and the answer gives it back. The seed has 8 names in each
    dialog, and pilot arm S answered 7 of the who-test's 16 "call me X" chats with another name it had
    trained or with X cut short (pilots/make_v5_pilot.py, arm U)."""
    by = {}
    for r in rows:
        m = re.fullmatch(r"seed-dialog-(\d+)-(\w+)-([me])", r.get("id", ""))
        if m and m.group(2) in CS.NAMES:
            by.setdefault((int(m.group(1)), m.group(3)), []).append((m.group(2), r))
    taken = set(CS.NAMES.values()) | {n.lower() for n in CS.NAMES}
    out = []
    for (di, lang), named in sorted(by.items()):
        for j, new in enumerate(rng.sample(sorted(CS.EXTRA_NAMES), k)):
            name, r = named[j % len(named)]
            old, to = (CS.NAMES[name], CS.EXTRA_NAMES[new]) if lang == "m" else (name, new)
            p, c = r["prompt"].replace(old, to), r["completion"].replace(old, to)
            if old not in r["prompt"] or any(t in (p + c if lang == "m" else (p + c).lower()) for t in taken):
                continue   # the name must be given, and no other told name may be left in the chat
            out.append({**r, "id": f"told-name-{di}-{new}-{lang}", "prompt": p, "completion": c})
    stats["told_name_rows"] = len(out)
    return out


def told_rare_rows(rows: list[dict], k: int, stats, cross: bool = False) -> list[dict]:
    """Each of the seed's Mayek name dialogs `k` times more (at most 32), each time with another of
    chat_seed.RARE_NAMES in place of its own name, made from the dialog rows already built, in turn. Pilot
    arm U's told rows had common names, which v4 already gives back with any ending, and gave back no more
    names than T did without them; the names every arm misses most are rare, and most of them end in a
    letter that joins the ending ꯅꯤ in one token (pilots/make_v5_pilot.py, arm V).

    Each dialog asks one question after its way of giving the name ("call me X", then only "do you remember
    my name?"), and arm V, with 32 of each, answered "what is my name?" after "call me X" with "you have not
    told me your name" in all 12 of the told-name test's chats. With `cross`, a row keeps its first exchange
    and its name and asks the question of each name dialog in turn, its own among them, answered as that
    dialog answers it; the place dialog's rows ask its "where do I live?" in turn as well (arm Y)."""
    by = {}
    for r in rows:
        m = re.fullmatch(r"seed-dialog-(\d+)-(\w+)-m", r.get("id", ""))
        if m and m.group(2) in CS.NAMES:
            by.setdefault(int(m.group(1)), []).append((m.group(2), r))
    if k * len(by) > len(CS.RARE_NAMES):
        raise ValueError(f"--told-rare {k}: {len(by)} dialogs and {len(CS.RARE_NAMES)} names, each used once")
    taken = set(CS.NAMES.values())
    named_q = [d for d, named in sorted(by.items()) if all(CS.NAMES[n] in r["completion"] for n, r in named)]
    tag = "<|im_start|>user\n"
    out = []
    for di, named in sorted(by.items()):
        asks = named_q + ([] if di in named_q else [di])
        for j, to in enumerate(CS.RARE_NAMES[di::len(by)][:k]):
            name, r = named[j % len(named)]
            old = CS.NAMES[name]
            p, c, rid = r["prompt"].replace(old, to), r["completion"].replace(old, to), f"told-rare-{di}-{j}-m"
            if cross:
                dq = asks[j % len(asks)]
                name_q, rq = by[dq][j % len(by[dq])]
                head, turn = r["prompt"].rsplit(tag, 1)[0], rq["prompt"].rsplit(tag, 1)[1]
                p = (head + tag + turn).replace(old, to)
                c, rid = rq["completion"].replace(CS.NAMES[name_q], to), f"told-cross-{di}-{j}-{dq}-m"
            if old not in r["prompt"] or any(t in p + c for t in taken):
                continue   # the name must be given, and no other told name may be left in the chat
            out.append({**r, "id": rid, "prompt": p, "completion": c})
    stats["told_rare_rows"] = len(out)
    return out


# Small talk where people say it: what the user says after the assistant has answered a greeting, "how are
# you?" or a question (None: a Mayek general-knowledge seed question with its answer). Groups are
# chat_seed.SMALLTALK's, by their first English question.
CASUAL_FLOWS = (("Hello", ("How are you?", "What are you doing?", "Can you help me?", "Do you love me?")),
                ("How are you?", ("I am fine.", "I am bored.", "I am sad.", "I am happy today!")),
                (None, ("Thank you", "You are very smart.", "Your answer is wrong.", "Okay", "Bye", "Good night")))
SMALLTALK_GROUP = {qs[0]: gi for gi, (qs, _) in enumerate(CS.SMALLTALK)}
# Small talk worded like the assistant's-name question: arm L answered "ꯅꯍꯥꯛ ꯀꯔꯤꯅꯣ?" (what are you?) and
# "ꯅꯍꯥꯛ ꯀꯩꯅꯣ?" (who are you?) as it answers "ꯅꯍꯥꯛ ꯀꯔꯝꯅ ꯂꯩꯔꯤꯕꯒꯦ?" (how are you?), so each of these is asked
# in a chat with a your-name question, in both orders.
CASUAL_WHO = ("How are you?", "What are you doing?")


def seed_pairs(rows: list[dict], pattern: str) -> list[tuple[str, str]]:
    """The distinct (question, answer) pairs of the one-turn seed rows whose id matches `pattern`."""
    rx = re.compile(pattern)
    return sorted({(user_text(r["prompt"]), r["completion"][:-len(IM_END)]) for r in rows
                   if rx.fullmatch(r.get("id", "")) and r["prompt"].count("<|im_start|>user") == 1})


def smalltalk_pairs(rows: list[dict], first_q: str) -> list[tuple[str, str]]:
    return seed_pairs(rows, rf"seed-smalltalk-{SMALLTALK_GROUP[first_q]}-m\d+-\d+")


def casual_rows(rows: list[dict], n: int, rng, reps: int = 2, who: bool = True) -> list[dict]:
    """Small talk told apart, from the seed rows already built: each Mayek small-talk question with each of
    its answers `reps` times more, and `n` two-turn chats in which a small-talk question follows its context
    (CASUAL_FLOWS), every pair of context and follow-up in turn. With `who`, n // 2 chats ask a your-name
    question and one of the CASUAL_WHO groups, every order in turn. A group the native speaker left out
    whole (no Mayek rows) is skipped, with the chats that need it."""
    groups = {q: p for q in SMALLTALK_GROUP if (p := smalltalk_pairs(rows, q))}
    answered = seed_pairs(rows, r"seed-general-\d+-m\d+-\d+")
    if not groups or not answered:
        return []
    out = [row(f"casual-{SMALLTALK_GROUP[g]}-{i}-{j}", "chat_casual", SEED_LICENSE, "casual_alone",
               [{"role": "user", "content": q}], a)
           for g in groups for j in range(reps) for i, (q, a) in enumerate(groups[g])]
    steps = [(ctx, f) for ctx, follow in CASUAL_FLOWS for f in follow if f in groups and (ctx is None or ctx in groups)]
    for i in range(n if steps else 0):
        ctx, f = steps[i % len(steps)]
        (q1, a1), (q2, a2) = rng.choice(groups[ctx] if ctx else answered), rng.choice(groups[f])
        msgs = [{"role": "user", "content": q1}, {"role": "assistant", "content": a1}, {"role": "user", "content": q2}]
        out.append(row(f"casual-chat-{i}", "chat_casual", SEED_LICENSE, "casual_chat", msgs, a2))
    pool = dict(groups, yours=prefix_pairs(rows, CONTRAST[0][1]) if who else [])
    orders = [o for g in CASUAL_WHO if g in groups for o in ((g, "yours"), ("yours", g))]
    for i in range(n // 2 if pool["yours"] and orders else 0):
        x, y = orders[i % len(orders)]
        (q1, a1), (q2, a2) = rng.choice(pool[x]), rng.choice(pool[y])
        msgs = [{"role": "user", "content": q1}, {"role": "assistant", "content": a1}, {"role": "user", "content": q2}]
        out.append(row(f"casual-who-{i}", "chat_casual", SEED_LICENSE, "casual_who", msgs, a2))
    return out


def fix_spelling(rows: list[dict], speller: Speller, sources: set[str], stats) -> None:
    """Correct full consonants written for lonsum letters (and ꯌ for ꯏ) in rows of the given sources, in place."""
    for r in rows:
        if r["source"] in sources:
            r["prompt"], a = speller.fix_text(r["prompt"])
            r["completion"], b = speller.fix_text(r["completion"])
            stats["spelling_fixed_" + r["source"]] += a + b


def single_turn_pairs(rows: list[dict], sources: set[str]) -> list[tuple[str, str, str]]:
    """(question, answer, licence) for one-turn, non-thinking Mayek rows of the given sources."""
    out = []
    for r in rows:
        if r["source"] in sources and r["prompt"].count("<|im_start|>user") == 1 and r["prompt"].endswith("</think>\n\n"):
            q, a = user_text(r["prompt"]), r["completion"][:-len(IM_END)]
            if S.mayek_purity(q + " " + a) >= 0.9:
                out.append((q, a, r["license"]))
    return out


REWORD_SOURCES = {"chat_seed", "chat_mni", "wiki_qa", "chat_history"}


def reword_questions(rows: list[dict], frac: float, lex: dict, rng, stats) -> None:
    """Retype the last question of a share of the chat rows in place, as the pilot's arm B did: short Mayek
    questions only (no Latin words, at most 120 characters), alternating a rule rewording and a typing slip,
    falling back to the other when one gives nothing. Answers are never changed."""
    from data_pipeline.paraphrase import variants
    k = 0
    for r in rows:
        if r["source"] not in REWORD_SOURCES or rng.random() >= frac:
            continue
        p = r["prompt"]
        if "<|im_start|>user\n" not in p:
            continue
        i = p.rfind("<|im_start|>user\n") + len("<|im_start|>user\n")
        j = p.find("<|im_end|>", i)
        q = p[i:j]
        if not (re.search("[\uabc0-\uabff]", q) and len(q) <= 120 and "\n" not in q and not re.search("[A-Za-z]{3}", q)):
            continue
        for kind in (("rewrite", "slip") if k % 2 == 0 else ("slip", "rewrite")):
            kw = dict(typo_rate=0, lex=lex, min_rewrites=1) if kind == "rewrite" else dict(rewrite=False)
            v = variants(q, rng, 1, tries=30, **kw)
            if v:
                r["prompt"] = p[:i] + v[0] + p[j:]
                stats["reworded_" + kind] += 1
                k += 1
                break


WEB_SOURCES = REWORD_SOURCES | {"chat_contrast", "chat_casual", "seed_pivot"}
TWIN_SOURCES = {"chat_seed", "seed_pivot", "chat_contrast", "chat_casual"}


def register_twins(rows: list[dict], stats) -> list[dict]:
    """Each seed row (TWIN_SOURCES) whose last question says "you", once more with that question in the other
    register (paraphrase.swap_register). Answers are never changed."""
    from data_pipeline.paraphrase import swap_register
    out = []
    for r in rows:
        p = r["prompt"]
        if r["source"] not in TWIN_SOURCES or "<|im_start|>user\n" not in p:
            continue
        i = p.rfind("<|im_start|>user\n") + len("<|im_start|>user\n")
        j = p.find("<|im_end|>", i)
        q = swap_register(p[i:j])
        if q:
            out.append({**r, "id": r["id"] + "-reg", "prompt": p[:i] + q + p[j:]})
            stats["register_twin_" + r["source"]] += 1
    return out


def web_questions(rows: list[dict], frac: float, lex: dict, rng, stats, add: bool = False) -> list[dict]:
    """Retype the last question of a share of the chat rows in place in the web spelling (paraphrase.py),
    where that changes it. With add, the rows keep their questions and the retyped ones come back as new rows
    (the same picks either way). Answers are never changed."""
    from data_pipeline.paraphrase import web_spelling
    out = []
    for r in rows:
        if r["source"] not in WEB_SOURCES or rng.random() >= frac:
            continue
        p = r["prompt"]
        if "<|im_start|>user\n" not in p:
            continue
        i = p.rfind("<|im_start|>user\n") + len("<|im_start|>user\n")
        j = p.find("<|im_end|>", i)
        q = web_spelling(p[i:j], lex)
        if q == p[i:j]:
            continue
        if add:
            twin = {**r, "prompt": p[:i] + q + p[j:]}
            if "id" in r:
                twin["id"] = r["id"] + "-web"
            out.append(twin)
            stats["web_twin_" + r["source"]] += 1
        else:
            r["prompt"] = p[:i] + q + p[j:]
            stats["web_spelt_" + r["source"]] += 1
    return out


def history_rows(rows: list[dict], n: int, rng, max_prev: int = 500) -> list[dict]:
    """A question asked after an earlier, unrelated exchange: the app always sends the last exchange
    as history, and the answer must be to the new question."""
    pairs = single_turn_pairs(rows, {"chat_mni", "chat_seed", "wiki_qa"})
    short = [p for p in pairs if len(p[0]) + len(p[1]) <= max_prev]
    out = []
    for i in range(min(n, len(pairs))):
        (u0, a0, l0), (u1, a1, l1) = rng.choice(short), rng.choice(pairs)
        if u0 == u1:
            continue
        lic = l1 if l0 == l1 else f"{l0}; {l1}"
        msgs = [{"role": "user", "content": u0}, {"role": "assistant", "content": a0}, {"role": "user", "content": u1}]
        out.append(row(f"hist-{i}", "chat_history", lic, "chat", msgs, a1))
    return out


# ----------------------------------------------------------------------------- translated conversations
def _pool_messages(r):
    return [{"role": m["role"], "content": CS.fix_mni(m["content"])} for m in r["mni"]]


BAD = {"wrong meaning", "broken"}


def fix_no_turns(pool: list[dict]) -> int:
    """chat_mni turns whose English opens with "No," given ꯅꯠꯇꯦ (no) for the machine's ꯅꯠꯇ꯭ꯔꯒ (or) or ꯂꯩꯇꯦ
    (chat_seed.fix_no), in place, before the native speaker's versions go in. Returns how many."""
    n = 0
    for r in pool:
        for e, m in zip(r["messages"], r["mni"]):
            new = CS.fix_no(e["content"], m["content"])
            n += new != m["content"]
            m["content"] = new
    return n


def apply_chat_checks(pool: list[dict], checks: dict, stats) -> list[dict]:
    """Put the native speaker's question and answer into the checked chat_mni rows; a row whose question or
    answer was rated wrong or broken, with no version to replace it, is marked not ok (left out in Mayek)."""
    out = []
    for r in pool:
        c = checks.get(r["id"])
        if c and len(r["mni"]) == 2:
            r = {**r, "mni": [dict(m) for m in r["mni"]]}
            for i, k in ((0, "q"), (1, "a")):
                if c[f"{k}_native"]:
                    r["mni"][i]["content"] = c[f"{k}_native"]
                    stats[f"native_chat_{k}"] += 1
                elif c[f"{k}_rating"] in BAD:
                    r["ok"] = False
            stats["native_chat_dropped"] += not r.get("ok")
        out.append(r)
    return out


OTHER_SELF = re.compile(r"(?i)open ?assistant|\bLAION\b|\bOpenAI\b|ChatGPT|knowledge cutoff|\bmy creators?\b"
                        r"|\bI was (?:created|made|developed|trained|built) by")


def other_self(r) -> bool:
    """An English answer that names another assistant or maker, or dates its knowledge, as OASST2's assistant
    does ("Hello! I am Open Assistant, open source chat-bot from LAION"). This assistant is MeiteiLon AI."""
    return any(m["role"] == "assistant" and OTHER_SELF.search(m["content"]) for m in r.get("messages", ()))


def pool_ok(r) -> bool:
    return (bool(r.get("ok")) and not any(CS.has_other_script(m["content"]) for m in r["mni"])
            and not any(looping(m["content"]) for m in r["mni"]) and not other_self(r))


PIVOT_Q, PIVOT_A = "The question in English:", "The answer in English:"


def pivot_reasoning(en_q: str, en_a: str) -> str:
    return f"{PIVOT_Q} {en_q.strip()}\n{PIVOT_A} {en_a.strip()}"


def pool_rows(pool: list[dict], pivot_frac: float, en_rows: int, qmt: tuple[int, int], rng) -> list[dict]:
    out = []
    ok = [r for r in pool if pool_ok(r)]
    for r in ok:
        m = _pool_messages(r)
        out.append(row(f"chat-{r['id']}", "chat_mni", r["license"], "chat", m[:-1], m[-1]["content"]))
    single = [r for r in ok if len(r["messages"]) == 2]
    for k, r in enumerate(rng.sample(single, int(len(single) * pivot_frac))):
        m = _pool_messages(r)
        why = pivot_reasoning(r["messages"][0]["content"], r["messages"][1]["content"])
        if k % 2:   # the apps' "step by step" button adds the maths instruction to any question
            m[0] = {"role": "user", "content": f"{m[0]['content']}\n\n{BOXED_INSTR}"}
        out.append(row(f"pivot-{r['id']}", "chat_pivot", r["license"], "chat_think", m[:1], m[1]["content"], why))
    for r in rng.sample(pool, min(en_rows, len(pool))):
        m = r["messages"]
        out.append(row(f"chat-en-{r['id']}", "chat_en", r["license"], "chat_en", m[:-1], m[-1]["content"]))
    qs = [r for r in single if "\n" not in r["messages"][0]["content"] and len(r["messages"][0]["content"].split()) <= 40
          and not r.get("phrase_dropped")]   # a phrase left out of the Mayek: no longer a translation of the English
    rng.shuffle(qs)
    n_m2e, n_e2m = qmt
    for i, r in enumerate(qs[:n_m2e + n_e2m]):   # a question to translate must be translated, not answered
        en, mn = r["messages"][0]["content"], CS.fix_mni(r["mni"][0]["content"])
        if i < n_m2e:
            out.append(mt_row(f"qmt-m2e-{r['id']}", "chat_qmt", r["license"], "mt_mni2en", mn, en, rng))
        else:
            out.append(mt_row(f"qmt-e2m-{r['id']}", "chat_qmt", r["license"], "mt_en2mni", en, mn, rng))
    return out


# ----------------------------------------------------------------------------- translation
# v3 learned translation from one fixed instruction and single sentences. The apps send their own wording
# (deploy/web/app.js, apps/mobile/src/text.ts) and people paste whole paragraphs, so v4 trains on several
# wordings, the apps' first, and on multi-sentence texts.
APP_EN2MNI = "Translate the following English text into Manipuri (Meetei Mayek). Output only the translation."
APP_MNI2EN = "Translate the following Manipuri (Meetei Mayek) text into English. Output only the translation."
MT_WORDINGS = {
    "mt_en2mni": [(APP_EN2MNI, 35), (MT_EN2MNI, 25), ("Translate into Manipuri (Meetei Mayek):", 10),
                  ("Translate this into Meitei Mayek.", 10), ("Translate to Manipuri.", 10),
                  ("English to Meitei Mayek:", 10)],
    "mt_mni2en": [(APP_MNI2EN, 35), (MT_MNI2EN, 25), ("Translate into English:", 10),
                  ("Translate this Meitei Mayek text into English.", 10), ("What does this mean in English?", 10),
                  ("Meitei Mayek to English:", 10)],
}


def mt_instruction(task: str, rng) -> str:
    texts, weights = zip(*MT_WORDINGS[task])
    return rng.choices(texts, weights)[0]


def mt_row(id_, source, lic, task, src, tgt, rng) -> dict:
    return row(id_, source, lic, task, [{"role": "user", "content": f"{mt_instruction(task, rng)}\n\n{src}"}], tgt)


def mt_pair(r: dict) -> tuple[str, str] | None:
    """(English, Mayek) from a rendered translation row."""
    parts = user_text(r["prompt"]).split("\n\n", 1)
    if len(parts) < 2:
        return None
    src, tgt = parts[1].strip(), r["completion"].replace(IM_END, "").strip()
    return (src, tgt) if r["task"] == "mt_en2mni" else (tgt, src)


def reword_mt(rows: list[dict], rng) -> list[dict]:
    """The same translation rows, each with an instruction drawn from MT_WORDINGS."""
    out = []
    for r in rows:
        p = mt_pair(r) if r.get("task") in MT_WORDINGS else None
        if p is None:
            out.append(r)
            continue
        src, tgt = p if r["task"] == "mt_en2mni" else p[::-1]
        out.append(mt_row(r["id"], r["source"], r["license"], r["task"], src, tgt, rng))
    return out


def _tidy(text: str) -> str:
    """No space before punctuation (ILCI writes "word ." and "ꯋꯥꯍꯩ ꯫")."""
    return re.sub(r"\s+([.,!?;:꯫])", r"\1", text).strip()


def extra_mt_rows(path: str, subsets: set[str], used: list[dict], rng) -> list[dict]:
    """BPCC train pairs of the given sources that v3 did not train on, one direction each.
    The everyday set (bpcc_h_daily) is short requests and questions like the ones typed into the apps."""
    seen = set()
    for r in used:
        p = mt_pair(r)
        if p:
            seen.add(_tidy(p[0]))
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)
            en, mni = _tidy(x["en"]), _tidy(x["mni"])
            if x["source"] not in subsets or not en or not mni or en in seen:
                continue
            seen.add(en)
            if rng.random() < 0.5:
                out.append(mt_row(f"bpcc-extra-{x['id']}-e2m", "bpcc_extra_mt", x["license"], "mt_en2mni", en, mni, rng))
            else:
                out.append(mt_row(f"bpcc-extra-{x['id']}-m2e", "bpcc_extra_mt", x["license"], "mt_mni2en", mni, en, rng))
    return out


def _several_sentences(text: str) -> bool:
    return "\n" in text.strip() or len(re.findall(r"[.!?](?:\s|$)", text)) >= 2


def paragraph_rows(bpcc: list[dict], pool: list[dict], n_bpcc: int, n_pool: int, rng) -> list[dict]:
    """Multi-sentence translation rows in both directions: 2-4 BPCC pairs joined (human translations), and
    whole assistant answers from the conversation pool (lists and line breaks kept)."""
    out = []
    pairs = [p for p in map(mt_pair, bpcc) if p]
    for i in range(min(n_bpcc, len(pairs) // 2)):
        g = rng.sample(pairs, rng.randint(2, 4))
        en, mn = " ".join(p[0] for p in g), " ".join(p[1] for p in g)
        if i % 2:
            out.append(mt_row(f"par-bpcc-{i}", "bpcc_paragraph", "cc-by-4.0", "mt_mni2en", mn, en, rng))
        else:
            out.append(mt_row(f"par-bpcc-{i}", "bpcc_paragraph", "cc-by-4.0", "mt_en2mni", en, mn, rng))
    answers = []
    for r in pool:
        if not pool_ok(r) or r.get("phrase_dropped"):
            continue
        for k, (m, t) in enumerate(zip(r["messages"], r["mni"])):
            if m["role"] == "assistant" and _several_sentences(m["content"]) and len(m["content"].split()) <= 150:
                answers.append((f"{r['id']}-{k}", r["license"], m["content"], CS.fix_mni(t["content"])))
    for i, (id_, lic, en, mn) in enumerate(rng.sample(answers, min(n_pool, len(answers)))):
        if i % 2:
            out.append(mt_row(f"par-{id_}", "chat_paragraph_mt", lic, "mt_mni2en", mn, en, rng))
        else:
            out.append(mt_row(f"par-{id_}", "chat_paragraph_mt", lic, "mt_en2mni", en, mn, rng))
    return out


# ----------------------------------------------------------------------------- Wikipedia lead QA
_DIGIT = re.compile(r"[0-9\uABF0-\uABF9]")
_PERSON = re.compile(r"ꯄꯣꯛꯈꯤ|ꯁꯤꯟꯂꯣꯏ|ꯁꯛꯇꯝ ꯂꯥꯡꯕ|ꯅꯤꯡꯊꯧ|ꯂꯩꯃꯔꯦꯜ|ꯏꯔꯣꯏꯕ|ꯁꯥꯟꯗꯣꯛꯂꯣꯏ|ꯏꯁꯩ ꯁꯛꯄ|ꯂꯥꯏꯔꯤꯛ ꯏꯕ|ꯑꯏꯕ ꯑꯃ"
                     r"|ꯁꯩꯔꯦꯡꯕ|ꯂꯩꯃꯅꯤ|ꯃꯄꯥꯅꯤ|ꯃꯃꯥꯅꯤ|ꯃꯆꯥꯅꯨꯄꯥ|ꯃꯆꯥꯅꯨꯄꯤ|ꯑꯃꯥꯏꯕ|ꯑꯣꯖꯥ|ꯂꯥꯏꯂꯦꯝꯄꯤ")
_REPEATED_SIGN = re.compile(r"([\uABE3-\uABEA])\1")
_LONSUM_I = "\uABE2"
_MARKUP = re.compile(r"^(?:(?:thumb|left|right|centre|center|upright|frameless|frame|\d*x?\d+px|alt=[^꯫]*)[꯫|.]\s*)+", re.I)


def genitive(word: str) -> str:
    """Manipuri genitive: -ꯀꯤ after a voiceless final (ꯛ ꯞ ꯠ), -ꯒꯤ otherwise."""
    return word + ("ꯀꯤ" if word[-1:] in "ꯛꯞꯠ" else "ꯒꯤ")


def wiki_lead(title: str, text: str, max_chars: int = 400) -> tuple[str, str] | None:
    """(clean title, answer) from an article's first paragraph, or None if it is not a usable definition."""
    t = re.sub(r"\s*\(.*?\)\s*", "", S.normalize(title)).strip()
    if not t or _DIGIT.search(t) or re.search("[A-Za-z]", t):
        return None
    t = t.replace(_LONSUM_I, "ꯏ")
    lead = None
    for line in [l for l in text.strip().split("\n") if l.strip()][:6]:   # skip image captions and markup lines
        line = _MARKUP.sub("", S.normalize(line))
        line = re.sub(r"https?://\S+", "", line)
        line = re.sub(r"\[[\d꯰-꯹]*\]?\s*", "", line)  # footnote markers such as [꯲]
        line = re.sub(r"\([^()]*[A-Za-z][^()]*\)|\(\s*[,;]?\s*\)", "", line)
        line = re.sub(r"\s+", " ", line).strip().replace(_LONSUM_I, "ꯏ")
        line = re.sub(r" +([꯫,])", r"\1", line)   # Wikipedia often writes "ꯑꯃꯅꯤ ꯫"; published text has no space
        if line.startswith(t):
            lead = line
            break
    if lead is None:
        return None
    sents = [s.strip() for s in re.split(r"(?<=꯫)", lead) if s.strip()]
    if not sents or not re.search(r"ꯅꯤ꯫$", sents[0]):
        return None
    ans = ""
    for s in sents:
        if len(ans) + len(s) > max_chars:
            break
        ans = (ans + " " + s).strip()
    if len(ans) < 40 or re.search("[A-Za-z]", ans) or S.mayek_purity(ans) < 0.95 or _REPEATED_SIGN.search(ans):
        return None
    return t, ans


def build_wiki_qa(pages_path: str, out_path: str, per_template: int = 3, seed: int = 0):
    rng = random.Random(seed)
    seen, n = collections.Counter(), 0
    with open(pages_path, encoding="utf-8") as f, gzip.open(out_path, "wt", encoding="utf-8") as g:
        for line in f:
            p = json.loads(line)
            x = wiki_lead(p["title"], p["text"])
            if not x:
                continue
            t, ans = x
            # bot-made stubs share one sentence pattern ("X is a film of ..."): keep a few of each
            sig = " ".join(_DIGIT.sub("0", ans.replace(t, "T")).split()[:8])
            seen[sig] += 1
            if seen[sig] > per_template:
                continue
            if _PERSON.search(ans):
                qs = [f"{t} ꯀꯅꯥꯅꯣ?", f"{genitive(t)} ꯃꯇꯥꯡꯗ ꯍꯥꯏꯌꯨ꯫"]
            else:
                qs = rng.sample([f"{t} ꯍꯥꯏꯕꯁꯤ ꯀꯔꯤꯅꯣ?", f"{t} ꯑꯁꯤ ꯀꯔꯤꯅꯣ?", f"{genitive(t)} ꯃꯇꯥꯡꯗ ꯑꯩꯉꯣꯟꯗ ꯍꯥꯏꯌꯨ꯫"], 2)
            for i, q in enumerate(qs):
                g.write(json.dumps({"id": f"wiki-{n}-{i}", "title": t, "q": q, "a": ans}, ensure_ascii=False) + "\n")
            n += 1
    print(json.dumps({"articles": n, "out": out_path}))


def wiki_rows(path: str) -> list[dict]:
    out = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)
            out.append(row(x["id"], "wiki_qa", "cc-by-sa-4.0", "wiki_qa", [{"role": "user", "content": x["q"]}], x["a"]))
    return out


# ----------------------------------------------------------------------------- decontamination
_STOP = set("a an the is are was were be of in on at to for by with and or what which who whom whose why how when "
            "where do does did there it its this that these those from as called name tell me us you your i we our "
            "about can could would should will many much one".split())


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP}


def load_heldout_questions(path: str) -> list[tuple[set, str]]:
    """English and Mayek questions of the MayekQA items that must stay unseen (general, Manipur)."""
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path, encoding="utf-8"):
        x = json.loads(line)
        if x["cat"] in ("general", "manipur"):
            out.append((content_words(x["q_en"]), S.normalize(x["q_mni"])))
    return out


def matches_heldout(en_question: str, heldout) -> bool:
    w = content_words(en_question)
    for q, _ in heldout:
        if not q:
            continue
        if (len(q) >= 2 and q <= w) or len(q & w) / len(q | w) >= 0.6:
            return True
    return False


def qkey(text: str) -> str:
    """A Mayek question as the held-out checks compare it: normalised, without its closing mark."""
    return S.normalize(text).strip().rstrip("?꯫.!").strip()


def heldout_keys(path: str, para_path: str) -> set[str]:
    """The Mayek questions of MayekQA's general and Manipur items and of their MayekQA-para forms, as qkey."""
    if not os.path.exists(path):
        return set()
    items = [json.loads(line) for line in open(path, encoding="utf-8")]
    held = {x["id"] for x in items if x["cat"] in ("general", "manipur")}
    keys = {qkey(x["q_mni"]) for x in items if x["id"] in held}
    if os.path.exists(para_path):
        keys |= {qkey(x["q_mni"]) for x in map(json.loads, open(para_path, encoding="utf-8")) if x.get("of") in held}
    return keys


_USER_TURN = re.compile(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", re.S)


def user_turns(prompt: str) -> list[str]:
    """Every user turn of a rendered prompt."""
    return _USER_TURN.findall(prompt)


def drop_heldout_articles(rows: list[dict], keys: set[str], stats) -> list[dict]:
    """Wikipedia rows without the articles one of whose questions is a held-out MayekQA question. An article's
    two questions ask the same thing (ꯉꯥꯔꯤ ꯍꯥꯏꯕꯁꯤ ꯀꯔꯤꯅꯣ? and ꯉꯥꯔꯤ ꯑꯁꯤ ꯀꯔꯤꯅꯣ?) with the same answer, so both go,
    before any row is reworded or copied from them."""
    article = lambda r: r["id"].rsplit("-", 1)[0]
    bad = {article(r) for r in rows if any(qkey(t) in keys for t in user_turns(r["prompt"]))}
    kept = [r for r in rows if article(r) not in bad]
    stats["wiki_dropped_mayekqa"] = len(rows) - len(kept)
    return kept


def ways_rows(ways: list[dict], reps: int, rng) -> list[dict]:
    """The native speaker's sentence sheet as translation rows (data_pipeline/ways.py), `reps` times each,
    each time with an instruction drawn from MT_WORDINGS."""
    return [mt_row(f"ways-{id_}-{k}", "native_ways", SEED_LICENSE, task, src, tgt, rng)
            for k in range(reps) for id_, task, src, tgt in W.train_pairs(ways)]


def has_test_way(r: dict, forms: set[str]) -> bool:
    """Whether a row's user text, the text it asks to translate, or its answer is a held-out native way."""
    u = user_text(r["prompt"]).strip()
    texts = (u, u.split("\n\n")[-1], r["completion"].replace(IM_END, ""))
    return any(W.form(t) in forms for t in texts)


# ----------------------------------------------------------------------------- main
def drill_rows(bpcc_path: str, mayekqa_path: str, dose: int, stats) -> list[dict]:
    """The BPCC glossary's surer entries (6+ sentences, Dice >= 0.6), less misspelt ones and MayekQA's answer
    words, each drilled `dose` times (data_pipeline.glossary.drill)."""
    from data_pipeline.glossary import EN_WORD, drill, mine, well_formed
    with open(bpcc_path, encoding="utf-8") as f:
        pairs = [json.loads(l) for l in f]
    gloss = [x for x in mine(pairs, sound=True) if x["dice"] >= 0.6 and x["en_sents"] >= 6]
    stats["drill_dropped_misspelt"] = sum(not well_formed(x["mni"]) for x in gloss)
    gloss = [x for x in gloss if well_formed(x["mni"])]
    gold_en, gold_mni = set(), set()
    with open(mayekqa_path, encoding="utf-8") as f:
        for x in map(json.loads, f):
            gold_en |= {w.lower() for g in x.get("gold_en") or [] for w in EN_WORD.findall(g)}
            gold_mni |= {w for g in x.get("gold_mni") or [] for w in g.split()}
    keep = [x for x in gloss if x["en"].lower() not in gold_en and x["mni"] not in gold_mni]
    stats["drill_words"] = len(keep)
    stats["drill_dropped_mayekqa"] = len(gloss) - len(keep)
    return [row(f"drill-{i}", "glossary_drill", "cc-by-4.0", "glossary_drill", [{"role": "user", "content": q}], a)
            for i, (q, a) in enumerate(drill(keep, dose))]


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "wiki-qa":
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("--pages", required=True, help="JSONL of {title, text} (sources._wiki_dump output)")
        ap.add_argument("--out", default=os.path.join(CHAT, "wiki_qa.jsonl.gz"))
        a = ap.parse_args()
        build_wiki_qa(a.pages, a.out)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="the v3 mixture (sft_v3_nollama.jsonl)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chat", default=CHAT)
    ap.add_argument("--mayekqa", default=os.path.join(REPO, "bench", "mayekqa.jsonl"))
    ap.add_argument("--mayekqa-para", default=os.path.join(REPO, "bench", "mayekqa_para.jsonl"))
    ap.add_argument("--alpaca-rows", type=int, default=36000)
    ap.add_argument("--mt-rows", type=int, default=30000, help="BPCC translation rows (v3 has 29,681: all of them)")
    ap.add_argument("--bpcc", default=os.path.join(os.environ.get("MM_DATA", ""), "parallel", "bpcc_train.jsonl"),
                    help="BPCC train pairs ($MM_DATA/parallel/bpcc_train.jsonl): extra translation rows and the spelling lexicon")
    ap.add_argument("--extra-mt-sources", default="bpcc_h_daily,bpcc_ilci",
                    help="BPCC sources whose pairs v3 did not use are added as translation rows ('' for none)")
    ap.add_argument("--par-rows", default="4000,4000", help="multi-sentence translation rows: BPCC joined,conversation answers")
    ap.add_argument("--pivot-frac", type=float, default=0.3)
    ap.add_argument("--en-rows", type=int, default=6000)
    ap.add_argument("--qmt", default="2000,1000", help="question translation rows: mni->en,en->mni")
    ap.add_argument("--seed-reps", type=int, default=3)
    ap.add_argument("--history-rows", type=int, default=3000, help="questions asked after an unrelated earlier exchange")
    ap.add_argument("--val-frac", type=float, default=0.01)
    ap.add_argument("--native", help="the filled check sheets, read by sheets/ingest_checks.py (JSON)")
    ap.add_argument("--ways", help="the filled sentence sheet, read by sheets/ingest_ways.py (JSON)")
    ap.add_argument("--ways-reps", type=int, default=3, help="times each of the sentence sheet's translation pairs is trained")
    ap.add_argument("--reword", type=float, default=0.0, help="share of short Mayek chat questions to retype (v5: 0.5)")
    ap.add_argument("--seed-think", action="store_true", help="every Mayek seed question once more as a thinking row (v5)")
    ap.add_argument("--drill", type=int, default=0, help="each BPCC glossary word drilled this many times (0: none)")
    ap.add_argument("--contrast", type=int, default=0, help="two-turn chats asking two of: the assistant's name, the user's, who made it (0: none)")
    ap.add_argument("--casual", type=int, default=0, help="two-turn chats with small talk after its context (0: none)")
    ap.add_argument("--fix-spelling", action="store_true", help="correct the Mayek of every source, NUNG rule included (v5)")
    ap.add_argument("--told-names", type=int, default=0,
                    help="each name dialog this many times more with names only the training uses (0: none)")
    ap.add_argument("--told-rare", type=int, default=0,
                    help="each Mayek name dialog this many times more, each time with another rare name (at most 32; 0: none)")
    ap.add_argument("--told-cross", action="store_true",
                    help="with --told-rare: the told rows ask every name dialog's question in turn, not only their own")
    ap.add_argument("--register-twins", action="store_true",
                    help="add each seed question that says \"you\" in the other register too (ꯅꯍꯥꯛ/ꯅꯪ)")
    ap.add_argument("--web-spelling", type=float, default=0.0,
                    help="retype this share of the chat questions in the web spelling (0: none)")
    ap.add_argument("--web-twins", action="store_true",
                    help="with --web-spelling, keep the questions as written and add the retyped ones as new rows")
    args = ap.parse_args()
    native = load_native(args.native)
    ways = W.load(args.ways)
    for q, forms in W.seed_extra(ways).items():
        have = native["extra"].setdefault(q, [])
        have += [f for f in forms if f not in have]
    rng = random.Random(0)
    stats = collections.Counter()

    rows, bpcc = load_base(args.base, args.alpaca_rows, args.mt_rows, rng, stats)
    speller = Speller(clean_counts(args.bpcc, os.path.join(args.chat, "chat_mni.jsonl.gz")), nung=args.fix_spelling,
                      then=Speller(clean_counts(args.bpcc), nung=True) if args.fix_spelling else None)
    if args.fix_spelling:
        speller.keep(w for t in native_texts(native, ways) for w in WORD.findall(t))
    fix_spelling(rows, speller, {"alpaca_meiteilon"}, stats)
    rows += reword_mt(bpcc, rng)
    if args.extra_mt_sources:
        rows += extra_mt_rows(args.bpcc, set(args.extra_mt_sources.split(",")), bpcc, rng)
    it2 = json.load(open(os.path.join(args.chat, "seed_it2.json"), encoding="utf-8"))
    rows += seed_rows(it2, args.seed_reps, native, think=args.seed_think)
    rows += ways_rows(ways, args.ways_reps, random.Random(5))
    if args.contrast:
        rows += contrast_rows(rows, args.contrast, random.Random(3))
    if args.casual:
        rows += casual_rows(rows, args.casual, random.Random(4))
    with gzip.open(os.path.join(args.chat, "chat_mni.jsonl.gz"), "rt", encoding="utf-8") as f:
        pool = [json.loads(l) for l in f]
    stats["chat_fixed_no"] = fix_no_turns(pool)
    stats.update({f"chat_phrases_{k}": v for k, v in PH.apply(pool, native["phrases"]).items()})
    pool = apply_chat_checks(pool, native["chat"], stats)
    heldout = load_heldout_questions(args.mayekqa)
    keep_pool = [r for r in pool if not matches_heldout(r["messages"][0]["content"], heldout)]
    stats["chat_dropped_mayekqa"] = len(pool) - len(keep_pool)
    stats["chat_dropped_translation"] = sum(not pool_ok(r) for r in keep_pool)
    stats["chat_dropped_loop"] = sum(any(looping(m["content"]) for m in r["mni"]) for r in keep_pool)   # of those
    stats["chat_dropped_other_self"] = sum(other_self(r) for r in keep_pool)                           # of those
    rows += pool_rows(keep_pool, args.pivot_frac, args.en_rows, tuple(int(x) for x in args.qmt.split(",")), rng)
    n_bp, n_pp = (int(x) for x in args.par_rows.split(","))
    rows += paragraph_rows(bpcc, keep_pool, n_bp, n_pp, rng)
    wiki = os.path.join(args.chat, "wiki_qa.jsonl.gz")
    held_keys = heldout_keys(args.mayekqa, args.mayekqa_para)
    if os.path.exists(wiki):
        wrows = wiki_rows(wiki)
        fix_spelling(wrows, speller, {"wiki_qa"}, stats)
        rows += drop_heldout_articles(wrows, held_keys, stats)
    rows += history_rows(rows, args.history_rows, rng)
    if args.fix_spelling:
        fix_spelling(rows, speller, {r["source"] for r in rows} - {"alpaca_meiteilon", "wiki_qa", "native_ways"}, stats)
    if args.reword:
        from data_pipeline.paraphrase import lexicon
        reword_questions(rows, args.reword, lexicon(args.bpcc), random.Random(1), stats)
    if args.register_twins:
        rows += register_twins(rows, stats)
    if args.told_names:   # after the rows they copy, so that every random pick made for those stays as it was
        told = told_name_rows(rows, args.told_names, random.Random(8), stats)
        rows += told + (register_twins(told, stats) if args.register_twins else [])
    if args.told_rare:
        told = told_rare_rows(rows, args.told_rare, stats, cross=args.told_cross)
        rows += told + (register_twins(told, stats) if args.register_twins else [])
    web = {}
    if args.web_spelling:
        from data_pipeline.paraphrase import load_web_spellings
        web = load_web_spellings()
        rows += web_questions(rows, args.web_spelling, web, random.Random(6), stats, add=args.web_twins)
    if args.drill:
        drill = drill_rows(args.bpcc, args.mayekqa, args.drill, stats)
        if args.fix_spelling:
            fix_spelling(drill, speller, {"glossary_drill"}, stats)
        rows += drill

    grams = eval_ngrams()
    if web:
        from data_pipeline.paraphrase import web_spelling
        held_keys |= {qkey(web_spelling(q, web)) for q in held_keys}
    test_ways = W.test_forms(ways)
    kept, by_source = [], collections.Counter()
    for r in rows:
        w = S.mayek_words(r["prompt"] + " " + r["completion"])
        if any(" ".join(w[i:i + 8]) in grams for i in range(len(w) - 7)) or any(qkey(t) in held_keys
                                                                                 for t in user_turns(r["prompt"])):
            stats["decontaminated"] += 1
            continue
        if test_ways and has_test_way(r, test_ways):
            stats["decontaminated_native_ways"] += 1
            continue
        kept.append(r)
        by_source[r["source"]] += 1
    random.Random(0).shuffle(kept)
    n_val = int(len(kept) * args.val_frac)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for path, part in ((args.out, kept[n_val:]), (args.out.replace(".jsonl", ".val.jsonl"), kept[:n_val])):
        with open(path, "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"rows": len(kept), "val": n_val, "by_source": dict(by_source), "filtered": dict(stats)}, indent=1))


if __name__ == "__main__":
    main()
