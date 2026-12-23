"""Stock phrases in the machine-translated chats (chat_mni) and the native speaker's fixes for them.

IndicTrans2 translated the chats line by line, and it translates a stock phrase the same way every time, so
one bad choice repeats across the data: "You're welcome!" starts ꯅꯍꯥꯛꯄꯨ ꯍꯌꯦꯡ (you, tomorrow) in 35 chats,
"Of course, ..." opens with ꯑꯗꯨꯝ ꯑꯣꯏꯅꯃꯛ (however) in 30, and "Sure, ..." with ꯑꯗꯨꯝ ꯑꯣꯏꯅꯃꯛ or ꯆꯥꯟꯕꯤꯗꯨꯅ
(please) in 71. sheets/make_phrase_sheet.py puts each phrase and its translations on a sheet; the native
speaker's versions (sheets/ingest_checks.py --phrases) go back in through build_chat --native.

A phrase sits in a turn in one of three ways:
  whole   a sentence of its own: "Sure!", "I hope this helps."
  opener  the start of a sentence, before a comma: "Sure, here are ...", "However, ..."
  line    a line of its own ending in a comma: a letter's "Sincerely,"
It is found only where the English and the Mayek line up: the same number of lines, and in the line the same
number of sentences, so each Mayek sentence is known to translate its English one."""
import collections
import re
import zlib

CASUAL, LINKING = "Casual phrases", "Linking words"
# (tab, where, English forms). The forms in one group mean the same; each Mayek translation of them gets a row.
GROUPS = [
    (CASUAL, "whole", ("Sure",)),
    (CASUAL, "whole", ("Of course",)),
    (CASUAL, "whole", ("Certainly", "Absolutely")),
    (CASUAL, "whole", ("Sure thing",)),
    (CASUAL, "whole", ("No problem",)),
    (CASUAL, "whole", ("You're welcome", "You are welcome")),
    (CASUAL, "whole", ("Thank you", "Thanks")),
    (CASUAL, "whole", ("Hello", "Hello there")),
    (CASUAL, "whole", ("Hi", "Hey")),
    (CASUAL, "whole", ("Hi there",)),
    (CASUAL, "whole", ("Good morning",)),
    (CASUAL, "whole", ("Good luck",)),
    (CASUAL, "whole", ("Enjoy",)),
    (CASUAL, "whole", ("Great",)),
    (CASUAL, "whole", ("Wow",)),
    (CASUAL, "whole", ("Okay",)),
    (CASUAL, "whole", ("Congratulations",)),
    (CASUAL, "whole", ("That's it",)),
    (CASUAL, "whole", ("I hope this helps", "I hope that helps")),
    (CASUAL, "whole", ("Is there anything else I can help you with",
                       "Is there anything else I can help you with today")),
    (CASUAL, "whole", ("Let me know if you have any other questions",
                       "Please let me know if you have any other questions")),
    (CASUAL, "whole", ("How can I assist you today",)),
    (CASUAL, "whole", ("I'm sorry to hear that",)),
    (CASUAL, "whole", ("I'm glad I could help",)),
    (CASUAL, "whole", ("I hope this email finds you well",)),
    (CASUAL, "whole", ("I hope you are doing well",)),
    (CASUAL, "whole", ("Thank you for your time and consideration",)),
    (CASUAL, "whole", ("Thank you for your understanding",)),
    (CASUAL, "opener", ("Sure",)),
    (CASUAL, "opener", ("Of course",)),
    (CASUAL, "opener", ("Certainly",)),
    (CASUAL, "opener", ("Sure thing",)),
    (CASUAL, "opener", ("No problem",)),
    (CASUAL, "opener", ("Well",)),
    (CASUAL, "opener", ("Okay", "Ok", "Alright")),
    (CASUAL, "opener", ("I'm sorry", "Sorry")),
    (CASUAL, "opener", ("Thank you", "Thanks")),
    (CASUAL, "opener", ("Hello",)),
    (CASUAL, "opener", ("Hi", "Hey")),
    (CASUAL, "opener", ("Oh", "Ah")),
    (CASUAL, "opener", ("Wow",)),
    (CASUAL, "opener", ("Please",)),
    (CASUAL, "opener", ("Don't worry",)),
    (CASUAL, "opener", ("Anyway",)),
    (CASUAL, "opener", ("Unfortunately",)),
    (CASUAL, "opener", ("Remember",)),
    (CASUAL, "line", ("Sincerely", "Yours sincerely", "Yours truly")),
    (CASUAL, "line", ("Best regards", "Best Regards", "Kind regards", "Regards", "Best", "Best wishes", "Warm regards")),
    (CASUAL, "line", ("Love",)),
    (CASUAL, "line", ("Dear Diary",)),
    (LINKING, "opener", ("However", "Nevertheless", "Nonetheless", "Yet", "Still")),
    (LINKING, "opener", ("For example", "For instance")),
    (LINKING, "opener", ("Additionally", "In addition", "Furthermore", "Moreover", "Plus")),
    (LINKING, "opener", ("Overall",)),
    (LINKING, "opener", ("Finally", "Lastly", "Ultimately", "Eventually", "In the end")),
    (LINKING, "opener", ("So", "Therefore", "Thus", "As such")),
    (LINKING, "opener", ("As a result",)),
    (LINKING, "opener", ("First", "Firstly", "At first")),
    (LINKING, "opener", ("Second", "Secondly")),
    (LINKING, "opener", ("Third",)),
    (LINKING, "opener", ("Also",)),
    (LINKING, "opener", ("Then", "Next")),
    (LINKING, "opener", ("In general", "Typically", "Generally", "Usually")),
    (LINKING, "opener", ("Today",)),
    (LINKING, "opener", ("In fact",)),
    (LINKING, "opener", ("Instead", "Rather")),
    (LINKING, "opener", ("Now",)),
    (LINKING, "opener", ("In summary", "In short", "In conclusion")),
    (LINKING, "opener", ("Alternatively",)),
    (LINKING, "opener", ("Similarly", "Likewise")),
    (LINKING, "opener", ("In other words",)),
    (LINKING, "opener", ("In contrast", "Conversely")),
    (LINKING, "opener", ("Meanwhile", "In the meantime")),
    (LINKING, "opener", ("Sometimes",)),
    (LINKING, "opener", ("If so",)),
    (LINKING, "opener", ("That being said",)),
    (LINKING, "opener", ("In this case",)),
    (LINKING, "opener", ("But",)),
    (LINKING, "opener", ("One day",)),
]

EN_SPLIT = re.compile(r"(?<=[.!?])(\s+)")
MN_SPLIT = re.compile(r"(?<=[꯫!?])(\s+)")
EN_LINE = re.compile(r"[A-Z][a-zA-Z' ]{0,30},")
EN_OPENER = re.compile(r"([A-Z][a-zA-Z']*(?: [a-zA-Z']+){0,2}), ")
MN_OPENER = re.compile(r"([^,꯫!?]{1,40}?)\s*,\s*")
MN_MARKS = "꯫!?."
Site = collections.namedtuple("Site", "line sent where en mni en_text mni_text")


def bare_en(s: str) -> str:
    return s.strip().rstrip(".!?").strip()


def bare_mni(t: str) -> str:
    return t.strip().rstrip(MN_MARKS).strip()


def sites(en: str, mni: str):
    """Every place in one turn where a phrase could sit, with what the English and the Mayek say there."""
    el, ml = en.split("\n"), mni.split("\n")
    if len(el) != len(ml):
        return
    for i, (a, b) in enumerate(zip(el, ml)):
        a, b = a.strip(), b.strip()
        if EN_LINE.fullmatch(a):
            if b.endswith(","):
                yield Site(i, None, "line", a[:-1], b[:-1].strip(), a, b)
            continue
        ss, ts = EN_SPLIT.split(a)[::2], MN_SPLIT.split(b)[::2]
        if len(ss) != len(ts):
            continue
        for j, (s, t) in enumerate(zip(ss, ts)):
            yield Site(i, j, "whole", bare_en(s), bare_mni(t), s, t)
            o, p = EN_OPENER.match(s), MN_OPENER.match(t)
            if o and p:
                yield Site(i, j, "opener", o.group(1), p.group(1).strip(), s, t)


def scan(pool: list[dict], groups=GROUPS) -> dict:
    """{group index: {Mayek form: [(row, turn index, Site), ...]}} over the turns of `pool`."""
    index = {(where, e): gi for gi, (_, where, ens) in enumerate(groups) for e in ens}
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in pool:
        for k, (e, m) in enumerate(zip(r["messages"], r["mni"])):
            for s in sites(e["content"], m["content"]):
                gi = index.get((s.where, s.en))
                if gi is not None and s.mni:
                    out[gi][s.mni].append((r, k, s))
    return out


def fixes_from_checks(rows: list[dict]) -> list[dict]:
    """The filled sheet's rows (no, group, where, en, mni, rating, native, another) as fixes: for each Mayek form,
    what to put in its place (several to take in turn), or nothing (leave the phrase out).
      a version given                  the version, and the other way if given
      good, or unnatural, with no version  kept; with another way given, the two in turn (unnatural: that way)
      wrong or not said, no version    a version given on another row of the same English (its own group first,
                                       then the same phrase in another place), else a form rated good there,
                                       else the phrase is left out"""
    def mates(x):
        same = [y for y in rows if y["group"] == x["group"]]
        return same + [y for y in rows if y["group"] != x["group"] and set(y["en"]) & set(x["en"])]

    out = []
    for x in rows:
        other = [x["another"]] if x["another"] else []
        if x["native"]:
            to = [x["native"]] + other
        elif x["rating"] in ("wrong", "not said in manipuri"):
            fb = next((y["native"] for y in mates(x) if y["native"]), None) or \
                next((y["mni"] for y in mates(x) if y["rating"] == "good"), None)
            to = ([fb] if fb else []) + other
        elif other:
            to = ([x["mni"]] if x["rating"] != "unnatural" else []) + other
        else:
            continue
        out.append({"no": x["no"], "where": x["where"], "en": x["en"], "mni": x["mni"], "to": to})
    return out


def _pick(to: list[str], key: str) -> str:
    return to[zlib.crc32(key.encode()) % len(to)]


def apply(pool: list[dict], fixes: list[dict]):
    """Put the fixes into the pool's Mayek turns, in place. A row that loses a phrase is marked phrase_dropped
    (its Mayek no longer says all its English says, so it is not used as a translation pair); one whose turn
    is left empty is marked not ok. Returns counts."""
    table = {(f["where"], e, f["mni"]): f["to"] for f in fixes for e in f["en"]}
    n = collections.Counter()
    if not table:
        return n
    for r in pool:
        for k, (e, m) in enumerate(zip(r["messages"], r["mni"])):
            new, dropped = _apply_turn(e["content"], m["content"], table, f"{r['id']}-{k}", n)
            if new != m["content"]:
                m["content"] = new
                n["turns"] += 1
            if dropped:
                r["phrase_dropped"] = True
            if not new.strip():
                r["ok"] = False
                n["rows_emptied"] += 1
    return n


def _apply_turn(en: str, mni: str, table: dict, seed: str, n) -> tuple[str, bool]:
    el, ml = en.split("\n"), mni.split("\n")
    if len(el) != len(ml):
        return mni, False
    out, dropped = [], False
    for i, (a, b) in enumerate(zip(el, ml)):
        a, bs = a.strip(), b.strip()
        if EN_LINE.fullmatch(a):
            to = table.get(("line", a[:-1], bs[:-1].strip())) if bs.endswith(",") else None
            if to is None:
                out.append(b)
            elif to:
                out.append(_pick(to, f"{seed}-{i}").rstrip(MN_MARKS + ",").strip() + ",")
                n["replaced"] += 1
            else:
                dropped = True
                n["dropped"] += 1
            continue
        parts = MN_SPLIT.split(bs)
        ss = EN_SPLIT.split(a)[::2]
        if len(ss) != len(parts[::2]):
            out.append(b)
            continue
        changed = False
        for j, s in enumerate(ss):
            t = parts[2 * j]
            to = table.get(("whole", bare_en(s), bare_mni(t)))
            if to is not None:
                if to:
                    p = _pick(to, f"{seed}-{i}-{j}").rstrip(",").strip()
                    parts[2 * j] = p if p[-1] in MN_MARKS else p + (t[-1] if t[-1] in MN_MARKS else "")
                    n["replaced"] += 1
                else:
                    parts[2 * j] = None
                    dropped = True
                    n["dropped"] += 1
                changed = True
                continue
            o, q = EN_OPENER.match(s), MN_OPENER.match(t)
            to = table.get(("opener", o.group(1), q.group(1).strip())) if o and q else None
            if to is not None:
                rest = t[q.end():]
                if to:
                    parts[2 * j] = _pick(to, f"{seed}-{i}-{j}").rstrip(MN_MARKS + ",").strip() + ", " + rest
                    n["replaced"] += 1
                else:
                    parts[2 * j] = rest
                    dropped = True
                    n["dropped"] += 1
                changed = True
        if not changed:
            out.append(b)
            continue
        line = "".join(p + (parts[k + 1] if k + 1 < len(parts) else "")
                       for k, p in enumerate(parts) if k % 2 == 0 and p is not None).strip()
        if line or not bs:
            out.append(line)
    return "\n".join(out), dropped
