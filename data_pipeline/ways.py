"""The native speaker's ways of saying each sentence, from the filled sentence sheet
(sheets/manipuri_sentences_fill_in.xlsx, read by sheets/ingest_ways.py into ways.json).

Training (sections A to K, the ways marked "train"), through build_chat --ways:
  every way translated into English, and the English into each casual way, as translation rows with the
  instruction wordings the other translation rows use (build_chat.MT_WORDINGS), `--ways-reps` times each;
  the ways of a sentence the seed also asks ("What is your name?", "Thank you.") become more Mayek forms of
  that seed question, answered with the seed's answers (build_chat.seed_rows).
Testing (never trained on: build_chat drops any row whose user text, translated text or answer is one):
  native_ways     the way kept back from each sentence with three or more ways, translated into English and
                  scored with chrF++ against the sheet's English, beside the same sentences' trained ways
                  (bench/native_ways.py);
  mayekqa_native  the T rows: MayekQA questions in the speaker's own words, scored as MayekQA is.

  python -m data_pipeline.ways bench WAYS.json   # writes bench/native_ways.jsonl and bench/mayekqa_native.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import re

from data_pipeline import chat_seed as CS
from mayek import script as S

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# sheet sentences the seed asks in other English words
SEED_ALIAS = {"Are you a person or a machine?": "Are you a machine?"}


def form(text: str) -> str:
    """A way compared as a form: normalized, and end marks do not make a new one."""
    return S.normalize(text).strip(" ?!.,꯫")


def seed_forms() -> set[str]:
    """The Mayek forms the seed trains on: its machine-translated strings, as fixed, and NATIVE_Q."""
    with open(os.path.join(REPO, "data_pipeline", "chat", "seed_it2.json"), encoding="utf-8") as f:
        it2 = json.load(f)
    texts = set(it2.values()) | {CS.fix_mni(t) for t in it2.values()} | set(CS.OVERRIDES.values())
    texts |= {q for qs in CS.NATIVE_Q.values() for q in qs}
    return {form(t) for t in texts if t}


def load(path: str | None) -> list[dict]:
    if not path:
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _key(en: str) -> str:
    return re.sub(r"[?.!,]+$", "", en.strip()).lower().replace("\u2019", "'")


def seed_extra(ways: list[dict]) -> dict[str, list[str]]:
    """{seed English question: the speaker's training ways of it}, for the sheet's sentences the seed asks."""
    by_key = {}
    for _, groups in CS.SETS:
        for qs, _ in groups:
            for q in qs:
                by_key.setdefault(_key(q), q)
    out = {}
    for x in ways:
        q = by_key.get(_key(SEED_ALIAS.get(x["en"], x["en"]))) if x["split"] == "train" and x["en"] else None
        if q:
            out.setdefault(q, []).extend(w["text"] for w in x["ways"] if w["split"] == "train")
    return out


def train_pairs(ways: list[dict]) -> list[tuple[str, str, str, str]]:
    """(id, task, text, translation): each training way into English, and the English into each casual way.
    Formal and rare ways are only read, so the model understands them but writes the everyday forms."""
    out = []
    for x in ways:
        if x["split"] != "train" or not x["en"]:
            continue
        for i, w in enumerate(x["ways"]):
            if w["split"] != "train":
                continue
            out.append((f"{x['no']}-w{i}-m2e", "mt_mni2en", w["text"], x["en"]))
            if w["style"] == "casual":
                out.append((f"{x['no']}-w{i}-e2m", "mt_en2mni", x["en"], w["text"]))
    return out


def test_forms(ways: list[dict]) -> set[str]:
    """The held-out ways and the T rows' ways, as forms."""
    return {form(w["text"]) for x in ways for w in x["ways"] if x["split"] == "test" or w.get("split") == "heldout"}


def bench(ways: list[dict], mayekqa: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    """(native_ways items, mayekqa_native items). native_ways has every way of each sentence that kept one
    back, with its split, so the held-out way is scored beside the trained ways of the same sentences."""
    native, mq = [], []
    for x in ways:
        if x["split"] == "test":
            item = mayekqa.get(x["mayekqa_id"])
            for k, w in enumerate(x["ways"] if item else []):
                mq.append({**item, "id": f"{item['id']}-n{k}", "of": item["id"], "kind": "native", "q_mni": w["text"]})
        elif any(w["split"] == "heldout" for w in x["ways"]):
            for k, w in enumerate(x["ways"]):
                native.append({"id": f"{x['no']}-{k}", "no": x["no"], "split": w["split"], "style": w["style"],
                               "en": x["en"], "mni": w["text"]})
    return native, mq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bench"])
    ap.add_argument("ways", help="ways.json from sheets/ingest_ways.py")
    ap.add_argument("--out-dir", default=os.path.join(REPO, "bench"))
    a = ap.parse_args()
    with open(os.path.join(REPO, "bench", "mayekqa.jsonl"), encoding="utf-8") as f:
        mayekqa = {x["id"]: x for x in map(json.loads, f)}
    native, mq = bench(load(a.ways), mayekqa)
    for name, items in (("native_ways", native), ("mayekqa_native", mq)):
        with open(os.path.join(a.out_dir, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for x in items:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    held = sum(x["split"] == "heldout" for x in native)
    print(f"native_ways: {len(native)} ways of {len({x['no'] for x in native})} sentences, {held} held out;"
          f" mayekqa_native: {len(mq)} ways of {len({x['of'] for x in mq})} questions")


if __name__ == "__main__":
    main()
