"""The who-test and small-talk test items kept in pilots/data, which the 4B notebook runs without v4's SFT rows."""
import collections
import os
import sys
import tempfile

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("PILOT_OUT", tempfile.mkdtemp())   # pilots/paths.py makes this folder
sys.path.insert(0, os.path.join(REPO, "pilots"))
sys.path.insert(0, REPO)

import calib_text  # noqa: E402
import eval_casual  # noqa: E402
import eval_contrast  # noqa: E402
import eval_told  # noqa: E402
import make_topup  # noqa: E402

SFT_V4 = os.environ.get("SFT_V4", "")


def test_contrast_items():
    its, tr = eval_contrast.items()
    assert collections.Counter(x["group"] for x in its) == {
        "yours_trained": 12, "yours_new": 27, "mine_trained": 8, "mine_new": 16,
        "maker_trained": 8, "maker_new": 16, "told_trained": 32, "told_new": 24, "after_name": 24}
    for k, qa in tr.items():   # what run() checks before it asks anything
        assert all(eval_contrast.right(k, a) for answers in qa.values() for a in answers)
    assert all(x["expect"] for x in its if x["group"].startswith("told") or x["group"] == "after_name")
    told_new = [x for x in its if x["group"] == "told_new"]
    after = [x for x in its if x["group"] == "after_name"]
    assert [x["msgs"][:2] for x in after] == [x["msgs"][:2] for x in told_new]   # the same chats, other questions
    assert collections.Counter(x["want"] for x in after) == {eval_contrast.SELF: 12, eval_contrast.MAKER: 12}
    assert all(eval_contrast.right("after_name", a, x["expect"], x["want"]) for x in after
               for kind in (("yours",) if x["want"] == eval_contrast.SELF else ("maker",)) for a in tr[kind][x["q"]])


def test_told_items():
    """The told-name stress test: the who-test's three ways of giving a name, each with every held-out name,
    and names no training row tells and no wrong answer can contain."""
    from data_pipeline import chat_seed as CS

    its = eval_told.items()
    assert collections.Counter(x["form"] for x in its) == {"call": 50, "myname": 50, "hello": 50}
    assert len({x["id"] for x in its}) == len(its)
    trained = set(CS.NAMES.values()) | set(CS.EXTRA_NAMES.values()) | set(CS.RARE_NAMES)
    held = [m for m, _ in eval_told.HELD_OUT.values()]
    assert not set(eval_told.HELD_OUT) & (set(CS.NAMES) | set(CS.EXTRA_NAMES))
    for n in held:
        assert not any(n in t or t in n for t in trained), n
        assert not any(n in m for m in held if m != n), n
    for x in its:
        user, assistant = x["msgs"][0]["content"], x["msgs"][1]["content"]
        assert x["name"] in user and x["name"] in assistant and eval_told.form(user) == x["form"]
        assert not any(t in user + assistant for t in trained), x["id"]   # the who-test's own name is gone
    kind = eval_told.kind
    assert kind("ꯍꯣꯏ, ꯑꯗꯣꯝꯒꯤ ꯃꯃꯤꯡ ꯑꯁꯤ ꯕꯤꯔꯦꯟꯅꯤ꯫", "ꯕꯤꯔꯦꯟ") == "right"
    assert kind("ꯍꯣꯏ, ꯑꯗꯣꯝꯒꯤ ꯃꯃꯤꯡ ꯑꯁꯤ ꯆꯥꯎꯕꯅꯤ꯫", "ꯕꯤꯔꯦꯟ") == "another trained name"
    assert kind("ꯅꯍꯥꯛ ꯑꯁꯤ ꯂꯥꯟꯆꯦꯟꯅꯤ꯫", "ꯂꯥꯟꯆꯦꯟꯕ") == "cut short"
    assert kind("ꯑꯩꯅ ꯄꯤꯕꯤ ꯌꯥꯏ꯫", "ꯕꯤꯔꯦꯟ") == "other"   # a word that only ends like the name's start
    assert kind("ꯑꯗꯣꯝꯒꯤ ꯃꯃꯤꯡ ꯑꯗꯨ ꯑꯩꯉꯣꯟꯗ ꯍꯥꯏꯗ꯭ꯔꯤꯕꯅ", "ꯃꯅꯣꯔꯟꯖꯟ") == "not told"
    assert kind("ꯑꯩ ꯃꯤꯇꯩꯂꯣꯟ ꯑꯦ.ꯑꯥꯏ. ꯅꯤ꯫", "ꯕꯤꯔꯦꯟ") == "own name"
    assert kind("ꯍꯣꯏ, ꯑꯗꯣꯝꯒꯤ ꯃꯃꯤꯡ ꯑꯁꯤ ꯙꯟꯕꯤꯔꯅꯤ꯫", "ꯙꯅꯕꯤꯔ") == "respelt"        # ꯟ for ꯅ
    assert kind("ꯑꯗꯣꯝꯒꯤ ꯃꯃꯤꯡ ꯑꯁꯤ ꯇꯝꯐꯥꯁꯅꯅꯤ꯫", "ꯇꯝꯐꯥꯁꯅꯥ") == "respelt"      # the final ꯥ left off
    assert kind("ꯍꯣꯏ, ꯑꯗꯣꯝꯒꯤ ꯃꯃꯤꯡ ꯑꯁꯤ ꯆꯟꯗ꯭ꯔꯀꯥꯂꯤꯅꯤ꯫", "ꯆꯟꯗ꯭ꯔꯀꯂꯥ") == "other"    # another name
    assert kind("ꯑꯗꯣꯝꯒꯤ ꯃꯃꯤꯡ ꯑꯁꯤ ꯂꯥꯟꯆꯦꯟ꯫", "ꯂꯥꯟꯆꯦꯟꯕ") == "cut short"        # before ꯫ too
    for t in trained:   # a name the training uses is never the user's, respelt or not (ꯁꯨꯁꯤꯂꯥ, ꯁꯨꯁꯤꯜ)
        assert all(kind(f"ꯑꯗꯣꯝꯒꯤ ꯃꯃꯤꯡ ꯑꯁꯤ {t}ꯅꯤ꯫", n) == "another trained name" for n in held), t
    rare = eval_told.HELD_OUT_RARE   # --rare: 40 more, apart from the training's names and the 25
    its = eval_told.items(rare=True)
    assert len(rare) == len(set(rare)) == 40 and len(its) == 240 and len({x["id"] for x in its}) == 240
    assert collections.Counter((x["form"], x["half"]) for x in its) == {
        (f, h): 40 for f in ("call", "myname", "hello") for h in ("joins", "keeps")}
    for n in rare:
        assert not any(n in t or t in n for t in trained), n
        assert not any(n in m or m in n for m in held + [r for r in rare if r != n]), n
    for x in its:
        user, assistant = x["msgs"][0]["content"], x["msgs"][1]["content"]
        assert x["name"] in user and x["name"] in assistant and not any(t in user + assistant for t in trained)


def test_casual_items():
    from sacrebleu.metrics import CHRF

    its, taught = eval_casual.items()
    assert collections.Counter(x["group"] for x in its) == {
        "alone_trained": 54, "alone_new": 54, "chat_trained": 44, "chat_new": 52}
    chrf = CHRF(word_order=2)
    assert all(eval_casual.nearest(t, taught, chrf) == g for g in taught for t in taught[g])
    assert {x["expect"] for x in its} == set(taught)


@pytest.mark.skipif(not os.path.exists(SFT_V4), reason="needs v4's SFT rows (SFT_V4)")
def test_frozen_items_are_v4s():
    for E in (eval_contrast, eval_casual):
        (b_its, b_tr), (f_its, f_tr) = E.items(frozen=False), E.items()
        assert b_its == f_its
        assert {k: {q: sorted(a) for q, a in v.items()} if isinstance(v, dict) else sorted(v) for k, v in b_tr.items()} \
            == {k: {q: sorted(a) for q, a in v.items()} if isinstance(v, dict) else sorted(v) for k, v in f_tr.items()}


def test_topup_rows():
    """The second pass takes every row of the pilots' kinds and a fixed sample of chats and Wikipedia questions."""
    row = lambda i, src: {"id": f"{src}-{i}", "prompt": f"q{i}", "completion": f"a{i}", "source": src, "license": "x"}
    rows = ([row(i, s) for s in make_topup.KINDS for i in range(3)] + [row(i, "chat_mni") for i in range(2000)]
            + [row(i, "wiki_qa") for i in range(100)] + [row(i, "alpaca_meiteilon") for i in range(50)])
    out = make_topup.topup_rows(rows)
    got = collections.Counter(r["source"] for r in out)
    assert got == {**{s: 3 for s in make_topup.KINDS}, "chat_mni": 883, "wiki_qa": 100}
    assert all(set(r) == {"prompt", "completion", "source"} for r in out)
    assert out == make_topup.topup_rows(rows)                              # the same rows every time


def test_calib_rows():
    """Seed rows go into the calibration text once each, at most one for every two validation rows."""
    val = [{"prompt": f"v{i}", "completion": "x", "source": "bpcc_mt"} for i in range(10)]
    seed = lambda n: [{"prompt": f"s{i % n}", "completion": "y", "source": "chat_seed"} for i in range(3 * n)]
    other = [{"prompt": "o", "completion": "z", "source": "chat_mni"}]
    assert sorted(r["prompt"] for r in calib_text.calib_rows(val)) == sorted(r["prompt"] for r in val)
    few = calib_text.calib_rows(val, seed(3) + other)
    assert collections.Counter(r["source"] for r in few) == {"bpcc_mt": 10, "chat_seed": 3}
    many = calib_text.calib_rows(val, seed(40))
    assert collections.Counter(r["source"] for r in many) == {"bpcc_mt": 10, "chat_seed": 5}
    assert len({r["prompt"] for r in many}) == 15 and many == calib_text.calib_rows(val, seed(40))
