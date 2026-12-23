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

import eval_casual  # noqa: E402
import eval_contrast  # noqa: E402

SFT_V4 = os.environ.get("SFT_V4", "")


def test_contrast_items():
    its, tr = eval_contrast.items()
    assert collections.Counter(x["group"] for x in its) == {
        "yours_trained": 12, "yours_new": 27, "mine_trained": 8, "mine_new": 16,
        "maker_trained": 8, "maker_new": 16, "told_trained": 32, "told_new": 24}
    for k, qa in tr.items():   # what run() checks before it asks anything
        assert all(eval_contrast.right(k, a) for answers in qa.values() for a in answers)
    assert all(x["expect"] for x in its if x["group"].startswith("told"))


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
