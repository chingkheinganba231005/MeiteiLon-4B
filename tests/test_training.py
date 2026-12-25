import torch
import torch.nn.functional as F

from training.cpt import chunked_lm_loss, parse_mix


def test_chunked_loss_matches_full():
    torch.manual_seed(0)
    h = torch.randn(2, 37, 16, requires_grad=True)
    w = torch.randn(101, 16, requires_grad=True)
    y = torch.randint(0, 101, (2, 37))
    ref = F.cross_entropy((h[:, :-1] @ w.t()).reshape(-1, 101), y[:, 1:].reshape(-1))
    got = chunked_lm_loss(h, w, y, chunk=10)
    assert torch.allclose(ref, got, atol=1e-5)
    g_ref = torch.autograd.grad(ref, (h, w))
    g_got = torch.autograd.grad(chunked_lm_loss(h, w, y, chunk=10), (h, w))
    for a, b in zip(g_ref, g_got):
        assert torch.allclose(a, b, atol=1e-5)


def test_parse_mix_normalizes():
    m = parse_mix("native=3,translit=1")
    assert abs(m["native"] - 0.75) < 1e-9 and abs(sum(m.values()) - 1) < 1e-9


def test_mix_sampler_epoch_counts():
    import numpy as np

    from trackb.train import MixSampler

    translit = np.array([5, 6, 0, 7, 0, 8, 9, 9, 0], dtype=np.uint16)
    native = np.array([1, 0, 2, 3, 0], dtype=np.uint16)
    s = MixSampler(native, translit, 2.0, seed=0)
    out = np.concatenate([s.take(7) for _ in range(6)])[:38]  # exactly two epochs of 19 tokens
    c = np.bincount(out, minlength=10)
    assert c[1] == c[2] == c[3] == 4  # native docs twice per epoch
    assert c[5] == c[6] == c[7] == c[8] == 2 and c[9] == 4
    assert out.dtype == np.int64


def test_export_hf_matches_trackb_logits():
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from trackb.export_hf import convert_weights
    from trackb.model import Config, MayekLM

    torch.manual_seed(0)
    c = Config(vocab_size=128, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, max_seq=32)
    tb = MayekLM(c).eval()
    for p in tb.parameters():  # random norm weights too, so the rotary permutation of QK-norm is tested
        p.data.add_(0.1 * torch.randn_like(p))
    hf = Qwen3ForCausalLM(Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=tb.blocks[0].mlp.g.out_features,
                                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                      max_position_embeddings=32, rope_theta=c.rope_theta, rms_norm_eps=1e-6,
                                      tie_word_embeddings=True)).eval()
    hf.load_state_dict(convert_weights(tb.state_dict(), c.to_dict()), strict=False)
    hf.tie_weights()
    x = torch.randint(0, 128, (2, 20))
    with torch.no_grad():
        assert (tb(x) - hf(x).logits).abs().max() < 1e-4


def test_last_checkpoint_takes_the_newest_whole_one(tmp_path):
    import os

    from training.checkpoints import complete, last_checkpoint, write_manifest

    assert last_checkpoint(str(tmp_path / "none")) is None
    full = {"model.safetensors": 64, "optimizer.pt": 128, "scheduler.pt": 8, "trainer_state.json": 4}

    def ck(step, files=full, manifest=True):
        d = tmp_path / f"checkpoint-{step}"
        d.mkdir()
        for f, n in files.items():
            (d / f).write_bytes(b"\0" * n)
        if manifest:
            write_manifest(str(d))
        return d

    ck(200), ck(400)
    (ck(600) / "optimizer.pt").unlink()   # the runtime stopped before Drive had uploaded it
    (ck(800) / "optimizer.pt").write_bytes(b"\0" * 5)   # or with part of it
    ck(1000, {"model.safetensors": 64}, manifest=False)   # cut off while being saved
    (tmp_path / "final").mkdir()
    assert complete(str(tmp_path / "checkpoint-400")) and not complete(str(tmp_path / "checkpoint-600"))
    assert last_checkpoint(str(tmp_path)) == str(tmp_path / "checkpoint-400") and len(os.listdir(tmp_path)) == 6
    assert last_checkpoint(str(tmp_path), clean=True) == str(tmp_path / "checkpoint-400")
    assert sorted(os.listdir(tmp_path)) == ["checkpoint-200", "checkpoint-400", "final"]

    for d in ("checkpoint-200", "checkpoint-400"):   # nothing whole: every checkpoint goes
        os.remove(tmp_path / d / "manifest.json")
    assert last_checkpoint(str(tmp_path), clean=True) is None and os.listdir(tmp_path) == ["final"]
    (tmp_path / "final" / "manifest.json").write_text("[]")
    assert not complete(str(tmp_path / "final"))


def test_manifest_callback_writes_into_the_saved_checkpoint(tmp_path):
    from types import SimpleNamespace

    from training.checkpoints import complete
    from training.cpt import manifest_callback

    d = tmp_path / "checkpoint-7"
    d.mkdir()
    (d / "trainer_state.json").write_text("{}")
    manifest_callback().on_save(SimpleNamespace(output_dir=str(tmp_path)),
                                SimpleNamespace(global_step=7, is_world_process_zero=True), None)
    assert complete(str(d))


class _FakeDrive:
    """Drive v3's files().list/delete on an in-memory tree, for the queries training/drive_trash.py sends."""

    def __init__(self, items):
        self.items = {i["id"]: i for i in items}   # id -> {id, name, parent, folder, trashed}
        self.deleted = []

    def files(self):
        return self

    def list(self, q, fields=None, pageSize=None, pageToken=None):
        import re

        from training.drive_trash import FOLDER

        parent = re.search(r"'([^']+)' in parents", q).group(1)
        name = re.search(r"name = '([^']+)'", q)
        trashed = "trashed = true" in q
        hits = [i for i in self.items.values() if i["parent"] == parent and i["trashed"] == trashed
                and (FOLDER not in q or i["folder"]) and (not name or i["name"] == name.group(1))]
        page = 2   # two per page, so the paging is used
        start = int(pageToken or 0)
        r = {"files": [{"id": i["id"], "name": i["name"]} for i in hits[start:start + page]]}
        if start + page < len(hits):
            r["nextPageToken"] = str(start + page)
        return _Exec(r)

    def delete(self, fileId):
        def gone(i):   # an item and everything under it
            self.deleted.append(i)
            del self.items[i]
            for c in [c for c in self.items if self.items[c]["parent"] == i]:
                gone(c)

        gone(fileId)
        return _Exec(None)


class _Exec:
    def __init__(self, r):
        self.r = r

    def execute(self):
        return self.r


def test_drive_trash_purges_only_the_runs_trash():
    from training.drive_trash import folder_ids, purge

    def it(i, parent, folder=False, trashed=False, name=None):
        return {"id": i, "name": name or i, "parent": parent, "folder": folder, "trashed": trashed}

    d = _FakeDrive([
        it("ck", "root", folder=True, name="meiteilon4b_ckpt"),
        it("cpt", "ck", folder=True), it("c80", "cpt", folder=True, trashed=True),
        it("c80w", "c80", trashed=True), it("c80o", "c80", trashed=True),   # trashed with their folder
        it("c160", "cpt", folder=True), it("c160w", "c160"), it("c160x", "c160", trashed=True),
        it("embed", "ck", folder=True, trashed=True), it("embedw", "embed"),   # a stage folder removed whole
        it("fin", "cpt", folder=True), it("finw", "fin"), it("cpt2", "cpt", trashed=True),
        it("other", "root", folder=True), it("mine", "other", trashed=True),   # the user's own trash elsewhere
        it("oldck", "root", folder=True, trashed=True, name="meiteilon4b_ckpt"),
    ])
    assert folder_ids(d, "meiteilon4b_ckpt") == ["ck"] and folder_ids(d, "meiteilon4b_ckpt/cpt") == ["cpt"]
    assert folder_ids(d, "missing") == [] and folder_ids(d, "other/cpt") == []
    assert purge(d, "ck") == 4   # embed, c80, c160x and cpt2, with what is inside them
    assert set(d.deleted) == {"embed", "embedw", "c80", "c80w", "c80o", "c160x", "cpt2"}
    assert {"ck", "cpt", "c160", "c160w", "fin", "finw", "other", "mine", "oldck"} <= set(d.items)
    assert purge(d, "ck") == 0


def test_drive_trash_start(monkeypatch):
    import sys
    import time
    import types

    from training import drive_trash

    d = _FakeDrive([
        {"id": "ck", "name": "meiteilon4b_ckpt", "parent": "root", "folder": True, "trashed": False},
        {"id": "c80", "name": "checkpoint-80", "parent": "ck", "folder": True, "trashed": True},
        {"id": "c160", "name": "checkpoint-160", "parent": "ck", "folder": True, "trashed": False},
    ])
    colab = types.ModuleType("google.colab")
    colab.auth = types.SimpleNamespace(authenticate_user=lambda: None)
    disc = types.ModuleType("googleapiclient.discovery")
    disc.build = lambda *a, **k: d
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setitem(sys.modules, "googleapiclient", types.ModuleType("googleapiclient"))
    monkeypatch.setitem(sys.modules, "googleapiclient.discovery", disc)
    monkeypatch.setattr(drive_trash, "_running", [])
    said = []
    assert drive_trash.start("meiteilon4b_ckpt", every=3600, log=said.append)
    for _ in range(200):   # the thread's first round
        if said:
            break
        time.sleep(0.05)
    assert said == ["[Drive trash: 1 replaced checkpoint item(s) deleted for good]"] and d.deleted == ["c80"]
    assert drive_trash.start("meiteilon4b_ckpt", log=said.append) and len(drive_trash._running) == 1

    monkeypatch.setattr(drive_trash, "_running", [])
    monkeypatch.setitem(sys.modules, "googleapiclient.discovery", None)   # no Drive API: a warning, and no thread
    assert not drive_trash.start("meiteilon4b_ckpt", log=said.append)
    assert "cannot be emptied from Drive's trash" in said[-1] and drive_trash._running == []
