"""Export a Track B model to a standard transformers model (Qwen3ForCausalLM) plus a fast tokenizer.

The Track B model is Qwen3-shaped (RMSNorm, SwiGLU, grouped-query attention, QK-norm, tied
embeddings). Two differences are handled here:
  * rotary pairs: Track B rotates interleaved dimension pairs (0,1), (2,3), ...; transformers rotates
    (i, i + d/2). Permuting the rows of the q/k projections (and the QK-norm weights) inside every
    head maps one onto the other exactly.
  * vocabulary: Track B uses a compact vocabulary (the ids seen in training; 0 = <eos>, 1 = <unk>).
    The exported tokenizer is the Mayek-extended Qwen3.5 BPE restricted to that vocabulary: tokens and
    merges outside it are removed, so a rare word falls back to smaller pieces the model knows.
    Every text starts with <|endoftext|>, as in training (documents follow an <eos>).

The script checks the exported logits against the Track B model and the exported tokenizer against
the training encoder, and writes the numbers to <out>/export_check.json.

Usage:
  python -m trackb.export_hf --run $MM_DATA/runs/final16k-v3 --data $MM_DATA/tok/qwen35-mayek16k-v3 \
      --out $MM_DATA/hf/mayek-tinylm
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trackb.model import Config, MayekLM  # noqa: E402

EOS, UNK = "<|endoftext|>", "<unk>"


def load_trackb(run: str):
    path = os.path.join(run, "model.pt")
    if not os.path.exists(path):  # run still training: use the last checkpoint
        path = os.path.join(run, "ckpt.pt")
    st = torch.load(path, map_location="cpu", weights_only=False)
    model = MayekLM(Config(**st["cfg"]))
    model.load_state_dict(st["model"])
    return model.eval(), st["cfg"], st.get("step")


def build_tokenizer(src_tokenizer_json: str, compact_vocab: list[int]):
    """Restrict the BPE to the compact vocabulary plus what it is built from (all 256 byte symbols and
    every intermediate merge result), so words made of known tokens split exactly as in training.
    Returns (tokenizer, number of compact ids, ids of the added building-block tokens)."""
    from tokenizers import Tokenizer, pre_tokenizers

    t = json.load(open(src_tokenizer_json, encoding="utf-8"))
    inv = {i: s for s, i in t["model"]["vocab"].items()}
    vocab = {EOS: 0, UNK: 1}
    for cid, oid in enumerate(compact_vocab):
        if oid >= 0:
            vocab[inv[oid]] = cid
    n_compact = len(compact_vocab)
    pairs = [tuple(m) if isinstance(m, list) else tuple(m.split(" ", 1)) for m in t["model"]["merges"]]
    made_by = {}
    for a, b in pairs:
        made_by.setdefault(a + b, (a, b))
    need, stack = set(vocab), list(vocab)
    while stack:  # ancestors of every compact token
        for x in made_by.get(stack.pop(), ()):
            if x not in need:
                need.add(x)
                stack.append(x)
    need.update(pre_tokenizers.ByteLevel.alphabet())
    extra = sorted(need - set(vocab), key=lambda x: t["model"]["vocab"].get(x, 1 << 30))
    for x in extra:
        vocab[x] = len(vocab)
    merges = [[a, b] for a, b in pairs if a in vocab and b in vocab and a + b in vocab]
    t["model"].update(vocab=vocab, merges=merges, unk_token=UNK, byte_fallback=False)
    t["added_tokens"] = [
        {"id": i, "content": c, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False,
         "special": True} for i, c in ((0, EOS), (1, UNK))]
    t["post_processor"] = {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": EOS, "type_id": 0}},
                                                                    {"Sequence": {"id": "A", "type_id": 0}}],
                           "pair": [{"SpecialToken": {"id": EOS, "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                                    {"Sequence": {"id": "B", "type_id": 1}}],
                           "special_tokens": {EOS: {"id": EOS, "ids": [0], "tokens": [EOS]}}}
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(json.dumps(t)), bos_token=EOS,
                                  eos_token=EOS, unk_token=UNK, pad_token=EOS)
    return tok, n_compact, list(range(n_compact, n_compact + len(extra)))


def convert_weights(sd: dict, cfg: dict) -> dict:
    h, kv = cfg["n_heads"], cfg["n_kv_heads"]
    hd = cfg["d_model"] // h
    perm = torch.cat([torch.arange(0, hd, 2), torch.arange(1, hd, 2)])  # interleaved -> half-split rotary

    def rows(w, n):
        return w.view(n, hd, -1)[:, perm, :].reshape(n * hd, -1).contiguous()

    out = {"model.embed_tokens.weight": sd["emb.weight"], "model.norm.weight": sd["norm.w"]}
    for i in range(cfg["n_layers"]):
        p, q = f"blocks.{i}.", f"model.layers.{i}."
        out.update({
            q + "input_layernorm.weight": sd[p + "n1.w"],
            q + "post_attention_layernorm.weight": sd[p + "n2.w"],
            q + "self_attn.q_proj.weight": rows(sd[p + "attn.q.weight"], h),
            q + "self_attn.k_proj.weight": rows(sd[p + "attn.k.weight"], kv),
            q + "self_attn.v_proj.weight": sd[p + "attn.v.weight"],
            q + "self_attn.o_proj.weight": sd[p + "attn.o.weight"],
            q + "self_attn.q_norm.weight": sd[p + "attn.qn.w"][perm].contiguous(),
            q + "self_attn.k_norm.weight": sd[p + "attn.kn.w"][perm].contiguous(),
            q + "mlp.gate_proj.weight": sd[p + "mlp.g.weight"],
            q + "mlp.up_proj.weight": sd[p + "mlp.u.weight"],
            q + "mlp.down_proj.weight": sd[p + "mlp.d.weight"],
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True, help="Track B data dir (vocab.json, meta.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check-docs", type=int, default=300)
    args = ap.parse_args()
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    tb, cfg, step = load_trackb(args.run)
    meta = json.load(open(os.path.join(args.data, "meta.json")))
    compact = json.load(open(os.path.join(args.data, "vocab.json")))
    tok, n_compact, extra_ids = build_tokenizer(os.path.join(meta["tokenizer"], "tokenizer.json"), compact)
    sd = tb.state_dict()
    n_rows = -(-(n_compact + len(extra_ids)) // 64) * 64
    emb = sd["emb.weight"][1].repeat(n_rows, 1)  # rows beyond the trained ones = <unk>, as in training
    emb[:n_compact] = sd["emb.weight"][:n_compact]
    sd["emb.weight"] = emb
    cfg = dict(cfg, vocab_size=n_rows)

    hcfg = Qwen3Config(vocab_size=cfg["vocab_size"], hidden_size=cfg["d_model"], intermediate_size=tb.blocks[0].mlp.g.out_features,
                       num_hidden_layers=cfg["n_layers"], num_attention_heads=cfg["n_heads"],
                       num_key_value_heads=cfg["n_kv_heads"], head_dim=cfg["d_model"] // cfg["n_heads"],
                       max_position_embeddings=cfg["max_seq"], rope_theta=cfg["rope_theta"], rms_norm_eps=1e-6,
                       tie_word_embeddings=True, attention_bias=False, hidden_act="silu", bos_token_id=0,
                       eos_token_id=0, pad_token_id=0, torch_dtype="float32")
    hf = Qwen3ForCausalLM(hcfg).eval()
    missing, unexpected = hf.load_state_dict(convert_weights(sd, cfg), strict=False)
    missing = [m for m in missing if m != "lm_head.weight"]  # tied to the embeddings
    assert not missing and not unexpected, (missing, unexpected)
    hf.tie_weights()
    # never generate <unk> or the building-block tokens (they share the <unk> row)
    hf.generation_config.suppress_tokens = [1] + extra_ids + list(range(n_compact + len(extra_ids), n_rows))
    hf.generation_config.bos_token_id = hf.generation_config.eos_token_id = hf.generation_config.pad_token_id = 0

    os.makedirs(args.out, exist_ok=True)
    hf.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    c = json.load(open(os.path.join(args.out, "config.json")))
    c.setdefault("rope_theta", cfg["rope_theta"])  # older transformers read rope_theta, not rope_parameters
    c.setdefault("rope_scaling", None)
    json.dump(c, open(os.path.join(args.out, "config.json"), "w"), indent=2)
    tc_path = os.path.join(args.out, "tokenizer_config.json")
    tc = json.load(open(tc_path))
    tc["tokenizer_class"] = "PreTrainedTokenizerFast"  # loads in transformers 4.x and 5.x
    json.dump(tc, open(tc_path, "w"), indent=2, ensure_ascii=False)

    # --- checks: logits and tokenization ---
    rust = AutoTokenizer.from_pretrained(meta["tokenizer"]).backend_tokenizer
    to_compact = {oid: cid for cid, oid in enumerate(compact) if oid >= 0}
    hf2 = Qwen3ForCausalLM.from_pretrained(args.out).eval()
    tok2 = AutoTokenizer.from_pretrained(args.out)
    import glob

    import pyarrow.parquet as pq

    mm = os.environ.get("MM_DATA", "/home/user/mm_data")
    docs = []
    for f in sorted(glob.glob(os.path.join(mm, "corpus", "test", "native-*.parquet"))):
        docs += [d for d in pq.read_table(f, columns=["text"]).column("text").to_pylist()]
    docs = docs[: args.check_docs]
    same_docs, diff_tok, n_tok = 0, 0, 0
    for d in docs:
        ref = [to_compact.get(i, 1) for i in rust.encode(d, add_special_tokens=False).ids]
        got = tok2(d)["input_ids"]
        assert got[0] == 0
        got = got[1:]
        same_docs += ref == got
        n_tok += len(ref)
        diff_tok += abs(len(ref) - len(got)) if ref != got else 0
    with torch.no_grad():
        ids = torch.tensor([[0] + [to_compact.get(i, 1) for i in rust.encode(docs[0], add_special_tokens=False).ids][:300]])
        a = tb(ids)
        a = a[0] if isinstance(a, tuple) else a
        b = hf2(ids).logits
        diff = (a[..., :n_compact].float() - b[..., :n_compact].float()).abs().max().item()
        p_extra = torch.softmax(b.float(), -1)[..., n_compact:].sum(-1).mean().item()
        rt = tok2.decode(tok2(docs[1])["input_ids"], skip_special_tokens=True)
    res = {"step": step, "max_abs_logit_diff": diff, "docs_checked": len(docs), "docs_same_tokens": same_docs,
           "token_count_diff_frac": diff_tok / max(1, n_tok), "tokenizer_vocab": len(tok2), "compact_ids": n_compact, "building_block_ids": len(extra_ids),
           "mean_prob_on_building_blocks": p_extra,
           "decode_roundtrip_ok": rt == docs[1]}
    print(json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(args.out, "export_check.json"), "w"), indent=1)
    assert diff < 1e-3, "exported logits differ from the Track B model"


if __name__ == "__main__":
    main()
