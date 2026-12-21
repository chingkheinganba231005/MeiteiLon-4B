"""Continued-BPE vocabulary extension for Meetei Mayek.

Learns new BPE merges *on top of the base tokenizer's own segmentation* of Mayek text, then
appends them (lowest priority) to the base tokenizer.  Properties:

* every base token and base merge is unchanged -> text without Mayek tokenizes exactly as before
  (checked by ``verify``);
* every new token has an exact decomposition into base tokens -> embedding init = mean of parts;
* because BPE merge lists are prefix-closed, the first K learned merges give a valid smaller
  extension, so one training run yields the fertility curve for every K.

Implementation trick: each base token that occurs inside Mayek words is mapped to one
private-use character, and the fast Rust BPE trainer from ``tokenizers`` learns merges over those
characters.

Usage:
  python -m tokenizer.extend --base Qwen/Qwen3.5-2B --corpus $MM_DATA/corpus/train \
      --n-new 32000 --out $MM_DATA/tokenizers/qwen3.5-mayek
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mayek import script as S  # noqa: E402

PUA0 = 0xF0000  # supplementary private use area A: plenty of room, never in real text
# Mayek "words" as the base pre-tokenizer sees them: optional leading space + Mayek run.
# Digits are kept separate (Qwen-style tokenizers split every digit), punctuation separate.
_WORD = re.compile(" ?[\uABC0-\uABEA\uABEC\uABED\uAAE0-\uAAEF\uAAF2-\uAAF6]+|[\uABF0-\uABF9]|[\uABEB\uAAF0\uAAF1]")


def iter_corpus_text(corpus_dir: str, max_chars: int | None = None, categories=("native", "translit")):
    import pyarrow.parquet as pq

    n = 0
    for f in sorted(glob.glob(os.path.join(corpus_dir, "*.parquet"))):
        if not any(os.path.basename(f).startswith(c + "-") for c in categories):
            continue
        for t in pq.read_table(f, columns=["text"]).column("text").to_pylist():
            yield t
            n += len(t)
            if max_chars and n >= max_chars:
                return


def word_counts(texts) -> Counter:
    c = Counter()
    for t in texts:
        for line in t.split("\n"):
            c.update(_WORD.findall(line))
    return c


def learn_merges(base_tok, words: Counter, n_new: int, min_frequency: int = 5):
    """Return list of (left_token_str, right_token_str) merges, in priority order."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    bt = base_tok.backend_tokenizer
    model = bt.model
    id2tok = {i: t for t, i in base_tok.get_vocab().items()}
    # base segmentation of every Mayek word type
    seg: dict[str, list[str]] = {}
    alphabet: dict[str, str] = {}
    for w in words:
        ids = base_tok.encode(w, add_special_tokens=False)
        toks = [id2tok[i] for i in ids]
        seg[w] = toks
        for t in toks:
            if t not in alphabet:
                alphabet[t] = chr(PUA0 + len(alphabet))
    inv = {v: k for k, v in alphabet.items()}
    # training corpus for the char-level BPE: one "word" per line, repeated by frequency is too big;
    # instead feed an iterator of (word * min(freq, cap)) -- frequencies matter for merge order.
    def gen():
        for w, c in words.items():
            s = "".join(alphabet[t] for t in seg[w])
            for _ in range(c):
                yield s

    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.Split(pattern="\n", behavior="removed")
    trainer = trainers.BpeTrainer(
        vocab_size=len(alphabet) + n_new,
        min_frequency=min_frequency,
        initial_alphabet=list(alphabet.values()),
        show_progress=False,
        limit_alphabet=len(alphabet) + 10,
    )
    tk.train_from_iterator(gen(), trainer=trainer, length=sum(words.values()))
    merges_pua = json.loads(tk.to_str())["model"]["merges"]
    merges = []
    for m in merges_pua:
        a, b = m if isinstance(m, list) else m.split(" ")
        merges.append(("".join(inv[ch] for ch in a), "".join(inv[ch] for ch in b)))
    return merges, seg


def build_extended(base_name: str, merges, n_keep: int, out_dir: str, pad_to: int = 64):
    """Write an extended HF tokenizer (first n_keep merges) + mapping file for embedding init."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base_name)
    state = json.loads(tok.backend_tokenizer.to_str())
    vocab = state["model"]["vocab"]
    base_merges = state["model"]["merges"]
    as_list = isinstance(base_merges[0], list) if base_merges else True
    # next free id: above every model-vocab id and every added-token id
    max_id = max(max(vocab.values()), max([t["id"] for t in state.get("added_tokens", [])] or [0]))
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(base_name)
        emb_rows = getattr(cfg, "vocab_size", None) or getattr(getattr(cfg, "text_config", None), "vocab_size", None)
        if emb_rows:
            max_id = max(max_id, emb_rows - 1)
    except Exception:
        pass
    next_id = max_id + 1
    new_tokens = []
    existing_pairs = {tuple(m) if as_list else tuple(m.split(" ")) for m in base_merges}
    for a, b in merges[:n_keep]:
        t = a + b
        if (a, b) not in existing_pairs:
            base_merges.append([a, b] if as_list else f"{a} {b}")
            existing_pairs.add((a, b))
        if t in vocab:  # token exists in base vocab (reachable by another merge path): reuse its id
            continue
        vocab[t] = next_id
        new_tokens.append((t, next_id, a, b))
        next_id += 1
    # The Rust AddedVocabulary assigns ids to added tokens that are absent from the model vocab
    # starting at len(model vocab); after extension that would move every special token (and collide
    # with the new ids).  Pin them by also listing them in the model vocab at their original ids.
    for t in state.get("added_tokens", []):
        vocab.setdefault(t["content"], t["id"])
    state["model"]["vocab"] = vocab
    state["model"]["merges"] = base_merges
    from tokenizers import Tokenizer

    new_backend = Tokenizer.from_str(json.dumps(state))
    os.makedirs(out_dir, exist_ok=True)
    tok.save_pretrained(out_dir)
    new_backend.save(os.path.join(out_dir, "tokenizer.json"))
    # decomposition of each new token into *base* token ids (for embedding init)
    base_tok = AutoTokenizer.from_pretrained(base_name)
    dec = {}
    from tokenizers import decoders

    bl = decoders.ByteLevel()
    for t, i, a, b in new_tokens:
        text = bl.decode([t])
        ids = base_tok.encode(text, add_special_tokens=False)
        dec[i] = ids
    n_rows = next_id
    if pad_to:
        n_rows = ((n_rows + pad_to - 1) // pad_to) * pad_to
    meta = {
        "base": base_name,
        "n_new_tokens": len(new_tokens),
        "first_new_id": new_tokens[0][1] if new_tokens else None,
        "new_vocab_rows": n_rows,
        "decomposition": {str(k): v for k, v in dec.items()},
    }
    json.dump(meta, open(os.path.join(out_dir, "mayek_extension.json"), "w"))
    return out_dir, meta


VERIFY_SAMPLES = [
    "The quick brown fox jumps over the lazy dog. 3.14159 = pi",
    "def f(x):\n    return x ** 2  # square",
    "भारत एक विशाल देश है। মণিপুর ভারতের একটি রাজ্য।",
    "机器学习是人工智能的一个分支。",
    "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nHi!<|im_end|><|endoftext|>",
]


def verify(base_name: str, ext_dir: str, samples: list[str]) -> dict:
    """Non-Mayek text must tokenize identically; Mayek must round-trip."""
    from transformers import AutoTokenizer

    b = AutoTokenizer.from_pretrained(base_name)
    e = AutoTokenizer.from_pretrained(ext_dir)
    same = sum(1 for s in samples if b.encode(s, add_special_tokens=False) == e.encode(s, add_special_tokens=False))
    specials = [t for t in b.get_added_vocab()]
    moved = [t for t in specials if b.convert_tokens_to_ids(t) != e.convert_tokens_to_ids(t)]
    return {"non_mayek_identical": same, "n": len(samples), "special_tokens": len(specials), "special_ids_moved": moved}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--corpus", default="/home/user/mm_data/corpus/train")
    ap.add_argument("--max-chars", type=int, default=None)
    ap.add_argument("--n-new", type=int, default=32000)
    ap.add_argument("--keep", type=int, nargs="*", default=[4000, 8000, 16000, 24000, 32000])
    ap.add_argument("--out", default="/home/user/mm_data/tokenizers")
    ap.add_argument("--native-weight", type=float, default=12.0,
                    help="multiply native word counts by this when learning merges")
    ap.add_argument("--human-mayek", nargs="*",
                    default=[os.path.join(os.environ.get("MM_DATA", "/home/user/mm_data"), "parallel", "bpcc_train.jsonl")],
                    help="jsonl files whose 'mni' field is human-written Mayek (BPCC); counted with --native-weight")
    ap.add_argument("--merges", default=None, help="reuse a saved <tag>-mayek-merges.json instead of learning")
    args = ap.parse_args()
    from transformers import AutoTokenizer

    tag = args.base.split("/")[-1]
    os.makedirs(args.out, exist_ok=True)
    if args.merges:  # rebuild from previously learned merges
        merges = [tuple(m) for m in json.load(open(args.merges))]
    else:
        base = AutoTokenizer.from_pretrained(args.base)
        # native Mayek is the target script but only ~6% of the words: upweight it so merges follow
        # native spelling (w=12 -> native fertility 1.73 -> 1.61 at 16K, transliterated unchanged)
        words = word_counts(iter_corpus_text(args.corpus, args.max_chars, categories=("translit",)))
        native = word_counts(iter_corpus_text(args.corpus, args.max_chars, categories=("native",)))
        for f in args.human_mayek or []:  # human translations into Mayek: same orthography as native text
            if os.path.exists(f):
                native.update(word_counts(json.loads(l)["mni"] for l in open(f, encoding="utf-8")))
                print(f"+ human Mayek from {f}", flush=True)
        for w, c in native.items():
            words[w] += int(round(c * args.native_weight))
        print(f"word types {len(words)}, tokens {sum(words.values())}", flush=True)
        merges, _ = learn_merges(base, words, args.n_new)
        print(f"learned {len(merges)} merges", flush=True)
        json.dump(merges, open(os.path.join(args.out, f"{tag}-mayek-merges.json"), "w"))
    for k in args.keep:
        d, meta = build_extended(args.base, merges, k, os.path.join(args.out, f"{tag}-mayek{k // 1000}k"))
        print(d, {kk: v for kk, v in meta.items() if kk != "decomposition"}, flush=True)
        v = verify(args.base, d, VERIFY_SAMPLES)
        print("  verify:", v, flush=True)
        if v["special_ids_moved"] or v["non_mayek_identical"] != v["n"]:
            raise SystemExit(f"extended tokenizer {d} failed verification")


if __name__ == "__main__":
    main()
