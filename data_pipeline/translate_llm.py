"""Translate English text into Meetei Mayek Manipuri with an instruction-tuned LLM.

Works with any OpenAI-compatible chat endpoint:
  * Hugging Face Inference Providers   --base-url https://router.huggingface.co/v1  (billed to the HF account)
  * a vLLM server on the GPU box       --base-url http://localhost:8000/v1
Results are cached (JSONL keyed by a hash of model+text), so interrupted jobs resume for free.

Quality controls applied to every translation:
  * every number in the source must appear in the output (by value, ASCII or Mayek digits; 2..10
    may be spelled as Manipuri number words)
  * quantity words survive: half / twice / triple / quarter / third need their Mayek stems, and a
    Mayek fraction ("ꯁꯔꯨꯛ ꯑꯍꯨꯝ ꯊꯣꯛꯄ...") needs that fraction in the source
  * the output must be mostly Meetei Mayek letters (purity >= 0.8)
  * LaTeX / \\boxed{} spans are preserved verbatim

Usage as a library:  Translator(model, base_url).translate_many(list_of_texts) -> list[str | None]
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mayek.script import mayek_purity, to_ascii_digits  # noqa: E402

MM = os.environ.get("MM_DATA", "/home/user/mm_data")

SYSTEM = (
    "You are an expert translator from English into Manipuri (Meiteilon). Write the translation ONLY in "
    "Meetei Mayek script (Unicode block U+ABC0-U+ABFF), never in Bengali script or Latin transliteration. "
    "Use natural, grammatical Manipuri as written in Manipur today (lonsum letters for syllable codas, "
    "cheikhei ꯫ as the full stop). Keep every number, unit, name, mathematical expression and LaTeX exactly "
    "as in the source (numbers may be written with Mayek digits). Output only the translation."
)

NUM = re.compile(r"\d+(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?")  # 1,250,000 / 12,50,000 / 1.50
# Manipuri number words 2..10 ("4 times as many" is often translated as ꯃꯔꯤ ꯍꯦꯟꯅ); 1 is left out
# because ꯑꯃ is also the indefinite article. A word counts only with case/ordinal suffixes after it.
NUM_WORDS = {"2": ["ꯑꯅꯤ"], "3": ["ꯑꯍꯨꯝ"], "4": ["ꯃꯔꯤ"], "5": ["ꯃꯉꯥ"], "6": ["ꯇꯔꯨꯛ"], "7": ["ꯇꯔꯦꯠ"],
             "8": ["ꯅꯤꯄꯥꯟ", "ꯅꯤꯄꯥꯜ"], "9": ["ꯃꯥꯄꯟ", "ꯃꯥꯄꯜ"], "10": ["ꯇꯔꯥ"]}
_SUFFIX = re.compile("(?:ꯔꯛ|ꯂꯛ|ꯃꯛ|ꯁꯨꯕ|ꯅꯥ|ꯅ|ꯒꯤ|ꯀꯤ|ꯗꯥ|ꯗ|ꯇꯥ|ꯇ|ꯁꯨ|ꯕꯨ|ꯄꯨ|ꯅꯤ|ꯗꯒꯤ|ꯇꯒꯤ|ꯁꯤꯡ)*")


def _value(n: str) -> str:
    """'1,250.50' -> '1250.5', '00' -> '0': compare numbers by value, not by spelling."""
    n = n.replace(",", "")
    if "." in n:
        n = n.rstrip("0").rstrip(".")
    return n.lstrip("0") or "0"


def _number_words(out: str) -> list[str]:
    vals = []
    for w in re.findall(r"[\uabc0-\uabff]+", out):
        for v, stems in NUM_WORDS.items():
            if any(w.startswith(st) and _SUFFIX.fullmatch(w[len(st):]) for st in stems):
                vals.append(v)
    return vals


def numbers_preserved(src: str, out: str, words: bool = True) -> bool:
    """Every number of the source must appear in the output (by value, ASCII or Mayek digits).
    Whole hours lose their ':00' ("1:00 PM" -> ꯄꯨꯡ 1). With words=True a missing 2..10 may be
    written as a Manipuri number word instead."""
    src = re.sub(r"(\d):00\b", r"\1", src)
    # numbers in fractions must stay digits: word order cannot be checked (ꯁꯔꯨꯛ ꯃꯔꯤ ꯊꯣꯛꯄꯒꯤ ꯃꯉꯥ is 5/4, not 4/5)
    # fractions are found among the same number tokens, so "3.5/7" is 3.5 and 7, never 5 and 7
    toks = NUM.findall(src)
    gaps = [g for g in NUM.split(src)][1:-1]
    in_frac = [False] * len(toks)
    for i, gap in enumerate(gaps):
        if re.fullmatch(r"\s*/\s*", gap):
            in_frac[i] = in_frac[i + 1] = True
    frac = sorted(_value(n) for n, f in zip(toks, in_frac) if f)
    want = sorted(_value(n) for n, f in zip(toks, in_frac) if not f)
    pool = [_value(n) for n in NUM.findall(to_ascii_digits(out))]
    spelled = _number_words(out) if words else []
    for n in frac:
        if n not in pool:
            return False
        pool.remove(n)
    for n in want:
        if n in pool:
            pool.remove(n)
        elif n in spelled:
            spelled.remove(n)
        else:
            return False
    return True


# English quantity words and the Mayek stems that must appear for them (checked against BPCC usage).
# IndicTrans2 sometimes drops them ("half as many" -> "as many") or turns "half" into a third.
QUANTITY_WORDS = {
    r"half|halves|halved": ["ꯈꯥꯏ", "ꯍꯥꯐ", "ꯁꯔꯨꯛ ꯑꯅꯤ ꯊꯣꯛꯄ"],
    r"twice|double|doubled|doubles": ["ꯑꯅꯤ", "ꯗꯕꯜ"],
    r"triple|tripled|triples|thrice": ["ꯑꯍꯨꯝ", "ꯇ꯭ꯔꯤꯄꯜ"],
    r"quarter|quarters": ["ꯃꯔꯤ", "ꯀ꯭ꯋꯥꯔꯇꯔ", "ꯀ꯭ꯋꯥꯇꯔ"],
    r"third|thirds": ["ꯑꯍꯨꯝ"],
}
# a Mayek fraction "ꯁꯔꯨꯛ <n> ꯊꯣꯛꯄ..." ("<n> parts") needs a fraction with that denominator in the source
_FRACTION_MNI = re.compile("ꯁꯔꯨꯛ (ꯑꯅꯤ|ꯑꯍꯨꯝ|ꯃꯔꯤ|ꯃꯉꯥ|ꯇꯔꯨꯛ|ꯇꯔꯦꯠ|ꯅꯤꯄꯥꯟ|ꯃꯥꯄꯟ|ꯇꯔꯥ|[0-9\uabf0-\uabf9]+) ꯊꯣꯛꯄ")
_DENOM_EN = {"ꯑꯅꯤ": r"half|halves|halved|/ ?2\b", "ꯑꯍꯨꯝ": r"thirds?\b|/ ?3\b", "ꯃꯔꯤ": r"quarters?|fourths?|/ ?4\b",
             "ꯃꯉꯥ": r"fifths?|/ ?5\b", "ꯇꯔꯨꯛ": r"sixths?|/ ?6\b", "ꯇꯔꯦꯠ": r"sevenths?|/ ?7\b",
             "ꯅꯤꯄꯥꯟ": r"eighths?|/ ?8\b", "ꯃꯥꯄꯟ": r"ninths?|/ ?9\b", "ꯇꯔꯥ": r"tenths?|/ ?10\b"}


def quantity_words_preserved(src: str, out: str) -> bool:
    low = src.lower()
    for pat, stems in QUANTITY_WORDS.items():
        if re.search(rf"\b(?:{pat})\b", low) and not any(st in out for st in stems):
            return False
    for m in _FRACTION_MNI.finditer(out):
        d = m.group(1)
        pat = _DENOM_EN.get(d, rf"/ ?{to_ascii_digits(d)}\b")
        if not re.search(pat, low) and "%" not in low and "percent" not in low:
            return False
    return True


def check(src: str, out: str, min_purity: float = 0.8) -> bool:
    if not out:
        return False
    body = re.sub(r"\$[^$]*\$|\\\w+\{[^}]*\}", " ", out)
    return mayek_purity(body) >= min_purity and numbers_preserved(src, out) and quantity_words_preserved(src, out)


class Translator:
    def __init__(self, model: str, base_url: str, api_key: str | None = None, few_shot: list[tuple[str, str]] | None = None,
                 cache: str | None = None, temperature: float = 0.2, max_tokens: int = 2048):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key or os.environ.get("HF_TOKEN", "none"))
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.few_shot = few_shot or []
        self.cache_path = cache or os.path.join(MM, "cache", f"translate_{model.replace('/', '_')}.jsonl")
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        self.cache = {}
        if os.path.exists(self.cache_path):
            for line in open(self.cache_path, encoding="utf-8"):
                r = json.loads(line)
                self.cache[r["key"]] = r["out"]
        self.lock = threading.Lock()

    def _key(self, text):
        return hashlib.sha1(f"{self.model}\x00{text}".encode()).hexdigest()

    def _messages(self, text):
        m = [{"role": "system", "content": SYSTEM}]
        for en, mni in self.few_shot:
            m += [{"role": "user", "content": en}, {"role": "assistant", "content": mni}]
        return m + [{"role": "user", "content": text}]

    def translate(self, text: str, retries: int = 2) -> str | None:
        k = self._key(text)
        if k in self.cache:
            out = self.cache[k]
            return out if check(text, out or "") else None
        out = None
        for attempt in range(retries + 1):
            try:
                r = self.client.chat.completions.create(
                    model=self.model, messages=self._messages(text), max_tokens=self.max_tokens,
                    temperature=self.temperature if attempt == 0 else 0.7)
                out = (r.choices[0].message.content or "").strip()
                out = re.sub(r"^<think>.*?</think>\s*", "", out, flags=re.S)
            except Exception as e:  # network / rate limit: retry
                print("translate error:", type(e).__name__, str(e)[:120], flush=True)
                out = None
            if out and check(text, out):
                break
        with self.lock:
            self.cache[k] = out
            with open(self.cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": k, "src": text, "out": out}, ensure_ascii=False) + "\n")
        return out if out and check(text, out) else None

    def translate_many(self, texts: list[str], workers: int = 8) -> list[str | None]:
        with ThreadPoolExecutor(workers) as ex:
            return list(ex.map(self.translate, texts))


def flores_few_shot(n: int = 4) -> list[tuple[str, str]]:
    """A few FLORES *dev* pairs as demonstrations (evaluation uses devtest)."""
    p = os.path.join(MM, "bench", "flores_dev.jsonl")
    rows = [json.loads(l) for l in open(p, encoding="utf-8")][:200]
    rows = sorted(rows, key=lambda r: abs(len(r["en"]) - 120))[:n]
    return [(r["en"], r["mni_mtei"]) for r in rows]
