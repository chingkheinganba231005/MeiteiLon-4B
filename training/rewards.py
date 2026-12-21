"""Verifiable rewards for GRPO on Meetei Mayek reasoning tasks.

All functions follow the TRL reward signature  f(prompts, completions, **dataset_columns) -> list[float].
Completions start inside the <think> block (see training/chat_format.py).

  correctness_reward  1.0 if the final answer matches the gold answer (math-verify for math; Mayek
                      digits are mapped to ASCII first), else 0.0
  format_reward       0.1 for a closed think block followed by a non-empty answer
  mayek_reward        up to 0.2 for writing in Meetei Mayek (purity of the letters in the reply);
                      keeps RL from drifting into English or Bengali script
"""
from __future__ import annotations

import re

from mayek.script import mayek_purity, to_ascii_digits
from training.chat_format import split_reasoning

BOXED = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _text(c) -> str:
    if isinstance(c, list):  # conversational completions
        return c[-1]["content"] if c else ""
    return c


def extract_answer(completion: str) -> str | None:
    _, ans = split_reasoning(completion)
    ans = to_ascii_digits(ans)
    m = BOXED.findall(ans)
    if m:
        return m[-1].strip()
    nums = NUMBER.findall(ans)
    return nums[-1].replace(",", "") if nums else None


def answers_match(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    gold = to_ascii_digits(str(gold)).strip()
    try:
        from math_verify import parse, verify

        g = parse(f"${gold}$") or parse(gold)
        p = parse(f"${pred}$") or parse(pred)
        if g and p and verify(g, p):
            return True
    except Exception:
        pass
    try:
        return abs(float(pred.replace(",", "")) - float(gold.replace(",", ""))) < 1e-6
    except ValueError:
        return pred.strip() == gold


def correctness_reward(prompts, completions, answer, **kw):
    return [1.0 if answers_match(extract_answer(_text(c)), a) else 0.0 for c, a in zip(completions, answer)]


def format_reward(prompts, completions, **kw):
    out = []
    for c in completions:
        t = _text(c)
        r, a = split_reasoning(t)
        out.append(0.1 if ("</think>" in t and r and a) else 0.0)
    return out


def mayek_reward(prompts, completions, **kw):
    out = []
    for c in completions:
        r, a = split_reasoning(_text(c))
        body = re.sub(r"\\boxed\{[^}]*\}|[\d.,+\-*/=()]", " ", f"{r} {a}")
        out.append(0.2 * mayek_purity(body))
    return out
