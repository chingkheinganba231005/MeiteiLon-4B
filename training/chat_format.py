"""Qwen-style chat rendering shared by SFT, GRPO and evaluation (one place, so train == test).

A turn is rendered as  <|im_start|>{role}\\n{content}<|im_end|>\\n .  The assistant reply starts with a
<think> block: reasoning examples put their chain of thought inside it; direct answers use an empty
block (exactly what Qwen3.5's own template emits with thinking disabled).
"""
from __future__ import annotations

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
SYSTEM_MNI = "ꯅꯍꯥꯛ ꯃꯤꯇꯩꯂꯣꯟꯗ ꯄꯥꯎꯈꯨꯝ ꯄꯤꯕ ꯃꯇꯦꯡ ꯄꯥꯡꯕ ꯑꯃꯅꯤ꯫"  # "You are an assistant that answers in Meiteilon."


def render_prompt(messages: list[dict], think: bool = True, system: str | None = None) -> str:
    msgs = list(messages)
    if system and (not msgs or msgs[0]["role"] != "system"):
        msgs = [{"role": "system", "content": system}] + msgs
    s = "".join(f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n" for m in msgs)
    s += f"{IM_START}assistant\n<think>\n"
    if not think:
        s += "\n</think>\n\n"
    return s


def render_completion(answer: str, reasoning: str | None = None) -> str:
    """Completion text that follows render_prompt(..., think=bool(reasoning))."""
    if reasoning:
        return f"{reasoning.strip()}\n</think>\n\n{answer.strip()}{IM_END}"
    return f"{answer.strip()}{IM_END}"


def split_reasoning(completion: str) -> tuple[str, str]:
    """(reasoning, answer) from a generated completion (generation starts inside <think>)."""
    text = completion.split(IM_END)[0]
    if "</think>" in text:
        r, a = text.split("</think>", 1)
        return r.strip(), a.strip()
    return "", text.strip()
