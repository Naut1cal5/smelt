"""Format reward: partial credit for exactly one well-formed <answer> block near the end."""

import random
import re

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def format_reward(prompt: str, completion: str) -> float:
    score = 0.0
    if "<answer>" in completion:
        score += 0.25
    if "</answer>" in completion:
        score += 0.25
    matches = _ANSWER_RE.findall(completion)
    if len(matches) == 1 and matches[0].strip():
        score += 0.25
    if matches and len(completion.rsplit("</answer>", 1)[-1].strip()) <= 10:
        score += 0.25
    return score


def examples(n: int, seed: int = 0) -> list:
    """Synthetic arithmetic prompts for the smoke tier; reward is format-only by design."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        a, b = rng.randint(2, 99), rng.randint(2, 99)
        out.append(
            (
                f"What is {a} + {b}? Reply with only the sum inside <answer></answer> tags.",
                format_reward,
            )
        )
    return out
