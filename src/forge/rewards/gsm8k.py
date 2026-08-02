"""GSM8K exact-match reward. Data: openai/grade-school-math raw JSONL, cached via stdlib."""

import json
import random
import re
import urllib.request
from pathlib import Path

from forge.rewards.format import format_reward

DATA_URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/master"
    "/grade_school_math/data/{split}.jsonl"
)
CACHE_DIR = Path.home() / ".cache" / "forge-mlx" / "gsm8k"
PROMPT = "{q}\n\nThink step by step, then give only the final number inside <answer></answer> tags."
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def _norm(s: str) -> str:
    s = s.strip().replace(",", "").replace("$", "").rstrip("%").rstrip(".")
    try:
        f = float(s)
        return str(int(f)) if f == int(f) else str(f)
    except (ValueError, OverflowError):
        return s


def gold_answer(answer_field: str) -> str:
    return _norm(answer_field.split("####")[-1])


def extract_answer(completion: str) -> str | None:
    m = _ANSWER_RE.findall(completion)
    return _norm(m[-1]) if m else None


def make_reward(gold: str):
    gold = _norm(gold)

    def reward(prompt: str, completion: str) -> float:
        correct = extract_answer(completion) == gold
        return 0.9 * float(correct) + 0.1 * format_reward(prompt, completion)

    return reward


def _dataset(split: str = "train", path: Path | None = None) -> list[dict]:
    path = path or CACHE_DIR / f"{split}.jsonl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL.format(split=split), path)
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def examples(n: int, seed: int = 0, split: str = "train", path: Path | None = None) -> list:
    data = _dataset(split, path)
    rng = random.Random(seed)
    picked = rng.sample(data, min(n, len(data)))
    return [(PROMPT.format(q=d["question"]), make_reward(gold_answer(d["answer"]))) for d in picked]
