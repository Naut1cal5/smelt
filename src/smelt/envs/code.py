"""Sandboxed code-exec environment over MBPP. Data: google-research raw JSONL, stdlib-cached.

Split convention (MBPP README): task_id 601-974 train, 11-510 test (held-out eval).
Execution sandbox: smelt.rewards.code_exec (per-test `python -I` subprocess, rlimits,
random success marker).
"""

import json
import random
import urllib.request
from pathlib import Path

from smelt.rewards.code_exec import make_code_reward

DATA_URL = (
    "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl"
)
CACHE_DIR = Path.home() / ".cache" / "smelt" / "mbpp"
PROMPT = (
    "{text}\n\nWrite the solution as a Python function in a ```python code block. "
    "It must pass tests like:\n{example_test}"
)
_SPLITS = {"train": (601, 974), "test": (11, 510)}


def _dataset(split: str, path: Path | None = None) -> list[dict]:
    path = path or CACHE_DIR / "mbpp.jsonl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, path)
    lo, hi = _SPLITS[split]
    rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    return [r for r in rows if lo <= r["task_id"] <= hi]


class CodeEnv:
    """Single-turn: obs = problem statement, action = completion with a code block."""

    def __init__(self, split: str = "train", timeout_s: float = 5.0, path: Path | None = None):
        self.problems = _dataset(split, path)
        self.timeout_s = timeout_s
        self._reward = None

    def reset(self, seed: int) -> str:
        p = self.problems[random.Random(seed).randrange(len(self.problems))]
        setup = p.get("test_setup_code") or ""
        tests = [f"{setup}\n{t}" if setup else t for t in p["test_list"]]
        self._reward = make_code_reward(tests, self.timeout_s)
        return PROMPT.format(text=p["text"], example_test=p["test_list"][0])

    def step(self, action: str) -> tuple[str, float, bool]:
        return "", self._reward("", action), True
