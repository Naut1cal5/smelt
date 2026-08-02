# M0 (v0.1) — Single-Turn GRPO End-to-End Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** End-to-end single-turn GRPO training on QLoRA'd Qwen3 (0.6B smoke / 1.7B dev / 4B flagship) with verifiable rewards (format, GSM8K exact-match, sandboxed code-exec), a green `forge smoke` gate, and a reproducible benchmark protocol.

**Architecture:** One 4-bit frozen base weight copy serves rollout policy, trainer base, and GRPO reference (adapter scale toggled to 0 = free reference model). Synchronous rollout engine with shared prompt-prefix KV cache per group. Pure-function rewards. GRPO loss = token-mean clipped policy gradient + KL(k3) to reference.

**Tech Stack:** Python 3.11+, `uv`, `mlx` + `mlx-lm` (pinned via uv.lock), `ruff`, `pytest`. Stdlib everywhere else. Optional extra: `matplotlib` for plots.

**Scope notes (locked by spec — do not re-litigate):**
- `envs/` (Env protocol) is M1, not M0. v0.1 environment interface IS `RewardFn(prompt, completion) -> float`.
- 8B tier is SFT-only and M0 has no SFT trainer → registry carries only 0.6B/1.7B/4B; raw HF ids pass through.
- Overnight 4B benchmark run is a *command this plan delivers*, not something executed in-session.
- OOM policy: step-level catch → clear cache → retry once at half group size (logged loudly) → else abort with sizing hint.
- Known ceilings marked with `ponytail:` comments in code (lm-head chunking, seatbelt sandbox, optimizer-state resume fallback).

**File map:**

| File | Responsibility |
|---|---|
| `pyproject.toml` | project, deps, `forge` entry point, ruff/pytest config |
| `src/forge/__init__.py` | version |
| `src/forge/rewards/__init__.py` | `RewardFn` type, `Example`, `get_task()` registry |
| `src/forge/rewards/format.py` | format reward (partial-credit `<answer>` tags) + synthetic smoke prompts |
| `src/forge/rewards/gsm8k.py` | GSM8K fetch/cache (stdlib urllib), answer normalization, exact-match reward |
| `src/forge/rewards/code_exec.py` | sandboxed per-test subprocess code-exec reward |
| `src/forge/rollout.py` | `Trajectory`, `GroupRollout`, `RolloutEngine` (shared prefix cache) |
| `src/forge/trainer.py` | pure GRPO math + model load/LoRA/reference toggle + train loop + ckpt/resume |
| `src/forge/memory.py` | memory limits, polite preset, peak tracking, OOM retry |
| `src/forge/log.py` | JSONL run logs, sparkline, slope |
| `src/forge/cli.py` | `forge train / smoke / bench` (argparse) |
| `tests/test_format.py` `tests/test_gsm8k.py` `tests/test_code_exec.py` | reward units incl. adversarial |
| `tests/test_grpo_math.py` | golden tests: advantages, mask, loss/clip/KL |
| `tests/test_log_memory.py` | logger roundtrip, slope, sparkline, OOM-retry logic |
| `benchmarks/README.md` `benchmarks/plot.py` | reproducible protocol + plot script |
| `README.md` | gap, thesis, constraints, quickstart |

---

### Task 0: Scaffold

**Files:** Create `pyproject.toml`, `src/forge/__init__.py`; modify `.gitignore`.

- [ ] **Step 1: Branch**

```bash
git checkout -b feat/m0-grpo
```

- [ ] **Step 2: Write `pyproject.toml`**

```toml
[project]
name = "forge-mlx"
version = "0.1.0"
description = "Multi-turn, environment-in-the-loop agentic RL post-training for MLX/Apple Silicon"
requires-python = ">=3.11"
dependencies = ["mlx>=0.29", "mlx-lm>=0.28"]

[project.optional-dependencies]
plot = ["matplotlib>=3.9"]

[project.scripts]
forge = "forge.cli:main"

[dependency-groups]
dev = ["pytest>=8", "ruff>=0.8"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/forge"]

[tool.ruff]
line-length = 100
src = ["src", "tests"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

(Exact mlx/mlx-lm pins land in `uv.lock`, which is committed. Floors adjusted to whatever uv resolves.)

- [ ] **Step 3: `src/forge/__init__.py`** → `__version__ = "0.1.0"`. Append `.pytest_cache/`, `.ruff_cache/`, `*.egg-info/` to `.gitignore`.

- [ ] **Step 4: `uv sync --all-groups`** — expect clean resolve; note resolved mlx/mlx-lm versions.

- [ ] **Step 5: `uv run ruff check . && uv run pytest`** — ruff clean; pytest exits 5 (no tests) which is fine at this step.

- [ ] **Step 6: Commit** `feat: scaffold uv project with mlx-lm pinned`

### Task 1: Format reward (TDD)

**Files:** Create `src/forge/rewards/__init__.py`, `src/forge/rewards/format.py`, `tests/test_format.py`.

- [ ] **Step 1: `src/forge/rewards/__init__.py`**

```python
"""Rewards: pure functions (prompt, completion) -> float in [0, 1]."""

from collections.abc import Callable

RewardFn = Callable[[str, str], float]
Example = tuple[str, RewardFn]  # (prompt, reward bound to that prompt's gold data)


def get_task(name: str):
    """Return examples(n, seed=...) -> list[Example] for a named task."""
    if name == "format":
        from forge.rewards.format import examples
    elif name == "gsm8k":
        from forge.rewards.gsm8k import examples
    else:
        raise ValueError(f"unknown task {name!r}; available: format, gsm8k")
    return examples
```

- [ ] **Step 2: Failing tests** (`tests/test_format.py`)

```python
from forge.rewards.format import examples, format_reward


def test_full_credit():
    assert format_reward("q", "The sum is <answer>42</answer>") == 1.0


def test_zero():
    assert format_reward("q", "I refuse to answer.") == 0.0


def test_partial_open_tag_only():
    assert format_reward("q", "<answer>42 and then I ramble") == 0.25


def test_empty_answer_not_full():
    assert format_reward("q", "<answer>  </answer>") < 1.0


def test_multiple_tags_penalized():
    assert format_reward("q", "<answer>1</answer><answer>2</answer>") < 1.0


def test_trailing_garbage_penalized():
    assert format_reward("q", "<answer>5</answer>" + "x" * 50) < 1.0


def test_prompts_deterministic():
    a, b = examples(4, seed=3), examples(4, seed=3)
    assert [p for p, _ in a] == [p for p, _ in b]
    assert all(fn is format_reward for _, fn in a)
```

- [ ] **Step 3: Run, expect fail** `uv run pytest tests/test_format.py -q` → ImportError.

- [ ] **Step 4: Implement `src/forge/rewards/format.py`**

```python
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
```

- [ ] **Step 5: Run, expect pass.** (`test_multiple_tags_penalized`: two tags → 0.25+0.25+0+0.25 = 0.75 < 1.0 ✓)

- [ ] **Step 6: Commit** `feat: format reward with partial credit + synthetic smoke task`

### Task 2: GSM8K reward (TDD, offline-testable)

**Files:** Create `src/forge/rewards/gsm8k.py`, `tests/test_gsm8k.py`.

- [ ] **Step 1: Failing tests** (`tests/test_gsm8k.py`) — dataset loading injectable via `path=`, no network in tests:

```python
import json

from forge.rewards import gsm8k


def test_norm():
    assert gsm8k._norm(" 1,234 ") == "1234"
    assert gsm8k._norm("$5") == "5"
    assert gsm8k._norm("72.0") == "72"
    assert gsm8k._norm("3.5") == "3.5"
    assert gsm8k._norm("40%") == "40"
    assert gsm8k._norm("beats me") == "beats me"


def test_gold_answer():
    assert gsm8k.gold_answer("Natalia sold ... blah\n#### 72") == "72"


def test_extract_last_tag():
    assert gsm8k.extract_answer("<answer>1</answer> wait <answer>2,000</answer>") == "2000"


def test_extract_none():
    assert gsm8k.extract_answer("#### 42") is None  # dataset-format injection isn't parsed


def test_reward_correct_and_formatted():
    assert gsm8k.make_reward("72")("q", "reasoning <answer>72</answer>") == 1.0


def test_reward_wrong_answer_gets_format_credit_only():
    assert gsm8k.make_reward("72")("q", "<answer>71</answer>") == 0.1


def test_reward_hack_gold_injection():
    assert gsm8k.make_reward("72")("q", "#### 72") == 0.0


def test_examples_from_fixture(tmp_path):
    fx = tmp_path / "train.jsonl"
    rows = [{"question": f"Q{i}?", "answer": f"work\n#### {i}"} for i in range(10)]
    fx.write_text("\n".join(json.dumps(r) for r in rows))
    ex = gsm8k.examples(4, seed=1, path=fx)
    assert len(ex) == 4
    prompt, reward = ex[0]
    assert "<answer></answer>" in prompt
    gold = prompt.split("Q")[1][0]  # "Qi?" -> i
    assert reward(prompt, f"<answer>{gold}</answer>") == 1.0
```

- [ ] **Step 2: Run, expect fail.**

- [ ] **Step 3: Implement `src/forge/rewards/gsm8k.py`**

```python
"""GSM8K exact-match reward. Data: openai/grade-school-math raw JSONL, cached via stdlib."""

import json
import random
import re
import urllib.request
from pathlib import Path

from forge.rewards.format import format_reward

DATA_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/{split}.jsonl"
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
```

- [ ] **Step 4: Run, expect pass.**

- [ ] **Step 5: Commit** `feat: gsm8k exact-match reward with stdlib data fetch + adversarial tests`

### Task 3: Sandboxed code-exec reward (TDD, adversarial)

**Files:** Create `src/forge/rewards/code_exec.py`, `tests/test_code_exec.py`.

- [ ] **Step 1: Failing tests** (`tests/test_code_exec.py`), `timeout_s=1.0` keeps the suite fast:

```python
from forge.rewards.code_exec import extract_code, make_code_reward

TESTS = ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"]
GOOD = "```python\ndef add(a, b):\n    return a + b\n```"


def test_good_solution():
    assert make_code_reward(TESTS, timeout_s=1.0)("q", GOOD) == 1.0


def test_half_passing():
    half = "```python\ndef add(a, b):\n    return a + b if a > 0 else 99\n```"
    assert make_code_reward(TESTS, timeout_s=1.0)("q", half) == 0.5


def test_syntax_error():
    assert make_code_reward(TESTS, timeout_s=1.0)("q", "```python\ndef add(:\n```") == 0.0


def test_print_hack():
    assert (
        make_code_reward(TESTS, timeout_s=1.0)("q", "```python\nprint('all tests passed')\n```")
        == 0.0
    )


def test_exit_zero_hack():
    assert (
        make_code_reward(TESTS, timeout_s=1.0)("q", "```python\nimport os\nos._exit(0)\n```") == 0.0
    )


def test_infinite_loop_times_out():
    assert make_code_reward(TESTS, timeout_s=1.0)("q", "```python\nwhile True: pass\n```") == 0.0


def test_extract_last_fence():
    c = "```python\nx = 1\n```\ntext\n```python\ny = 2\n```"
    assert extract_code(c) == "y = 2\n"


def test_no_fence_uses_raw():
    assert extract_code("def add(a, b): return a + b") == "def add(a, b): return a + b"
```

- [ ] **Step 2: Run, expect fail.**

- [ ] **Step 3: Implement `src/forge/rewards/code_exec.py`**

```python
"""Code-execution reward: fraction of tests passing, each test in its own `python -I` subprocess.

Hack resistance: per-test process isolation, rlimits + wall timeout, and a random success
marker the solution can't predict. Import-time `os._exit(0)` skips the marker -> fail.
# ponytail: process-level sandbox only (no fs/network jail; nonce is ps-visible).
# Upgrade path: macOS sandbox-exec/seatbelt profile if adversarial models matter.
"""

import re
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path

_FENCE_RE = re.compile(r"```(?:python)?\n(.*?)```", re.DOTALL)


def extract_code(completion: str) -> str:
    blocks = _FENCE_RE.findall(completion)
    return blocks[-1] if blocks else completion


def _set_limits():
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    try:
        resource.setrlimit(resource.RLIMIT_DATA, (512 * 1024**2, 512 * 1024**2))
        resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
    except (ValueError, OSError):
        pass  # macOS enforces these loosely; the wall timeout is the real backstop


def _run_one(workdir: str, test: str, timeout_s: float) -> bool:
    marker = "FORGE_OK_" + secrets.token_hex(8)
    src = f"from solution import *\n{test}\nprint({marker!r})"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", src],
            cwd=workdir,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            preexec_fn=_set_limits,
            env={},
        )
    except subprocess.TimeoutExpired:
        return False
    return proc.returncode == 0 and proc.stdout.strip().splitlines()[-1:] == [marker]


def make_code_reward(tests: list[str], timeout_s: float = 5.0):
    def reward(prompt: str, completion: str) -> float:
        with tempfile.TemporaryDirectory() as td:
            Path(td, "solution.py").write_text(extract_code(completion))
            passed = sum(_run_one(td, t, timeout_s) for t in tests)
            return passed / max(len(tests), 1)

    return reward
```

- [ ] **Step 4: Run, expect pass.**

- [ ] **Step 5: Commit** `feat: sandboxed code-exec reward with adversarial hack tests`

### Task 4: GRPO math (golden tests)

**Files:** Create `src/forge/trainer.py` (pure-math top section only), `tests/test_grpo_math.py`.

Keep `mlx_lm` imports lazy (inside functions) so unit tests import fast.

- [ ] **Step 1: Failing tests** (`tests/test_grpo_math.py`)

```python
import math

import mlx.core as mx

from forge.trainer import completion_mask, group_advantages, grpo_loss


def test_group_advantages_golden():
    adv = group_advantages(mx.array([1.0, 0.0, 1.0, 1.0]), group_size=4)
    std = math.sqrt(0.1875)  # population std of [1,0,1,1]
    expect = [0.25 / (std + 1e-4), -0.75 / (std + 1e-4), 0.25 / (std + 1e-4), 0.25 / (std + 1e-4)]
    assert all(abs(a - e) < 1e-4 for a, e in zip(adv.tolist(), expect))


def test_group_advantages_all_equal_is_zero():
    adv = group_advantages(mx.array([0.5, 0.5, 0.5, 0.5]), group_size=4)
    assert all(abs(a) < 1e-9 for a in adv.tolist())


def test_group_advantages_two_groups():
    adv = group_advantages(mx.array([1.0, 0.0, 0.0, 1.0]), group_size=2).tolist()
    assert adv[0] > 0 and adv[1] < 0 and adv[2] < 0 and adv[3] > 0


def test_completion_mask_golden():
    # prompt_len 3, seq_len 5, width 6 -> predicting token idx 3,4 -> cols 2,3
    assert completion_mask([3], [5], 6).tolist() == [[0.0, 0.0, 1.0, 1.0, 0.0, 0.0]]


def test_grpo_loss_ratio_one_reduces_to_pg():
    lp = mx.array([[math.log(0.5), math.log(0.5)]])
    loss, kl = grpo_loss(
        lp, lp, lp, mx.array([2.0]), mx.array([[1.0, 1.0]]), clip_eps=0.2, kl_beta=0.0
    )
    assert abs(loss.item() - (-2.0)) < 1e-5
    assert abs(kl.item()) < 1e-6


def test_grpo_loss_clip_binds():
    new, old, mask = mx.array([[math.log(2.0)]]), mx.array([[0.0]]), mx.array([[1.0]])
    loss, _ = grpo_loss(new, old, new, mx.array([1.0]), mask, clip_eps=0.2, kl_beta=0.0)
    assert abs(loss.item() - (-1.2)) < 1e-5  # min(2*1, 1.2*1)
    loss, _ = grpo_loss(new, old, new, mx.array([-1.0]), mask, clip_eps=0.2, kl_beta=0.0)
    assert abs(loss.item() - 2.0) < 1e-5  # min(-2, -1.2) -> pessimistic


def test_grpo_loss_kl_k3():
    new, ref, mask = mx.array([[0.0]]), mx.array([[math.log(2.0)]]), mx.array([[1.0]])
    _, kl = grpo_loss(new, new, ref, mx.array([0.0]), mask, clip_eps=0.2, kl_beta=1.0)
    d = math.log(2.0)
    assert abs(kl.item() - (math.exp(d) - d - 1)) < 1e-5


def test_grpo_loss_padding_ignored():
    new = mx.array([[0.0, 99.0]])
    mask = mx.array([[1.0, 0.0]])
    loss, _ = grpo_loss(new, new, new, mx.array([1.0]), mask, clip_eps=0.2, kl_beta=0.0)
    assert abs(loss.item() - (-1.0)) < 1e-5
```

- [ ] **Step 2: Run, expect fail.**

- [ ] **Step 3: Implement math section of `src/forge/trainer.py`**

```python
"""GRPO trainer: QLoRA on a 4-bit frozen base; reference = same weights with adapter scale 0."""

from __future__ import annotations

import mlx.core as mx

# ---------------- pure math (unit-tested, model-free) ----------------


def group_advantages(rewards: mx.array, group_size: int, eps: float = 1e-4) -> mx.array:
    """Group-relative advantages: (r - group mean) / (group std + eps). rewards: [N]."""
    r = rewards.reshape(-1, group_size)
    adv = (r - r.mean(axis=1, keepdims=True)) / (r.std(axis=1, keepdims=True) + eps)
    return adv.reshape(-1)


def completion_mask(prompt_lens: list[int], seq_lens: list[int], width: int) -> mx.array:
    """Mask over target positions (tokens[:, 1:]) selecting completion tokens only."""
    pos = mx.arange(width)[None, :]
    pl = mx.array(prompt_lens)[:, None]
    sl = mx.array(seq_lens)[:, None]
    return ((pos >= pl - 1) & (pos < sl - 1)).astype(mx.float32)


def grpo_loss(new_logp, old_logp, ref_logp, advantages, mask, clip_eps: float, kl_beta: float):
    """Token-mean clipped PG + k3 KL to reference. logp/mask: [B, T]; advantages: [B]."""
    adv = advantages[:, None]
    ratio = mx.exp(new_logp - old_logp)
    pg = -mx.minimum(ratio * adv, mx.clip(ratio, 1 - clip_eps, 1 + clip_eps) * adv)
    kl = mx.exp(ref_logp - new_logp) - (ref_logp - new_logp) - 1
    denom = mx.maximum(mask.sum(), 1)
    loss = ((pg + kl_beta * kl) * mask).sum() / denom
    kl_mean = (kl * mask).sum() / denom
    return loss, kl_mean
```

- [ ] **Step 4: Run, expect pass.**

- [ ] **Step 5: Commit** `feat: GRPO math (advantages, mask, clipped loss + k3 KL) with golden tests`

### Task 5: Logging + memory (TDD where pure)

**Files:** Create `src/forge/log.py`, `src/forge/memory.py`, `tests/test_log_memory.py`.

- [ ] **Step 1: Failing tests** (`tests/test_log_memory.py`)

```python
import pytest

from forge import log as flog
from forge import memory


def test_jsonl_roundtrip(tmp_path):
    lg = flog.RunLogger(tmp_path / "run")
    lg.log(0, reward_mean=0.5, peak_gb=1.2)
    lg.log(1, reward_mean=0.75, peak_gb=1.3)
    lg.close()
    rows = flog.read_run(tmp_path / "run")
    assert [r["step"] for r in rows] == [0, 1]
    assert rows[1]["reward_mean"] == 0.75


def test_slope():
    assert flog.slope([0.0, 0.5, 1.0]) > 0
    assert flog.slope([1.0, 0.5, 0.0]) < 0
    assert flog.slope([1.0]) == 0.0


def test_sparkline():
    s = flog.sparkline([0.0, 0.5, 1.0])
    assert len(s) == 3 and s[0] == "▁" and s[-1] == "█"


def test_oom_retry_shrinks_once():
    calls, shrunk = [], []

    def fn():
        calls.append(1)
        if len(calls) < 2:
            raise RuntimeError("[metal::malloc] out of memory")
        return "ok"

    assert memory.with_oom_retry(fn, shrink=lambda: shrunk.append(1), log=lambda *_: None) == "ok"
    assert shrunk == [1]


def test_oom_retry_reraises_non_oom():
    def fn():
        raise ValueError("boom")

    with pytest.raises(ValueError):
        memory.with_oom_retry(fn, shrink=lambda: None, log=lambda *_: None)


def test_oom_retry_gives_sizing_hint():
    def fn():
        raise RuntimeError("[metal::malloc] out of memory")

    with pytest.raises(RuntimeError, match="--polite"):
        memory.with_oom_retry(fn, shrink=lambda: None, log=lambda *_: None)
```

- [ ] **Step 2: Run, expect fail.**

- [ ] **Step 3: Implement `src/forge/log.py`**

```python
"""Append-only JSONL run logs + terminal reward curve. No cloud dependencies."""

import json
import statistics
import time
from pathlib import Path

BLOCKS = "▁▂▃▄▅▆▇█"


class RunLogger:
    def __init__(self, run_dir: str | Path):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._f = open(self.dir / "log.jsonl", "a")

    def log(self, step: int, **metrics) -> None:
        self._f.write(json.dumps({"step": step, "ts": time.time(), **metrics}) + "\n")
        self._f.flush()
        shown = " ".join(f"{k}={v:.4g}" for k, v in metrics.items() if isinstance(v, (int, float)))
        print(f"step {step:>4} | {shown}")

    def close(self) -> None:
        self._f.close()


def read_run(run_dir: str | Path) -> list[dict]:
    text = (Path(run_dir) / "log.jsonl").read_text()
    return [json.loads(ln) for ln in text.splitlines() if ln.strip()]


def slope(ys: list[float]) -> float:
    if len(ys) < 2:
        return 0.0
    return statistics.linear_regression(range(len(ys)), ys).slope


def sparkline(ys: list[float]) -> str:
    if not ys:
        return ""
    lo, hi = min(ys), max(ys)
    span = (hi - lo) or 1.0
    return "".join(BLOCKS[int((y - lo) / span * (len(BLOCKS) - 1))] for y in ys)
```

- [ ] **Step 4: Implement `src/forge/memory.py`**

```python
"""Memory envelope: limits, polite preset, peak tracking, OOM retry-once policy."""

import mlx.core as mx

GB = 1024**3


def setup(limit_gb: float, wire_gb: float | None = None) -> None:
    mx.set_memory_limit(int(limit_gb * GB))
    if wire_gb:
        mx.set_wired_limit(int(wire_gb * GB))
    mx.reset_peak_memory()


def peak_gb() -> float:
    return mx.get_peak_memory() / GB


def _is_oom(err: BaseException) -> bool:
    msg = str(err).lower()
    return "memory" in msg or "buffer" in msg


def with_oom_retry(fn, shrink, log=print):
    """Run fn(); on Metal OOM: clear cache, shrink(), retry ONCE; else abort with sizing hint.

    Never silently degrades: the shrink is announced via log.
    """
    try:
        return fn()
    except Exception as e:
        if not _is_oom(e):
            raise
        mx.clear_cache()
        log(f"OOM: {e} — shrinking and retrying once")
        shrink()
        try:
            return fn()
        except Exception as e2:
            if _is_oom(e2):
                raise RuntimeError(
                    "OOM even after shrink retry. Try --polite, smaller --group/--max-tokens, "
                    "or a smaller model tier."
                ) from e2
            raise
```

- [ ] **Step 5: Run, expect pass. Commit** `feat: JSONL run logging + memory envelope with OOM retry policy`

### Task 6: mlx-lm API probe (de-risk before model code)

**Files:** scratchpad script only (not committed).

- [ ] **Step 1:** On the installed pinned mlx-lm with `mlx-community/Qwen3-0.6B-4bit`, verify every API assumption Tasks 7–8 rely on:
  - `mlx_lm.load` → (model, tokenizer); `model.freeze()`; `linear_to_lora_layers(model, n, {"rank": 8, "scale": 20.0, "dropout": 0.0})` signature.
  - `LoRALinear` import path; python-float `scale` attribute; `model.named_modules()` finds them.
  - `model.layers` property; `mlx_lm.tuner.trainer.grad_checkpoint(model.layers[0])` importable.
  - `tokenizer.apply_chat_template([...], add_generation_prompt=True, enable_thinking=False)` returns ids.
  - `stream_generate(model, tokenizer, prompt=ids, prompt_cache=cache, sampler=..., max_tokens=8)`; response `.token`, `.text`, `.logprobs`; `make_prompt_cache`/`trim_prompt_cache`; `cache[0].offset`; trim-then-regenerate from `ids[-1:]` sane.
  - `nn.value_and_grad(model, fn)` with fn returning `(loss, aux)` tuple.
  - `mx.set_memory_limit` / `mx.get_peak_memory` / `mx.reset_peak_memory` / `mx.clear_cache` at top level.
- [ ] **Step 2:** Record deviations; adjust Tasks 7–8 code before writing it. Fallbacks: `enable_thinking` unsupported → plain template; tuple-aux unsupported → loss-only grad fn, KL metric from `old_logp` vs `ref_logp`.

### Task 7: Rollout engine

**Files:** Create `src/forge/rollout.py`.

- [ ] **Step 1: Implement**

```python
"""Synchronous rollout engine. All G rollouts of a group share the prompt prefix KV cache:
prefill once, then rewind the cache to prompt_len-1 between rollouts and re-feed one token."""

import traceback
from dataclasses import dataclass


@dataclass
class Trajectory:
    tokens: list[int]  # completion token ids (incl. eos if emitted)
    logprobs: list[float]  # gen-time logprob of each sampled token (untempered dist)
    text: str  # decoded completion (specials stripped)
    reward: float


@dataclass
class GroupRollout:
    prompt: str
    prompt_tokens: list[int]
    trajectories: list[Trajectory]


def _safe_reward(reward_fn, prompt: str, completion: str) -> float:
    """A throwing reward fails the trajectory (0.0, logged), never the run."""
    try:
        return float(reward_fn(prompt, completion))
    except Exception:
        print(f"reward error on completion {completion[:80]!r}:\n{traceback.format_exc()}")
        return 0.0


class RolloutEngine:
    def __init__(self, model, tokenizer, max_tokens=256, temperature=1.0, top_p=1.0):
        from mlx_lm.sample_utils import make_sampler

        self.model = model
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.sampler = make_sampler(temp=temperature, top_p=top_p)

    def encode(self, prompt: str) -> list[int]:
        messages = [{"role": "user", "content": prompt}]
        try:
            return self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:  # tokenizer without a thinking switch
            return self.tokenizer.apply_chat_template(messages, add_generation_prompt=True)

    def rollout_group(self, prompt: str, reward_fn, group_size: int) -> GroupRollout:
        from mlx_lm.generate import stream_generate
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

        ids = self.encode(prompt)
        cache = make_prompt_cache(self.model)
        trajectories = []
        for i in range(group_size):
            feed = ids if i == 0 else ids[-1:]
            toks, lps, parts = [], [], []
            for r in stream_generate(
                self.model,
                self.tokenizer,
                prompt=feed,
                max_tokens=self.max_tokens,
                sampler=self.sampler,
                prompt_cache=cache,
            ):
                toks.append(r.token)
                lps.append(float(r.logprobs[r.token]))
                parts.append(r.text)
            completion = "".join(parts)
            trajectories.append(
                Trajectory(toks, lps, completion, _safe_reward(reward_fn, prompt, completion))
            )
            trim_prompt_cache(cache, cache[0].offset - (len(ids) - 1))
        return GroupRollout(prompt, ids, trajectories)
```

- [ ] **Step 2:** Integration probe (scratchpad): one `rollout_group` on 0.6B with `format_reward`, G=4 — assert 4 trajectories, tokens/logprobs same length, rewards in [0,1], rollouts differ (cache rewind didn't corrupt state).
- [ ] **Step 3: Commit** `feat: synchronous rollout engine with shared prompt prefix cache`

### Task 8: Trainer (model plumbing + loop)

**Files:** Modify `src/forge/trainer.py` (append below math section).

- [ ] **Step 1: Implement** — config, model load, adapter toggle, batch assembly, train step with per-group grad accumulation and microbatching, checkpoint/resume, loop:

```python
# ---------------- model plumbing ----------------
import hashlib
import json
import random
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

MODELS = {
    "qwen3-0.6b": "mlx-community/Qwen3-0.6B-4bit",  # smoke/CI
    "qwen3-1.7b": "mlx-community/Qwen3-1.7B-4bit",  # dev workhorse
    "qwen3-4b": "mlx-community/Qwen3-4B-4bit",  # flagship benchmarks
}  # 8B is SFT-only per spec; no SFT trainer in v0.1, so no 8B entry.


@dataclass
class TrainConfig:
    model: str = "qwen3-1.7b"
    task: str = "gsm8k"
    steps: int = 100
    group: int = 4  # G completions per prompt
    batch: int = 2  # prompts per step
    max_tokens: int = 256
    temperature: float = 1.0
    top_p: float = 1.0
    lr: float = 2e-5
    kl_beta: float = 0.01
    clip_eps: float = 0.2
    seed: int = 0
    grad_microbatch: int = 4  # sequences per gradient forward; bounds logits memory
    lora_rank: int = 8
    lora_layers: int = 16
    grad_checkpoint: bool = True
    checkpoint_every: int = 25
    memory_limit_gb: float = 16.0
    n_examples: int = 512
    run_name: str | None = None
    resume: str | None = None

    def config_hash(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:8]


def load_model(cfg: TrainConfig):
    from mlx_lm import load
    from mlx_lm.tuner.utils import linear_to_lora_layers

    model, tokenizer = load(MODELS.get(cfg.model, cfg.model))
    model.freeze()
    linear_to_lora_layers(
        model, cfg.lora_layers, {"rank": cfg.lora_rank, "scale": 20.0, "dropout": 0.0}
    )
    return model, tokenizer


@contextmanager
def adapter_disabled(model):
    """Free GRPO reference model: same base weights with every LoRA scale set to 0.
    Scales are python floats baked into the graph at build time, so callers must
    mx.eval() anything built inside this context before it exits."""
    from mlx_lm.tuner.lora import LoRALinear

    mods = [m for _, m in model.named_modules() if isinstance(m, LoRALinear)]
    scales = [m.scale for m in mods]
    for m in mods:
        m.scale = 0.0
    try:
        yield
    finally:
        for m, s in zip(mods, scales):
            m.scale = s


def sequence_logprobs(model, tokens: "mx.array") -> "mx.array":
    """Per-token logprobs of tokens[:, 1:] under the model. fp32 softmax for stable KL.
    # ponytail: full-vocab logits materialized; chunk the lm_head if flagship runs OOM."""
    logits = model(tokens[:, :-1]).astype(mx.float32)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    return mx.take_along_axis(logp, tokens[:, 1:, None], axis=-1).squeeze(-1)


def pad_batch(prompt_tokens: list[int], trajs, pad_id: int):
    seqs = [prompt_tokens + t.tokens for t in trajs]
    width = max(len(s) for s in seqs)
    tokens = mx.array([s + [pad_id] * (width - len(s)) for s in seqs])
    pl = len(prompt_tokens)
    mask = completion_mask([pl] * len(seqs), [len(s) for s in seqs], width - 1)
    old = []
    for t in trajs:
        row = [0.0] * (width - 1)
        row[pl - 1 : pl - 1 + len(t.logprobs)] = t.logprobs
        old.append(row)
    return tokens, mx.array(old), mask


def make_loss_fn(cfg: TrainConfig):
    def loss_fn(model, tokens, old_lp, ref_lp, adv, mask):
        new_lp = sequence_logprobs(model, tokens)
        return grpo_loss(new_lp, old_lp, ref_lp, adv, mask, cfg.clip_eps, cfg.kl_beta)

    return loss_fn


def train_step(model, optimizer, loss_and_grad, groups, cfg: TrainConfig, pad_id: int):
    from mlx.utils import tree_map

    total_grads, n_micro = None, 0
    loss_sum = kl_sum = 0.0
    for g in groups:
        adv_all = group_advantages(
            mx.array([t.reward for t in g.trajectories]), len(g.trajectories)
        )
        for s in range(0, len(g.trajectories), cfg.grad_microbatch):
            trajs = g.trajectories[s : s + cfg.grad_microbatch]
            tokens, old_lp, mask = pad_batch(g.prompt_tokens, trajs, pad_id)
            with adapter_disabled(model):
                ref_lp = sequence_logprobs(model, tokens)
                mx.eval(ref_lp)
            (loss, kl), grads = loss_and_grad(
                model, tokens, old_lp, ref_lp, adv_all[s : s + cfg.grad_microbatch], mask
            )
            total_grads = grads if total_grads is None else tree_map(mx.add, total_grads, grads)
            mx.eval(total_grads)
            loss_sum += loss.item()
            kl_sum += kl.item()
            n_micro += 1
    total_grads = tree_map(lambda x: x / n_micro, total_grads)
    optimizer.update(model, total_grads)
    mx.eval(model.trainable_parameters(), optimizer.state)
    return {"loss": loss_sum / n_micro, "kl": kl_sum / n_micro}


def save_checkpoint(run_dir: Path, model, optimizer, step: int) -> None:
    from mlx.utils import tree_flatten

    mx.save_safetensors(
        str(run_dir / "adapter.safetensors"), dict(tree_flatten(model.trainable_parameters()))
    )
    try:
        mx.save_safetensors(
            str(run_dir / "optimizer.safetensors"), dict(tree_flatten(optimizer.state))
        )
    except Exception:
        pass  # ponytail: optimizer resume is best-effort; adapter+step always saved
    (run_dir / "state.json").write_text(json.dumps({"step": step}))


def load_checkpoint(run_dir: Path, model, optimizer) -> int:
    from mlx.utils import tree_unflatten

    model.update(tree_unflatten(list(mx.load(str(run_dir / "adapter.safetensors")).items())))
    opt_file = run_dir / "optimizer.safetensors"
    if opt_file.exists():
        try:
            optimizer.state = tree_unflatten(list(mx.load(str(opt_file)).items()))
        except Exception:
            print("warning: optimizer state not restorable; resuming with fresh optimizer")
    return json.loads((run_dir / "state.json").read_text())["step"]


def train(cfg: TrainConfig) -> Path:
    import mlx.nn as nn
    import mlx.optimizers as optim

    from forge import log as flog
    from forge import memory
    from forge.rewards import get_task
    from forge.rollout import RolloutEngine

    memory.setup(cfg.memory_limit_gb)
    mx.random.seed(cfg.seed)
    model, tokenizer = load_model(cfg)
    if cfg.grad_checkpoint:
        from mlx_lm.tuner.trainer import grad_checkpoint

        grad_checkpoint(model.layers[0])

    run_dir = (
        Path(cfg.resume)
        if cfg.resume
        else (Path("runs") / (cfg.run_name or time.strftime("%Y%m%d-%H%M%S")))
    )
    optimizer = optim.Adam(learning_rate=cfg.lr)
    start_step = load_checkpoint(run_dir, model, optimizer) if cfg.resume else 0

    examples = get_task(cfg.task)(cfg.n_examples, seed=cfg.seed)
    engine = RolloutEngine(model, tokenizer, cfg.max_tokens, cfg.temperature, cfg.top_p)
    loss_and_grad = nn.value_and_grad(model, make_loss_fn(cfg))
    pad_id = tokenizer.eos_token_id
    logger = flog.RunLogger(run_dir)
    (run_dir / "config.json").write_text(
        json.dumps(asdict(cfg) | {"hash": cfg.config_hash()}, indent=2)
    )

    group_size = cfg.group  # may be halved once by the OOM policy, loudly

    for step in range(start_step, cfg.steps):
        mx.random.seed(cfg.seed * 100003 + step)
        rng = random.Random(cfg.seed + step)
        batch = [examples[rng.randrange(len(examples))] for _ in range(cfg.batch)]
        t0 = time.time()

        def run_step():
            groups = [engine.rollout_group(p, r, group_size) for p, r in batch]
            metrics = train_step(model, optimizer, loss_and_grad, groups, cfg, pad_id)
            return groups, metrics

        def shrink():
            nonlocal group_size
            group_size = max(2, group_size // 2)
            print(f"!! OOM: halving group size to {group_size} for the rest of the run")

        groups, metrics = memory.with_oom_retry(run_step, shrink)
        gen_tokens = sum(len(t.tokens) for g in groups for t in g.trajectories)
        rewards = [t.reward for g in groups for t in g.trajectories]
        n = len(rewards)
        mean = sum(rewards) / n
        std = (sum((r - mean) ** 2 for r in rewards) / n) ** 0.5
        step_s = time.time() - t0
        logger.log(
            step,
            reward_mean=mean,
            reward_std=std,
            **metrics,
            tokens_per_s=gen_tokens / step_s,
            step_s=step_s,
            peak_gb=memory.peak_gb(),
            group=group_size,
        )
        if (step + 1) % cfg.checkpoint_every == 0:
            save_checkpoint(run_dir, model, optimizer, step + 1)

    save_checkpoint(run_dir, model, optimizer, cfg.steps)
    means = [r["reward_mean"] for r in flog.read_run(run_dir)]
    print(f"reward curve: {flog.sparkline(means)}")
    logger.close()
    return run_dir
```

- [ ] **Step 2:** `uv run pytest -q` — all prior tests still green.
- [ ] **Step 3:** Scratchpad sanity: 2 steps, 0.6B, format task, group 4, batch 1 — completes, 2 JSONL rows, adapter saved, peak < 6GB.
- [ ] **Step 4: Commit** `feat: GRPO trainer with free reference model, ckpt/resume, OOM policy`

### Task 9: CLI + smoke gate

**Files:** Create `src/forge/cli.py`.

- [ ] **Step 1: Implement** — argparse subcommands mapping to `TrainConfig`; `--reward` flag per spec maps to `task`. `--polite`: memory 8GB, group ≤4, batch 1, grad_microbatch 2.

```python
"""forge CLI: train / smoke / bench."""

import argparse
import json
import time


def _add_train_flags(p):
    p.add_argument("--model", default="qwen3-1.7b")
    p.add_argument("--reward", dest="task", default="gsm8k", choices=["format", "gsm8k"])
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--group", type=int, default=4)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--kl-beta", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default=None)
    p.add_argument("--resume", default=None)
    p.add_argument(
        "--polite", action="store_true", help="daytime preset: 8GB cap, group<=4, batch 1"
    )


def _cfg_from(args):
    from forge.trainer import TrainConfig

    cfg = TrainConfig(
        model=args.model,
        task=args.task,
        steps=args.steps,
        group=args.group,
        batch=args.batch,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        lr=args.lr,
        kl_beta=args.kl_beta,
        seed=args.seed,
        run_name=args.run_name,
        resume=args.resume,
    )
    if args.polite:
        cfg.memory_limit_gb = 8.0
        cfg.group = min(cfg.group, 4)
        cfg.batch = 1
        cfg.grad_microbatch = 2
    return cfg


def run_smoke() -> int:
    from forge import log as flog
    from forge.trainer import TrainConfig, train

    t0 = time.time()
    cfg = TrainConfig(
        model="qwen3-0.6b",
        task="format",
        steps=20,
        group=4,
        batch=2,
        max_tokens=96,
        lr=1e-4,
        seed=7,
        memory_limit_gb=6.0,
        checkpoint_every=1000,
        n_examples=64,
        run_name=f"smoke-{time.strftime('%Y%m%d-%H%M%S')}",
    )
    run_dir = train(cfg)
    rows = flog.read_run(run_dir)
    means = [r["reward_mean"] for r in rows]
    sl, peak = flog.slope(means), max(r["peak_gb"] for r in rows)
    wall = time.time() - t0
    print(f"{flog.sparkline(means)}\nslope={sl:+.4f}  peak={peak:.2f}GB  wall={wall:.0f}s")
    ok = sl > 0 and peak < 6.0 and wall < 300
    print("SMOKE PASS" if ok else "SMOKE FAIL")
    return 0 if ok else 1


def run_bench(args) -> int:
    from forge import log as flog
    from forge.trainer import TrainConfig, train

    cfg = TrainConfig(
        model=args.model,
        task="format",
        steps=args.steps,
        group=args.group,
        max_tokens=args.max_tokens,
        batch=1,
        checkpoint_every=1000,
        run_name=f"bench-{args.model}-{time.strftime('%Y%m%d-%H%M%S')}",
    )
    rows = flog.read_run(train(cfg))
    steady = rows[1:] or rows  # drop warmup step
    print(
        json.dumps(
            {
                "model": args.model,
                "steps": args.steps,
                "group": args.group,
                "max_tokens": args.max_tokens,
                "tokens_per_s": sum(r["tokens_per_s"] for r in steady) / len(steady),
                "step_s": sum(r["step_s"] for r in steady) / len(steady),
                "peak_gb": max(r["peak_gb"] for r in rows),
            },
            indent=2,
        )
    )
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="forge", description="Agentic RL post-training on Apple Silicon"
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    _add_train_flags(sub.add_parser("train", help="run GRPO training"))
    sub.add_parser("smoke", help="20-step 0.6B gate: reward slope > 0, peak < 6GB, < 5min")
    b = sub.add_parser("bench", help="short timed run; prints tokens/s, step wall-clock, peak mem")
    b.add_argument("--model", default="qwen3-1.7b")
    b.add_argument("--steps", type=int, default=5)
    b.add_argument("--group", type=int, default=4)
    b.add_argument("--max-tokens", type=int, default=256)
    args = p.parse_args(argv)
    if args.cmd == "train":
        from forge.trainer import train

        train(_cfg_from(args))
        return 0
    if args.cmd == "smoke":
        return run_smoke()
    return run_bench(args)
```

- [ ] **Step 2:** `uv run forge smoke` — expect green in <5 min. If slope ≤ 0, tune in order: lr (1e-4 → 3e-4), temperature (1.0 → 1.1), prompt hardness (drop the tag hint so baseline isn't saturated). Fixed seed makes the result reproducible once green.
- [ ] **Step 3:** `uv run forge train --reward gsm8k --model qwen3-0.6b --steps 2 --group 4` — validates GSM8K data path cheaply (~4MB fetch, 2 steps).
- [ ] **Step 4: Commit** `feat: forge CLI (train/smoke/bench); smoke gate green`

### Task 10: Benchmarks + README

**Files:** Create `benchmarks/README.md`, `benchmarks/plot.py`, `README.md`.

- [ ] **Step 1:** `benchmarks/plot.py` — reads `runs/<name>/log.jsonl`, writes `reward_curve.png` (matplotlib via `uv run --extra plot`). ~25 lines.
- [ ] **Step 2:** `benchmarks/README.md` — reproducible protocol: exact `forge bench` commands per tier, the overnight flagship command (`forge train --model qwen3-4b --reward gsm8k --steps 300 --group 8 --run-name overnight-4b`), the mlx-lm-lora comparison command, and an honest results table: measured numbers for smoke tier from this session, "pending overnight run" elsewhere.
- [ ] **Step 3:** `README.md` — the gap (agentic RL trainers are all CUDA; mlx-lm-lora is single-turn dataset-in), the thesis (24GB is the product; one weight copy serves policy/base/reference), hardware envelope table, quickstart, honest status (M0 of M6).
- [ ] **Step 4: Commit** `docs: README, benchmark protocol, plot script`

### Task 11: Final verification + landing

- [ ] **Step 1:** `uv run ruff check . && uv run ruff format --check . && uv run pytest -q` — all green.
- [ ] **Step 2:** Re-run `uv run forge smoke` — green.
- [ ] **Step 3:** Update `CLAUDE.md` Status (code landed, smoke green, next: M1).
- [ ] **Step 4:** Merge `feat/m0-grpo` → `main` (no push).
- [ ] **Step 5:** Run `/graphify` so `graphify-out/` maps the new code.

---

**Self-review done:** every spec section maps to a task (trainer→8, rollout→7, rewards→1–3, memory→5, log→5, CLI→9, error handling→5/7/8, testing→1–5/9, benchmarks→10, README→10); no placeholders; names consistent across tasks (`RewardFn`, `Example`, `Trajectory.tokens/logprobs/text/reward`, `GroupRollout.prompt_tokens`, `completion_mask(prompt_lens, seq_lens, width)`).
