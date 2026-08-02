# M1: Env Protocol + Environments-Hub Adapter + Code-Exec Environment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the `Env` protocol (`reset/step`), a verifiers/Environments-Hub adapter, and a sandboxed code-exec environment (MBPP), all trainable through the existing v0.1 GRPO pipeline, plus a `smelt eval` command for held-out measurement.

**Architecture:** Single-turn envs bridge into the existing `(prompt, reward_fn)` example format via `as_examples` — the reward fn replays the episode by seed, so trainer and rollout engine are untouched. Multi-turn rollouts (observation masking, per-turn credit) are M2 per the spec; the protocol already expresses them (`step -> (obs, reward, done)`), and `as_examples` rejects them loudly. Held-out eval exists because the overnight-run finding (CLAUDE.md Status) showed training reward on easy static data saturates — envs + held-out eval are where specialization gains become measurable.

**Tech Stack:** Python 3.11 stdlib (`Protocol`, `urllib`, `random`), existing `smelt.rewards.code_exec` sandbox, MBPP raw JSONL (google-research), `verifiers` as an optional `hub` extra (lazy import, duck-typed adapter, tests use a fake).

**Design decisions locked here:**
- `reset(seed: int) -> str` takes a seed (spec shows bare `reset()`; the seed is required so a GRPO group and the reward-replay both land on the same episode without env cloning).
- MBPP split convention honored: task_id 601–974 = train, 11–510 = test (held-out eval). No leakage between `--reward code` training and `smelt eval --env code`.
- Task namespace, not new machinery: `--reward code` and `--reward hub:<env-id>` route through the existing `get_task`.
- `verifiers` is never a hard dependency: `smelt[hub]` extra, imported only inside `load_hub_env`.

---

### Task 1: Branch

- [ ] **Step 1: Create the feature branch**

```bash
git checkout -b feat/m1-envs
```

---

### Task 2: Env protocol + `as_examples` bridge

**Files:**
- Create: `src/smelt/envs/__init__.py`
- Test: `tests/test_envs.py`

- [ ] **Step 1: Write the failing tests**

```python
"""Env protocol bridge tests: deterministic replay, group consistency, multi-turn guard."""

import pytest

from smelt.envs import as_examples, make_env


class ToyEnv:
    """Deterministic single-turn env: prompt is 'say <seed % 5>'; reward 1.0 iff echoed."""

    def __init__(self, done: bool = True):
        self.done = done
        self._want = None

    def reset(self, seed: int) -> str:
        self._want = str(seed % 5)
        return f"say {self._want}"

    def step(self, action: str):
        return "", float(self._want in action), self.done


def test_as_examples_prompts_deterministic():
    a = as_examples(ToyEnv(), 4, seed=1)
    b = as_examples(ToyEnv(), 4, seed=1)
    assert [p for p, _ in a] == [p for p, _ in b]


def test_reward_replays_episode():
    for prompt, reward_fn in as_examples(ToyEnv(), 3, seed=0):
        want = prompt.split()[-1]
        assert reward_fn(prompt, f"the answer is {want}") == 1.0
        assert reward_fn(prompt, "nope") == 0.0


def test_reward_replay_survives_interleaving():
    # group rollouts score example i's G completions after other episodes ran
    (p0, r0), (p1, r1) = as_examples(ToyEnv(), 2, seed=0)
    assert r1(p1, p1.split()[-1]) == 1.0  # scoring example 1 first...
    assert r0(p0, p0.split()[-1]) == 1.0  # ...doesn't break example 0's replay


def test_multi_turn_env_rejected():
    ex = as_examples(ToyEnv(done=False), 1, seed=0)
    with pytest.raises(ValueError, match="M2"):
        ex[0][1]("p", "x")


def test_make_env_unknown():
    with pytest.raises(ValueError, match="unknown env"):
        make_env("nope")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_envs.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'smelt.envs'`

- [ ] **Step 3: Implement `src/smelt/envs/__init__.py`**

```python
"""Environments (M1): episodic reset/step protocol over the v0.1 reward-fn trainer.

Single-turn envs train today via `as_examples` (each example's reward fn replays the
episode by seed). Multi-turn rollouts, observation masking, per-turn credit: M2.
"""

from typing import Protocol

from smelt.rewards import Example


class Env(Protocol):
    """Episodic environment. reset(seed) must be deterministic in seed: the same seed
    replays the same episode — GRPO groups and reward replay both rely on this."""

    def reset(self, seed: int) -> str:
        """Start an episode; returns the initial observation (the prompt)."""
        ...

    def step(self, action: str) -> tuple[str, float, bool]:
        """Apply the model's action; returns (observation, reward, done)."""
        ...


def make_env(name: str, split: str = "train") -> Env:
    if name == "code":
        from smelt.envs.code import CodeEnv

        return CodeEnv(split=split)
    if name.startswith("hub:"):
        from smelt.envs.hub import load_hub_env

        return load_hub_env(name[4:])
    raise ValueError(f"unknown env {name!r}; available: code, hub:<env-id>")


def as_examples(env: Env, n: int, seed: int = 0) -> list[Example]:
    """Bridge a single-turn Env into (prompt, reward_fn) examples for the v0.1 trainer.

    # ponytail: a multi-turn env raises per-trajectory (reward 0, logged loudly by
    # _safe_reward) instead of failing fast at build time — probing done at build
    # would cost a real step per example. M2 replaces this bridge entirely.
    """
    out = []
    for i in range(n):
        ep = seed * 100003 + i

        def reward(prompt: str, completion: str, _ep: int = ep) -> float:
            env.reset(seed=_ep)  # replay the episode this example was built from
            _obs, r, done = env.step(completion)
            if not done:
                raise ValueError("multi-turn episode; multi-turn training lands in M2")
            return r

        out.append((env.reset(seed=ep), reward))
    return out
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_envs.py -v`
Expected: PASS (all 5)

- [ ] **Step 5: Commit**

```bash
git add src/smelt/envs/__init__.py tests/test_envs.py
git commit -m "feat(m1): Env protocol + as_examples bridge to v0.1 trainer"
```

---

### Task 3: Code-exec environment (MBPP)

**Files:**
- Create: `src/smelt/envs/code.py`
- Test: `tests/test_code_env.py`

- [ ] **Step 1: Write the failing tests** (local MBPP-style fixture — no network; real subprocess sandbox)

```python
"""CodeEnv tests against a local MBPP-style fixture (no network, real subprocess sandbox)."""

import json

import pytest

from smelt.envs.code import CodeEnv

PROBLEMS = [
    {
        "task_id": 601,
        "text": "Write a function add(a, b) returning a + b.",
        "test_list": ["assert add(1, 2) == 3", "assert add(-1, 1) == 0"],
    },
    {
        "task_id": 11,
        "text": "Write a function mul(a, b) returning a * b.",
        "test_list": ["assert mul(2, 3) == 6"],
        "test_setup_code": "import math",
    },
]


@pytest.fixture
def data(tmp_path):
    p = tmp_path / "mbpp.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in PROBLEMS))
    return p


def test_split_filtering(data):
    assert [p["task_id"] for p in CodeEnv(split="train", path=data).problems] == [601]
    assert [p["task_id"] for p in CodeEnv(split="test", path=data).problems] == [11]


def test_prompt_shows_example_test(data):
    obs = CodeEnv(split="train", path=data).reset(seed=0)
    assert "add(1, 2) == 3" in obs and "code block" in obs


def test_correct_solution_full_reward(data):
    env = CodeEnv(split="train", path=data)
    env.reset(seed=0)
    obs, r, done = env.step("```python\ndef add(a, b):\n    return a + b\n```")
    assert (obs, r, done) == ("", 1.0, True)


def test_wrong_solution_partial_reward(data):
    env = CodeEnv(split="train", path=data)
    env.reset(seed=0)
    _, r, _ = env.step("```python\ndef add(a, b):\n    return abs(a) + abs(b)\n```")
    assert r == 0.5  # passes add(1, 2), fails add(-1, 1)


def test_setup_code_prepended(data):
    env = CodeEnv(split="test", path=data)
    env.reset(seed=0)
    _, r, _ = env.step("```python\ndef mul(a, b):\n    return a * b\n```")
    assert r == 1.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_code_env.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'smelt.envs.code'`

- [ ] **Step 3: Implement `src/smelt/envs/code.py`**

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_code_env.py -v`
Expected: PASS (all 5)

- [ ] **Step 5: Commit**

```bash
git add src/smelt/envs/code.py tests/test_code_env.py
git commit -m "feat(m1): CodeEnv — sandboxed MBPP code-exec environment"
```

---

### Task 4: verifiers / Environments-Hub adapter

**Files:**
- Create: `src/smelt/envs/hub.py`
- Modify: `pyproject.toml` (add `hub` optional extra)
- Test: `tests/test_hub.py`

- [ ] **Step 1: Write the failing tests** (duck-typed fake; no `verifiers` dependency in CI)

```python
"""Hub adapter tests against a duck-typed fake verifiers environment (no dependency)."""

from smelt.envs.hub import HubEnv


class Score:
    def __init__(self, reward):
        self.reward = reward


class FakeRubric:
    async def score_rollout(self, prompt, completion, answer, state, task, info):
        text = completion if isinstance(completion, str) else completion[-1]["content"]
        return Score(float(answer in text))


class FakeVerifiersEnv:
    system_prompt = "Be terse."
    message_type = "chat"

    def __init__(self, rows=None):
        self.dataset = rows or [
            {"question": "2+2?", "answer": "4"},
            {"question": "3+3?", "answer": "6"},
        ]
        self.rubric = FakeRubric()


def test_reset_builds_prompt():
    obs = HubEnv(FakeVerifiersEnv()).reset(seed=0)
    assert obs.startswith("Be terse.") and ("2+2?" in obs or "3+3?" in obs)


def test_step_scores_via_rubric():
    env = HubEnv(FakeVerifiersEnv(rows=[{"question": "2+2?", "answer": "4"}]))
    env.reset(seed=123)
    obs, r, done = env.step("it is 4")
    assert (obs, r, done) == ("", 1.0, True)
    env.reset(seed=123)
    assert env.step("dunno")[1] == 0.0


def test_completion_format_env_gets_plain_string():
    v = FakeVerifiersEnv(rows=[{"question": "2+2?", "answer": "4"}])
    v.message_type = "completion"
    env = HubEnv(v)
    env.reset(seed=0)
    assert env.step("4")[1] == 1.0  # FakeRubric saw a str, not messages


def test_chat_prompt_rows():
    v = FakeVerifiersEnv(rows=[{"prompt": [{"role": "user", "content": "hi?"}], "answer": "yo"}])
    v.system_prompt = None
    assert HubEnv(v).reset(seed=0) == "hi?"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_hub.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'smelt.envs.hub'`

- [ ] **Step 3: Implement `src/smelt/envs/hub.py`**

```python
"""Adapter: verifiers-style Environments (Prime Intellect Environments Hub) -> smelt Env.

Duck-typed against `verifiers.Environment`: needs `.dataset` (rows with question/prompt
and answer/info) and `.rubric.score_rollout(...)` (async). Install: `uv pip install
'smelt[hub]'` plus the env package itself (`prime env install owner/name`).
"""

import asyncio
import random


def _row_prompt(row: dict, system_prompt: str | None) -> str:
    q = row.get("question")
    if q is None:  # chat-format rows carry a message list in "prompt"
        q = "\n".join(m["content"] for m in (row.get("prompt") or []) if m.get("role") == "user")
    return f"{system_prompt}\n\n{q}" if system_prompt else q


class HubEnv:
    """Single-turn adapter; multi-turn verifiers envs (env_response) land with M2."""

    def __init__(self, venv):
        self.venv = venv
        self.rows = list(venv.dataset)
        self._row = None

    def reset(self, seed: int) -> str:
        self._row = self.rows[random.Random(seed).randrange(len(self.rows))]
        return _row_prompt(self._row, getattr(self.venv, "system_prompt", None))

    def step(self, action: str) -> tuple[str, float, bool]:
        row = self._row
        completion: str | list = [{"role": "assistant", "content": action}]
        if getattr(self.venv, "message_type", "chat") == "completion":
            completion = action
        score = asyncio.run(
            self.venv.rubric.score_rollout(
                prompt=row.get("prompt") or row.get("question", ""),
                completion=completion,
                answer=row.get("answer", ""),
                state={},
                task=row.get("task", "default"),
                info=row.get("info", {}),
            )
        )
        return "", float(score.reward), True


def load_hub_env(env_id: str, **kwargs):
    import verifiers  # lazy: only needed when a hub env is actually requested

    return HubEnv(verifiers.load_environment(env_id, **kwargs))
```

- [ ] **Step 4: Add the optional extra to `pyproject.toml`**

```toml
[project.optional-dependencies]
plot = ["matplotlib>=3.9"]
hub = ["verifiers>=0.1"]
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_hub.py -v`
Expected: PASS (all 4)

- [ ] **Step 6: Commit**

```bash
git add src/smelt/envs/hub.py tests/test_hub.py pyproject.toml
git commit -m "feat(m1): verifiers/Environments-Hub adapter (optional hub extra)"
```

---

### Task 5: Wire into `get_task`, CLI `--reward`, and `smelt eval`

**Files:**
- Modify: `src/smelt/rewards/__init__.py` (get_task)
- Modify: `src/smelt/cli.py` (`--reward` choices, new `eval` subcommand)
- Test: `tests/test_envs.py` (append)

- [ ] **Step 1: Write the failing tests** (append to `tests/test_envs.py`)

```python
def test_get_task_code_returns_callable():
    from smelt.rewards import get_task

    assert callable(get_task("code"))  # building examples (network) not exercised here


def test_get_task_unknown_lists_env_tasks():
    from smelt.rewards import get_task

    with pytest.raises(ValueError, match="hub:"):
        get_task("nope")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_envs.py -v`
Expected: the two new tests FAIL (`get_task("code")` raises ValueError today)

- [ ] **Step 3: Replace `get_task` in `src/smelt/rewards/__init__.py`**

```python
def get_task(name: str):
    """Return examples(n, seed=...) -> list[Example] for a named task."""
    if name == "format":
        from smelt.rewards.format import examples
    elif name == "gsm8k":
        from smelt.rewards.gsm8k import examples
    elif name == "code" or name.startswith("hub:"):
        from smelt.envs import as_examples, make_env

        def examples(n: int, seed: int = 0) -> list[Example]:
            return as_examples(make_env(name), n, seed)
    else:
        raise ValueError(f"unknown task {name!r}; available: format, gsm8k, code, hub:<env-id>")
    return examples
```

- [ ] **Step 4: Update `_add_train_flags` in `src/smelt/cli.py`** — drop the `choices=` allowlist (hub ids are open-ended; `get_task` already rejects unknowns with a good message):

```python
    p.add_argument(
        "--reward", dest="task", default="gsm8k", help="format | gsm8k | code | hub:<env-id>"
    )
```

- [ ] **Step 5: Add `run_eval` to `src/smelt/cli.py`** (after `run_bench`), plus imports and the subparser:

Add to the top-of-file imports:

```python
from pathlib import Path
```

Add the function:

```python
def run_eval(args) -> int:
    import mlx.core as mx
    from mlx.utils import tree_unflatten

    from smelt.envs import as_examples, make_env
    from smelt.rollout import RolloutEngine
    from smelt.trainer import TrainConfig, load_model

    model, tokenizer = load_model(TrainConfig(model=args.model))
    if args.adapter:
        adapter = Path(args.adapter) / "adapter.safetensors"
        model.update(tree_unflatten(list(mx.load(str(adapter)).items())))
    engine = RolloutEngine(model, tokenizer, max_tokens=args.max_tokens, temperature=0.0)
    examples = as_examples(make_env(args.env, split="test"), args.episodes, seed=args.seed)
    rewards = []
    for i, (prompt, reward_fn) in enumerate(examples):
        r = engine.rollout_group(prompt, reward_fn, group_size=1).trajectories[0].reward
        rewards.append(r)
        print(f"episode {i + 1}/{len(examples)}  reward={r:.3f}")
    print(
        json.dumps(
            {
                "env": args.env,
                "model": args.model,
                "adapter": args.adapter,
                "episodes": len(rewards),
                "reward_mean": sum(rewards) / max(len(rewards), 1),
            },
            indent=2,
        )
    )
    return 0
```

Add to `main()` before `args = p.parse_args(argv)`:

```python
    e = sub.add_parser("eval", help="held-out env eval: greedy decode, mean reward")
    e.add_argument("--env", required=True, help="code | hub:<env-id>")
    e.add_argument("--model", default="qwen3-1.7b")
    e.add_argument("--adapter", default=None, help="run dir containing adapter.safetensors")
    e.add_argument("--episodes", type=int, default=50)
    e.add_argument("--max-tokens", type=int, default=512)
    e.add_argument("--seed", type=int, default=0)
```

And the dispatch, before `return run_bench(args)`:

```python
    if args.cmd == "eval":
        return run_eval(args)
```

- [ ] **Step 6: Run the full offline suite**

Run: `uv run pytest -v`
Expected: PASS (all tests, old and new)

- [ ] **Step 7: Commit**

```bash
git add src/smelt/rewards/__init__.py src/smelt/cli.py tests/test_envs.py
git commit -m "feat(m1): wire envs into get_task + CLI; add smelt eval (held-out)"
```

---

### Task 6: Probe the real `verifiers` API

The adapter is duck-typed from documented behavior; this task checks it against the real library and fixes drift. **If `hub.py` changes here, update `tests/test_hub.py`'s fake to match the settled surface.**

- [ ] **Step 1: Install verifiers into the env**

Run: `uv pip install verifiers`
Expected: installs (pulls openai/datasets). If the install fails, record the error in the Status note, keep the duck-typed adapter as-is, and skip to Task 7 — the fake-based tests remain the contract.

- [ ] **Step 2: Probe script** — write to the scratchpad (not the repo), run it:

```python
"""Probe: does HubEnv work against a real verifiers SingleTurnEnv built locally?"""

import verifiers as vf
from datasets import Dataset

from smelt.envs.hub import HubEnv


def correct(completion, answer, **kwargs) -> float:
    text = completion if isinstance(completion, str) else completion[-1]["content"]
    return float(answer in text)


ds = Dataset.from_list([{"question": "2+2?", "answer": "4"}])
venv = vf.SingleTurnEnv(dataset=ds, rubric=vf.Rubric(funcs=[correct]), system_prompt="Terse.")
env = HubEnv(venv)
obs = env.reset(seed=0)
print("obs:", obs)
_, r, done = env.step("the answer is 4")
print("reward:", r, "done:", done)
assert r == 1.0 and done
env.reset(seed=0)
assert env.step("no idea")[1] == 0.0
print("PROBE OK")
```

Run: `uv run python <scratchpad>/probe_verifiers.py`
Expected: `PROBE OK`. If `score_rollout`'s signature or return shape differs (e.g. positional args, different kwarg names, `.reward` missing), adjust `HubEnv.step` to the real signature, mirror the change in `tests/test_hub.py`'s `FakeRubric`, and re-run both the probe and `uv run pytest tests/test_hub.py`.

- [ ] **Step 3: Commit any adapter fixes**

```bash
git add src/smelt/envs/hub.py tests/test_hub.py
git commit -m "fix(m1): align hub adapter with real verifiers API"
```

(Skip the commit if the probe passed unchanged.)

---

### Task 7: End-to-end verification on real models

- [ ] **Step 1: Lint/format**

Run: `uv run ruff format --check src tests && uv run ruff check src tests`
Expected: clean (run `uv run ruff format src tests` first if needed)

- [ ] **Step 2: Full test suite**

Run: `uv run pytest -v`
Expected: all PASS

- [ ] **Step 3: Smoke gate** (CLAUDE.md: must stay green before claiming any trainer change works)

Run: `uv run smelt smoke`
Expected: `SMOKE PASS` (slope > 0, peak < 6GB, < 5 min)

- [ ] **Step 4: Tiny real training run on the code env** (0.6B, 2 steps — checks MBPP download, prompt shape, sandbox rewards under the real rollout loop)

Run: `uv run smelt train --reward code --model qwen3-0.6b --steps 2 --group 2 --max-tokens 256 --run-name m1-code-sanity`
Expected: 2 steps logged with finite reward_mean, no exceptions

- [ ] **Step 5: Held-out eval command works**

Run: `uv run smelt eval --env code --model qwen3-0.6b --episodes 3 --max-tokens 256`
Expected: 3 episode lines + JSON summary with `reward_mean` (value itself doesn't matter at 0.6B)

- [ ] **Step 6: Commit any fixes surfaced by steps 1–5**

```bash
git add -A && git commit -m "fix(m1): e2e verification fixes"
```

(Skip if nothing changed.)

---

### Task 8: Docs, status, merge

**Files:**
- Modify: `CLAUDE.md` (Status section)
- Modify: `README.md` (envs + eval usage)

- [ ] **Step 1: Update CLAUDE.md Status** — add a dated line: M1 landed (Env protocol, as_examples bridge, CodeEnv/MBPP with train/test split, hub adapter as optional extra, `smelt eval`); note the probe outcome for verifiers; note "Next: M2 — multi-turn rollouts, observation-token masking, per-turn credit assignment."

- [ ] **Step 2: Update README** — short "Environments" section: the Env protocol, `--reward code`, `--reward hub:<env-id>` (+ `uv pip install 'smelt[hub]'`), and `smelt eval --env code --adapter runs/<name>`.

- [ ] **Step 3: Commit docs**

```bash
git add CLAUDE.md README.md
git commit -m "docs(m1): status + envs/eval usage"
```

- [ ] **Step 4: Merge to main (local only, no push)**

```bash
git checkout main && git merge --no-ff feat/m1-envs -m "Merge feat/m1-envs: M1 Env protocol, hub adapter, code-exec env"
```

---

## Self-review notes

- **Spec coverage:** Env protocol (Task 2), verifiers/Hub adapter (Tasks 4, 6), sandboxed code-exec environment (Task 3) — all three M1 bullets. `smelt eval` is the one addition, motivated by the recorded overnight finding, not speculation.
- **Deviation from spec:** `reset(seed)` vs. spec's bare `reset()` — recorded in the header with the reason (episode replay for groups + reward scoring without env cloning).
- **Type consistency:** `Example = tuple[str, RewardFn]`, `RewardFn(prompt, completion) -> float` (existing `smelt.rewards` types) used unchanged throughout; `rollout_group(prompt, reward_fn, group_size)` matches the existing engine signature.
- **Known ceilings (deliberate):** single-turn-only training bridge (M2 replaces it); hub adapter scores locally rather than using verifiers' own rollout loop (their loop needs an OpenAI client; ours needs logprobs from our own generation — revisit in M3 when async rollouts land).
