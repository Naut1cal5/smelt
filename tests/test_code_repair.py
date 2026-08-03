"""CodeRepairEnv: multi-turn repair loop. Uses a 1-problem fixture file, no network."""

import json

import pytest

from smelt.envs import make_env
from smelt.envs.code import CodeRepairEnv, _redact

PROBLEM = {
    "task_id": 700,
    "text": "Write a function add(a, b) returning the sum.",
    "test_list": [
        "assert add(1, 2) == 3",
        "assert add(2, 2) == 4",
        "assert add(-1, 1) == 0",
    ],
    "test_setup_code": "",
}


@pytest.fixture
def env(tmp_path):
    p = tmp_path / "mbpp.jsonl"
    p.write_text(json.dumps(PROBLEM) + "\n")
    return CodeRepairEnv(split="train", path=p)


def _fenced(code: str) -> str:
    return f"```python\n{code}\n```"


def test_redact_hides_expected_values():
    assert _redact("assert add(1, 2) == 3") == "assert add(1, 2) == <expected output hidden>"
    two = "x = 1\nassert f(x) == [1, 2]"
    assert "<expected output hidden>" in _redact(two) and "[1, 2]" not in _redact(two)


def test_full_pass_ends_episode_with_final_fraction(env):
    env.reset(seed=0)
    obs, reward, done = env.step(_fenced("def add(a, b):\n    return a + b"))
    assert done and reward == 1.0 and obs == ""


def test_repair_loop_rewards_improvement_deltas(env):
    env.reset(seed=0)
    obs, r1, done = env.step(_fenced("def add(a, b):\n    return 4"))  # only 2+2 passes
    assert not done and abs(r1 - 1 / 3) < 1e-9
    assert "failed" in obs.lower() and "```python" in obs
    _obs2, r2, done2 = env.step(_fenced("def add(a, b):\n    return a + b"))
    assert done2 and abs(r2 - 2 / 3) < 1e-9  # delta to 3/3; episode return telescopes to 1.0


def test_feedback_never_leaks_expected_values(env):
    env.reset(seed=0)
    obs, _, done = env.step(_fenced("def add(a, b):\n    return 99"))
    assert not done
    # neither the redacted test line nor the traceback tail may contain an RHS literal
    for literal in ("== 3", "== 4", "== 0"):
        assert literal not in obs


def test_registry_knows_code_repair():
    env = make_env("code-repair", split="test")
    assert type(env).__name__ == "CodeRepairEnv"
