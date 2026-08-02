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
