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


def test_get_task_code_returns_callable():
    from smelt.rewards import get_task

    assert callable(get_task("code"))  # building examples (network) not exercised here


def test_get_task_unknown_lists_env_tasks():
    from smelt.rewards import get_task

    with pytest.raises(ValueError, match="hub:"):
        get_task("nope")
