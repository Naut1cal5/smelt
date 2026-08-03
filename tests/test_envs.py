"""Env factory tests: FnEnv wrapping, get_env routing, registry errors."""

import pytest

from smelt.envs import FnEnv, get_env, make_env


def test_fnenv_wraps_examples_single_turn():
    examples = [("p0", lambda p, c: 0.25), ("p1", lambda p, c: 1.0)]
    env = FnEnv(examples)
    prompt = env.reset(seed=7)
    assert prompt in ("p0", "p1")
    assert env.reset(seed=7) == prompt  # deterministic in seed
    obs, reward, done = env.step("anything")
    assert done and obs == "" and reward in (0.25, 1.0)


def test_get_env_routes_reward_fn_tasks_and_envs():
    env = get_env("format", n_examples=4, seed=0)
    assert isinstance(env, FnEnv)
    code = get_env("code", split="test")
    assert type(code).__name__ == "CodeEnv"


def test_get_env_unknown_name():
    with pytest.raises(ValueError):
        get_env("nope")


def test_make_env_unknown():
    with pytest.raises(ValueError, match="unknown env"):
        make_env("nope")


def test_get_task_env_names_point_to_envs():
    from smelt.rewards import get_task

    with pytest.raises(ValueError, match="get_env"):
        get_task("code")
