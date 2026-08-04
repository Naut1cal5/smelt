"""Environments (M2): episodic reset/step protocol, trained via multi-turn rollouts.

Every task is an Env. Reward-fn tasks (format, gsm8k) wrap as single-turn FnEnvs; real
envs (code, code-repair, hub:*) implement the protocol directly. One factory: get_env.
"""

import random
from typing import Protocol


class Env(Protocol):
    """Episodic environment. reset(seed) must be deterministic in seed: the same seed
    replays the same episode — GRPO groups and reward replay both rely on this."""

    def reset(self, seed: int) -> str:
        """Start an episode; returns the initial observation (the prompt)."""
        ...

    def step(self, action: str) -> tuple[str, float, bool]:
        """Apply the model's action; returns (observation, reward, done)."""
        ...


class FnEnv:
    """Single-turn env over (prompt, reward_fn) examples — runs v0.1 reward-fn tasks
    (format, gsm8k) through the one episode path."""

    def __init__(self, examples):
        self.examples = examples

    def reset(self, seed: int) -> str:
        self._prompt, self._reward = self.examples[
            random.Random(seed).randrange(len(self.examples))
        ]
        return self._prompt

    def step(self, action: str) -> tuple[str, float, bool]:
        return "", self._reward(self._prompt, action), True


def make_env(name: str, split: str = "train") -> Env:
    if name == "code":
        from smelt.envs.code import CodeEnv

        return CodeEnv(split=split)
    if name == "code-repair":
        from smelt.envs.code import CodeRepairEnv

        return CodeRepairEnv(split=split)
    if name == "terminal":
        from smelt.envs.terminal import TerminalEnv

        return TerminalEnv(split=split)
    if name.startswith("hub:"):
        from smelt.envs.hub import load_hub_env

        return load_hub_env(name[4:])
    raise ValueError(
        f"unknown env {name!r}; available: code, code-repair, terminal, hub:<env-id>"
    )


def get_env(name: str, *, split: str = "train", n_examples: int = 512, seed: int = 0) -> Env:
    """One factory for every task: reward-fn tasks wrap as single-turn envs; env names
    route to make_env. n_examples/seed only apply to reward-fn tasks."""
    if name in ("format", "gsm8k"):
        from smelt.rewards import get_task

        return FnEnv(get_task(name)(n_examples, seed=seed))
    return make_env(name, split=split)
