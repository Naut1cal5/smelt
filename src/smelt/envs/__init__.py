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
