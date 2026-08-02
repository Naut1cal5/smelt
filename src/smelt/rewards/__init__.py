"""Rewards: pure functions (prompt, completion) -> float in [0, 1]."""

from collections.abc import Callable

RewardFn = Callable[[str, str], float]
Example = tuple[str, RewardFn]  # (prompt, reward bound to that prompt's gold data)


def get_task(name: str):
    """Return examples(n, seed=...) -> list[Example] for a reward-fn task."""
    if name == "format":
        from smelt.rewards.format import examples
    elif name == "gsm8k":
        from smelt.rewards.gsm8k import examples
    else:
        raise ValueError(
            f"unknown reward-fn task {name!r}; envs (code, code-repair, hub:<id>) "
            "go through smelt.envs.get_env"
        )
    return examples
