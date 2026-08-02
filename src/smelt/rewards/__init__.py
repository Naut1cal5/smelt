"""Rewards: pure functions (prompt, completion) -> float in [0, 1]."""

from collections.abc import Callable

RewardFn = Callable[[str, str], float]
Example = tuple[str, RewardFn]  # (prompt, reward bound to that prompt's gold data)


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
