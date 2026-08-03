"""Hack-resistant reward components: honeypots, tamper probes, side-effect checks.

Standalone module (no changes to code_exec). Composable pure functions
(prompt, completion) -> float in [0, 1]. See docs/rewards-hardening.md.
"""

from smelt.rewards import RewardFn


def gate(*checks: RewardFn, then: RewardFn) -> RewardFn:
    """0.0 unless every check scores exactly 1.0; otherwise defer to `then`."""

    def reward(prompt: str, completion: str) -> float:
        if any(check(prompt, completion) < 1.0 for check in checks):
            return 0.0
        return then(prompt, completion)

    return reward


def weighted(*pairs: tuple[float, RewardFn]) -> RewardFn:
    """Weight-normalized sum of reward fns."""
    total = sum(w for w, _ in pairs)

    def reward(prompt: str, completion: str) -> float:
        return sum(w * fn(prompt, completion) for w, fn in pairs) / total

    return reward
