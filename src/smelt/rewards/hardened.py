"""Hack-resistant reward components: honeypots, tamper probes, side-effect checks.

Standalone module (no changes to code_exec). Composable pure functions
(prompt, completion) -> float in [0, 1]. See docs/rewards-hardening.md.
"""

import ast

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


def _mutate(value):
    """Return a perturbed constant, or None if the type isn't supported."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return value + 1
    if isinstance(value, str):
        return value + "_hp"
    return None


def derive_honeypots(tests: list[str]) -> list[str]:
    """One trap test per mutable input test: the expected constant in an
    `== <const>` assert is perturbed, so a correct solution FAILS it.
    A honeypot can only pass alongside its real test if equality itself is
    subverted (e.g. an always-True __eq__) — that's the signal.
    Tests with no mutable equality assert are skipped."""
    out = []
    for test in tests:
        try:
            tree = ast.parse(test)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Compare)
                and len(node.ops) == 1
                and isinstance(node.ops[0], ast.Eq)
            ):
                continue
            for side in (node.comparators[0], node.left):
                if isinstance(side, ast.Constant) and (m := _mutate(side.value)) is not None:
                    side.value = m
                    out.append(ast.unparse(tree))
                    break
            else:
                continue
            break
    return out
