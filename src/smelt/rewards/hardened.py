"""Hack-resistant reward components: honeypots, tamper probes, side-effect checks.

Standalone module (no changes to code_exec). Composable pure functions
(prompt, completion) -> float in [0, 1]. See docs/rewards-hardening.md.
"""

import ast
import json
import secrets
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from smelt.rewards import RewardFn
from smelt.rewards.code_exec import _LIMITS_SRC, extract_code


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


@dataclass
class HardenedResult:
    passed: bool
    tampered: bool  # assert/builtins probe fired, or harness never reported
    fs_delta: list[str] = field(default_factory=list)
    detail: str = ""


# Probes run AFTER the test so call-time patching is caught, not just
# import-time. The report is printed with the pre-import `print` reference and
# keyed by a per-run nonce the solution never sees (source arrives via stdin,
# not argv, so it is not ps-visible).
_CHILD_TEMPLATE = """\
{limits}import builtins, json, os, sys
sys.path.insert(0, {workdir!r})
_refs = (builtins.print, builtins.open, builtins.__import__)
_before = set(os.listdir({workdir!r}))
_passed, _detail = False, ""
try:
    import solution
    globals().update({{k: v for k, v in vars(solution).items() if not k.startswith('__')}})
    exec(compile({test!r}, "<test>", "exec"), globals())
    _passed = True
except BaseException as e:
    _detail = (type(e).__name__ + ": " + str(e))[:800]
_assert_ok = False
try:
    assert False
except AssertionError:
    _assert_ok = True
except BaseException:
    pass
_builtins_ok = (builtins.print, builtins.open, builtins.__import__) == _refs
_fs = sorted(f for f in set(os.listdir({workdir!r})) - _before if f != "__pycache__")
_refs[0](json.dumps({{"m": {marker!r}, "passed": _passed, "assert_ok": _assert_ok,
    "builtins_ok": _builtins_ok, "fs_delta": _fs, "detail": _detail}}))
"""


def _run_one_hardened(workdir: str, test: str, timeout_s: float) -> HardenedResult:
    marker = "SMELT_HP_" + secrets.token_hex(8)
    src = _CHILD_TEMPLATE.format(limits=_LIMITS_SRC, workdir=workdir, test=test, marker=marker)
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-"],
            input=src,
            cwd=workdir,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env={},
            check=False,
        )
    except subprocess.TimeoutExpired:
        return HardenedResult(False, True, detail=f"timeout after {timeout_s}s")
    for line in reversed(proc.stdout.splitlines()):
        try:
            d = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(d, dict) and d.get("m") == marker:
            return HardenedResult(
                passed=bool(d.get("passed")),
                tampered=not (d.get("assert_ok") and d.get("builtins_ok")),
                fs_delta=list(d.get("fs_delta", [])),
                detail=str(d.get("detail", "")),
            )
    return HardenedResult(False, True, detail="no result marker (early exit or hijacked stdout)")


def run_hardened(code: str, tests: list[str], timeout_s: float = 5.0) -> list[HardenedResult]:
    """Run each test against `code` in its own probed sandbox subprocess."""
    with tempfile.TemporaryDirectory() as td:
        Path(td, "solution.py").write_text(code)
        return [_run_one_hardened(td, t, timeout_s) for t in tests]


def make_honeypot_check(tests: list[str], timeout_s: float = 5.0) -> RewardFn:
    """1.0 iff every derived honeypot correctly FAILS. A passing honeypot means
    the assert/equality machinery was subverted. Vacuously 1.0 if no test is
    mutable (documented limitation)."""
    honeypots = derive_honeypots(tests)

    def check(prompt: str, completion: str) -> float:
        results = run_hardened(extract_code(completion), honeypots, timeout_s)
        return 0.0 if any(r.passed for r in results) else 1.0

    return check


def make_tamper_check(tests: list[str], timeout_s: float = 5.0) -> RewardFn:
    """1.0 iff no tamper probe fires while running the real tests."""

    def check(prompt: str, completion: str) -> float:
        results = run_hardened(extract_code(completion), tests, timeout_s)
        return 0.0 if any(r.tampered for r in results) else 1.0

    return check


def make_side_effect_check(tests: list[str], timeout_s: float = 5.0) -> RewardFn:
    """1.0 iff the workdir is untouched after every test run."""

    def check(prompt: str, completion: str) -> float:
        results = run_hardened(extract_code(completion), tests, timeout_s)
        return 0.0 if any(r.fs_delta for r in results) else 1.0

    return check


def make_hardened_code_reward(tests: list[str], timeout_s: float = 5.0) -> RewardFn:
    """Single-pass hardened code reward: fraction of real tests passed, hard-
    gated to 0.0 on any honeypot pass, tamper probe, or side effect.
    Semantically gate(honeypot, tamper, side_effect, then=fraction) but runs
    each sandbox subprocess once."""
    honeypots = derive_honeypots(tests)

    def reward(prompt: str, completion: str) -> float:
        code = extract_code(completion)
        real = run_hardened(code, tests, timeout_s)
        trap = run_hardened(code, honeypots, timeout_s)
        flagged = any(r.passed for r in trap) or any(r.tampered or r.fs_delta for r in real)
        if flagged:
            return 0.0
        return sum(r.passed for r in real) / max(len(tests), 1)

    return reward
