"""Code-execution reward: fraction of tests passing, each test in its own `python -I` subprocess.

Hack resistance: per-test process isolation, rlimits + wall timeout, and a random success
marker the solution can't predict. Import-time `os._exit(0)` skips the marker -> fail.
# ponytail: process-level sandbox only (no fs/network jail; nonce is ps-visible).
# Upgrade path: macOS sandbox-exec/seatbelt profile if adversarial models matter.
"""

import re
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path

_FENCE_RE = re.compile(r"```(?:python)?\n(.*?)```", re.DOTALL)


def extract_code(completion: str) -> str:
    blocks = _FENCE_RE.findall(completion)
    if not blocks:
        return completion
    # prefer fences that define something: models often add a usage/assert fence last
    defs = [b for b in blocks if re.search(r"^\s*(def|class)\s", b, re.MULTILINE)]
    return (defs or blocks)[-1]


def _set_limits():
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    try:
        resource.setrlimit(resource.RLIMIT_DATA, (512 * 1024**2, 512 * 1024**2))
        resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
    except (ValueError, OSError):
        pass  # macOS enforces these loosely; the wall timeout is the real backstop


def _run_one(workdir: str, test: str, timeout_s: float) -> tuple[bool, str]:
    marker = "FORGE_OK_" + secrets.token_hex(8)
    # -I drops cwd from sys.path; re-add the workdir explicitly so `solution` imports.
    # globals().update instead of `import *`: MBPP solutions use underscore names (_sum)
    # that `import *` silently drops.
    src = (
        f"import sys\nsys.path.insert(0, {workdir!r})\n"
        "import solution\n"
        "globals().update({k: v for k, v in vars(solution).items() if not k.startswith('__')})\n"
        f"{test}\nprint({marker!r})"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", src],
            cwd=workdir,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            preexec_fn=_set_limits,
            env={},
            check=False,  # nonzero exit = failed test, scored not raised
        )
    except subprocess.TimeoutExpired:
        return False, f"timeout after {timeout_s}s"
    if proc.returncode == 0 and proc.stdout.strip().splitlines()[-1:] == [marker]:
        return True, ""
    if proc.returncode == 0:
        return False, "no success marker (early exit?)"
    return False, proc.stderr[-800:]


def run_tests(code: str, tests: list[str], timeout_s: float = 5.0) -> list[tuple[bool, str]]:
    """Run each test against `code` in its own sandboxed subprocess: (passed, detail)."""
    with tempfile.TemporaryDirectory() as td:
        Path(td, "solution.py").write_text(code)
        return [_run_one(td, t, timeout_s) for t in tests]


def make_code_reward(tests: list[str], timeout_s: float = 5.0):
    def reward(prompt: str, completion: str) -> float:
        results = run_tests(extract_code(completion), tests, timeout_s)
        return sum(ok for ok, _ in results) / max(len(tests), 1)

    return reward
