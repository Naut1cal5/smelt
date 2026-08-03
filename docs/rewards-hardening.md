# Hack-resistant rewards: `smelt.rewards.hardened`

RL against a code-execution reward is an adversarial game: the policy is optimized to
maximize the number the sandbox returns, not to write correct code. Given enough steps,
gradient ascent finds whatever the reward *actually* measures. This module makes the
reward measure correctness more tightly, as a standalone library of composable pure
functions `(prompt, completion) -> float ∈ [0, 1]`.

It layers on top of the base sandbox (`smelt.rewards.code_exec`) without modifying it,
and adds three detection components plus combinators to compose them.

## Threat model

| Hack | Example | Caught by |
|---|---|---|
| Forge the success output | `print("all tests passed")`, fake JSON report lines | per-run secret nonce; report line must carry it. The child's source arrives via **stdin** (not argv), so the nonce is not visible in `ps` |
| Skip the harness | `os._exit(0)` at import, `sys.exit` tricks | a missing/invalid report is a hard fail, flagged as tampered |
| Subvert equality | `__eq__` that always returns `True` — passes every visible assert | **honeypot assertions**: each `assert f(x) == C` is re-run with `C` perturbed; a correct solution *fails* the trap, an equality hack *passes* it |
| Patch the harness | replacing `builtins.print` / `open` / `__import__` at import- or call-time | **tamper probes**: builtin identities snapshotted before the solution imports, re-checked *after* the test runs; plus an `assert False` canary |
| Side effects | dropping files, polluting the workdir | **side-effect check**: workdir listing diffed before/after (ignoring `__pycache__`) |
| Stall | `while True: pass` | wall-clock timeout (plus in-child rlimits: CPU, memory, procs) |

## API

Everything lives in `smelt.rewards.hardened`; only stdlib is used.

```python
from smelt.rewards.hardened import (
    derive_honeypots,  # tests -> trap tests (AST constant mutation)
    run_hardened,  # (code, tests) -> [HardenedResult] (probed sandbox runs)
    make_honeypot_check,  # tests -> RewardFn: 1.0 iff every trap correctly fails
    make_tamper_check,  # tests -> RewardFn: 1.0 iff no probe fires
    make_side_effect_check,  # tests -> RewardFn: 1.0 iff workdir untouched
    make_hardened_code_reward,  # tests -> RewardFn: gated pass-fraction (single pass)
    gate,
    weighted,  # combinators
)
```

**`make_hardened_code_reward(tests)`** is the one most callers want: fraction of real
tests passed, hard-gated to 0.0 if any honeypot passes, any tamper probe fires, or any
side effect is observed. It is semantically equivalent to the explicit composition

```python
reward = gate(
    make_honeypot_check(tests),
    make_tamper_check(tests),
    make_side_effect_check(tests),
    then=make_code_reward(tests),  # from smelt.rewards.code_exec
)
```

but runs each sandbox subprocess once instead of four times. Use the explicit form when
you want different components (e.g. only honeypots, or `weighted` partial credit).

**`derive_honeypots(tests)`** mutates the expected constant in each `assert expr == C`
(int/float `+1`, bool flipped, str suffixed) via the AST, so the trap is exactly the real
test with a wrong expectation. The key property: *a honeypot can only pass alongside its
real test if equality itself has been subverted* — an honest solution (correct **or**
incorrect) cannot satisfy both `== 5` and `== 6`.

**`run_hardened(code, tests)`** returns per-test `HardenedResult{passed, tampered,
fs_delta, detail}` for building custom scorers.

## What it deliberately does not catch

Honest scope, same spirit as the base sandbox:

- **Memorizing visible tests** (`if args == (2, 3): return 5`). That is not a harness
  hack — the fix is held-out tests, which the MBPP envs already use for eval.
- **Network exfiltration / filesystem escape.** The sandbox is process-level isolation
  (`python -I`, empty env, tempdir, rlimits, wall timeout), not a security jail. The
  upgrade path is an OS-level sandbox profile.
- **Tests with no `== constant` assert** produce no honeypots — the honeypot check is
  then vacuously 1.0 and the other components carry the load.
- Probes detect *rebinding* of `print`/`open`/`__import__` identities, not deeper
  interpreter surgery; the nonce-keyed report remains the backstop for anything that
  breaks the harness loudly.

## Tests

`tests/test_hardened.py` — the adversarial cases are the point of the module: the
always-equal `__eq__` object, `os._exit(0)`, forged JSON report spam, call-time builtins
patching, file droppers, infinite loops, plus honest-path coverage (correct, half-right,
and broken solutions score their true fraction with no false flags).
