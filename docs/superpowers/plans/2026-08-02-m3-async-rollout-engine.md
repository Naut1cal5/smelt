# M3: Async Rollout Engine + Zero-Copy Technical Report — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Cut GRPO step wall-clock by batching group decode on the GPU and running env sandboxes in parallel on the CPU, then publish the zero-copy shared-weights technical report with measured evidence.

**Architecture:** The rollout engine gains a batched group path: the shared prompt is prefilled once at B=1, the KV cache is tiled to B=G, and all G episodes of a group decode in lockstep ([G,1] forwards) for turn 1; at turn boundaries the G `env.step` sandbox calls run concurrently in a thread pool, and rows that continue get their cache row sliced out and proceed through the existing sequential per-row path. The report formalizes the one-weight-buffer claim (rollout policy = trainer base = GRPO reference) with a measured probe including a load-a-second-copy counterfactual.

**Tech Stack:** mlx 0.32+/mlx-lm 0.31.3 (`KVCache` is batch-dim native: `.keys/.values` are `[B, H, T, D]` with a scalar `offset`; `make_sampler` samplers are batched-native: argmax/categorical over the last axis). Python 3.11, pytest (`slow` marker for model tests), ruff line-length 100.

---

## Why this scope (single-GPU honesty — do not re-litigate)

- **There is no decode/grad overlap win on one GPU.** verl-style async (rollout workers generate ahead while the learner trains) exploits *idle* accelerators. On an M4 Pro both phases contend for the same GPU; overlapping them buys nothing and adds staleness. Not built. The report says why.
- **The two real concurrencies:** (1) decode is memory-bandwidth-bound on the ~1GB 4-bit weights, so a [G,1] batched forward amortizes the weight read across G rows — the dominant win; (2) env sandboxes are pure CPU subprocesses that currently serialize against the GPU — G of them can run concurrently while the GPU idles at a turn boundary.
- **Turn 1 batches trivially, later turns don't.** All G rows share the identical prompt, so their cache positions stay aligned through turn 1 with a stock `KVCache` — no custom attention/position math. After turn 1, rows have different lengths and different obs fragments (misaligned positions), so turns 2+ continue **sequentially per row** via cache slicing, which is exactly the existing M2 code path. Turn 1 carries most of the tokens (propose ≈ 300–500 tok; repair turns are shorter), so this gets most of the win.
  `# ponytail: turn-sync batching; per-row-offset BatchKVCache + continuous batching is the upgrade if instrumentation shows turns 2+ dominate.`
- **Sampling parity is statistical, not bitwise, at temp > 0.** Batched sampling consumes the mx RNG stream differently than G sequential draws. Equivalence tests therefore run greedy (temp 0), where decode must match token-for-token.
- **Eval stays sequential** in M3 (`rollout_episode` batching across *different* prompts needs per-row offsets — out of scope, noted as future).

## Design notes: position alignment and cache surgery (read before Task 5)

Definitions for one batched group, prompt token ids `ids`, `P = len(ids)`:

- **Prefill** feeds `ids[:-1]` at B=1 → cache offset `P-1` (positions `0..P-2`). Tile to G rows. First batched feed is `ids[-1]` for every row (position `P-1`). After iteration 0 the prompt fully occupies `[0, P)` in every row.
- **Iteration k** (k = 0, 1, …): forward the `[G, 1]` feed, sample `s_k` per row. The token sampled at iteration k is **fed at iteration k+1** (position `P+k`). Row i samples `n_i` tokens total (`s_0 .. s_{n_i-1}`; the last is eos, or the row truncated at `n_i = max_tokens`).
- **The last sampled token is never validly fed** (same invariant as `stream_generate`/M2). The moment a row's turn ends, it feeds **pad** (its eos id) on subsequent iterations. Pads land at positions `≥ P + n_i - 1` in that row — garbage, dropped at slice time.
- **True cache length of row i:** `L_i = P + n_i - 1` (prompt + its first `n_i - 1` samples at aligned positions).
- **Continuation feed for row i in turn 2** mirrors M2 exactly: `feed = [s_{n_i-1}] + glue + observation_ids(...)` where `glue = []` if the row ended on eos else `[eos_token_id]` (manual close of a truncated turn, mask 0).
- **Loop ends** when every row's turn is over or `k == max_tokens - 1`.
- **Tile/slice via `KVCache.state`:** the `state` getter returns buffers sliced to `offset`; the setter sets `offset = keys.shape[2]`. So `tile` = get state, `mx.repeat(axis=0)`, set state (offset preserved = prefill length). `slice` = take `keys[i:i+1, :, :L_i, :]` from the raw buffers, set state (offset := `L_i`). No other offset bookkeeping exists.
- **Stateful envs force one env instance per row.** `CodeRepairEnv` carries `_tests`/`_prev` across `step()` calls, so G concurrent episodes need G envs. The batched API takes `envs: list[Env]`; `Env.reset(seed)` is deterministic in seed (protocol guarantee, asserted), so G fresh instances reset to the identical episode.
- **`preexec_fn` is a fork-safety bug once env threads exist** (Python docs: "not safe in the presence of threads"). Task 2 moves rlimit setup into the child's `-c` source *before* any thread pool lands. Everything else in `run_tests` is already thread-safe (per-call `TemporaryDirectory`, `cwd=` passed to subprocess, no globals).

## File map

| File | Change |
|---|---|
| `src/smelt/rollout.py` | timing fields on `GroupRollout`; `sample_batch`, `tile_cache`, `slice_cache`, `_Row` bookkeeping; `rollout_episode_group_batched`; per-row continuation `_continue_rows` |
| `src/smelt/rewards/code_exec.py` | rlimits set in-child; `preexec_fn` removed |
| `src/smelt/trainer.py` | `TrainConfig.batched_rollouts`; per-slot envs in `train()`; `decode_s/env_s/grad_s` logging |
| `src/smelt/cli.py` | `--no-batched-rollouts` escape hatch |
| `tests/test_code_exec_concurrency.py` | new: parallel sandbox safety |
| `tests/test_rollout_batched.py` | new: bookkeeping, cache surgery, sampler, equivalence |
| `benchmarks/async_engine_bench.py` | new: sequential vs batched engine tokens/s |
| `benchmarks/zero_copy_probe.py` | new: phase memory + second-copy counterfactual |
| `docs/reports/2026-08-zero-copy-shared-weights.md` | new: the technical report |

Execution constraint: Tasks 7–10 and 11–12 load models / burn GPU. **Do not start them while a training run is in progress.**

---

### Task 1: Phase timing instrumentation (decode_s / env_s / grad_s)

The before/after claim needs a baseline. The synchronous `repair-overnight` run (2026-08-02) is the baseline corpus once these fields exist for new runs; its `step_s` is already logged.

**Files:**
- Modify: `src/smelt/rollout.py` (GroupRollout fields, timers in `_episode`/`rollout_episode_group`)
- Modify: `src/smelt/trainer.py` (log the three keys in `train()`)
- Test: `tests/test_rollout_multiturn.py`

- [ ] **Step 1: Extend the slow group test with timing assertions** (in `tests/test_rollout_multiturn.py`, inside `test_rollout_episode_group_shares_prompt_and_seed` add at the end):

```python
    assert group.decode_s > 0.0
    assert group.env_s >= 0.0  # EchoEnv is ~instant but must be counted
```

And one fast test (no model) that the fields exist with defaults:

```python
def test_group_rollout_timing_defaults():
    from smelt.rollout import GroupRollout

    g = GroupRollout(prompt="p", prompt_tokens=[1], trajectories=[])
    assert g.decode_s == 0.0 and g.env_s == 0.0
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_rollout_multiturn.py::test_group_rollout_timing_defaults -q`
Expected: FAIL — `GroupRollout` has no `decode_s` attribute.

- [ ] **Step 3: Implement.** In `src/smelt/rollout.py` (`import time` at module top; add `field` to the dataclasses import when Task 4 needs it):

```python
@dataclass
class GroupRollout:
    prompt: str
    prompt_tokens: list[int]
    trajectories: list[Trajectory]
    decode_s: float = 0.0  # wall spent generating tokens (GPU)
    env_s: float = 0.0  # wall spent in env.step (CPU sandboxes)
```

In `RolloutEngine.__init__` add `self._decode_s = self._env_s = 0.0`. In `_episode`, time the two phases:

```python
        for turn in range(max_turns):
            gen_toks, gen_lps, parts = [], [], []
            t0 = time.perf_counter()
            for r in stream_generate(...):  # unchanged body
                ...
            self._decode_s += time.perf_counter() - t0
            ...
            t0 = time.perf_counter()
            obs, rew, done = _safe_step(env, action)
            self._env_s += time.perf_counter() - t0
```

In `rollout_episode_group`, zero both before the episode loop and copy into the return:

```python
        self._decode_s = self._env_s = 0.0
        ...
        return GroupRollout(prompt, ids, trajectories, self._decode_s, self._env_s)
```

In `trainer.train()`, time the gradient phase and log all three (inside `run_step`, around the `train_step` call):

```python
        def run_step(ep_seeds=ep_seeds):
            groups = [
                engine.rollout_episode_group(env, s, group_size, cfg.max_turns) for s in ep_seeds
            ]
            tg = time.time()
            metrics = train_step(model, optimizer, loss_and_grad, groups, cfg, pad_id)
            metrics |= {
                "decode_s": sum(g.decode_s for g in groups),
                "env_s": sum(g.env_s for g in groups),
                "grad_s": time.time() - tg,
            }
            return groups, metrics
```

(`logger.log(step, ..., **metrics, ...)` already passes them through; JSONL and console pick them up for free.)

- [ ] **Step 4: Run the fast suite + the touched slow file**

Run: `uv run pytest -m "not slow" -q && uv run pytest tests/test_rollout_multiturn.py -q`
Expected: all pass (slow file takes ~1–2 min loading 0.6B).

- [ ] **Step 5: Commit**

```bash
git add src/smelt/rollout.py src/smelt/trainer.py tests/test_rollout_multiturn.py
git commit -m "feat(m3): per-phase step timing (decode_s/env_s/grad_s) in rollout+trainer logs"
```

---

### Task 2: Move sandbox rlimits into the child (thread-safety prerequisite)

**Files:**
- Modify: `src/smelt/rewards/code_exec.py`
- Test: existing `tests/` sandbox tests (must stay green, unchanged)

- [ ] **Step 1: Replace `preexec_fn` with in-child limits.** In `code_exec.py`, delete `_set_limits` and prepend the limits to the subprocess source, before the solution import so nothing untrusted runs first:

```python
_LIMITS_SRC = (
    "import resource\n"
    "resource.setrlimit(resource.RLIMIT_CPU, (5, 5))\n"
    "try:\n"
    "    resource.setrlimit(resource.RLIMIT_DATA, (512 * 1024**2, 512 * 1024**2))\n"
    "    resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))\n"
    "except (ValueError, OSError):\n"
    "    pass\n"  # macOS enforces these loosely; the wall timeout is the real backstop
)


def _run_one(workdir: str, test: str, timeout_s: float) -> tuple[bool, str]:
    marker = "FORGE_OK_" + secrets.token_hex(8)
    # -I drops cwd from sys.path; re-add the workdir explicitly so `solution` imports.
    # rlimits are set inside the child (first lines of src): preexec_fn is not
    # fork-safe once the parent has threads (M3 runs sandboxes from a thread pool).
    src = (
        _LIMITS_SRC
        + f"import sys\nsys.path.insert(0, {workdir!r})\n"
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
```

(The rest of the file — `extract_code`, `run_tests`, `make_code_reward` — is unchanged; the module docstring's "# ponytail: process-level sandbox" note stays.)

- [ ] **Step 2: Run every sandbox/reward test**

Run: `uv run pytest tests/ -k "code" -q`
Expected: all pass — behavior identical (timeouts still fire, markers still required, rlimits enforced before any solution code runs).

- [ ] **Step 3: Commit**

```bash
git add src/smelt/rewards/code_exec.py
git commit -m "fix(m3): set sandbox rlimits in-child; preexec_fn is not fork-safe with threads"
```

---

### Task 3: Sandbox concurrency test

**Files:**
- Create: `tests/test_code_exec_concurrency.py`

- [ ] **Step 1: Write the test**

```python
"""run_tests must be safe from a thread pool: per-call tempdir, no shared state,
no preexec_fn (fork+threads deadlock risk)."""

from concurrent.futures import ThreadPoolExecutor

from smelt.rewards.code_exec import run_tests


def test_run_tests_parallel_distinct_payloads():
    codes = [f"def f(x):\n    return x + {i}\n" for i in range(4)]
    tests = [[f"assert f(0) == {i}"] for i in range(4)]
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(lambda ct: run_tests(ct[0], ct[1], 5.0), zip(codes, tests)))
    assert all(r[0][0] for r in results), results  # each payload passes its own test


def test_run_tests_parallel_failure_isolated():
    with ThreadPoolExecutor(max_workers=2) as ex:
        good, bad = ex.map(
            lambda ct: run_tests(ct[0], ct[1], 5.0),
            [
                ("def f():\n    return 1\n", ["assert f() == 1"]),
                ("def f():\n    return 2\n", ["assert f() == 1"]),
            ],
        )
    assert good[0][0] is True and bad[0][0] is False
```

- [ ] **Step 2: Run it**

Run: `uv run pytest tests/test_code_exec_concurrency.py -q`
Expected: 2 passed in < 10s, no hangs.

- [ ] **Step 3: Commit**

```bash
git add tests/test_code_exec_concurrency.py
git commit -m "test(m3): concurrent sandbox runs are isolated and deadlock-free"
```

---

### Task 4: Row bookkeeping for batched decode (pure, model-free)

**Files:**
- Modify: `src/smelt/rollout.py`
- Create: `tests/test_rollout_batched.py`

- [ ] **Step 1: Write the failing tests** (new file `tests/test_rollout_batched.py`):

```python
"""Batched rollout mechanics. Bookkeeping and cache surgery are model-free;
equivalence tests load 0.6B and are marked slow."""

import mlx.core as mx
import pytest

from smelt.rollout import _Row

EOS = 99


def _drive(row, samples, max_tokens=8):
    """Feed sampled (token, logprob) pairs until the turn ends; return #consumed."""
    for i, (t, lp) in enumerate(samples):
        row.absorb(t, lp, {EOS}, max_tokens)
        if row.turn_over:
            return i + 1
    return len(samples)


def test_row_eos_ends_turn_and_true_len():
    row = _Row(prompt_len=10)
    used = _drive(row, [(1, -0.1), (2, -0.2), (EOS, -0.3)])
    assert used == 3
    assert row.gen_toks == [1, 2, EOS] and row.hit_eos
    assert row.true_len == 10 + 3 - 1  # last sample never fed: L = P + n - 1


def test_row_truncation_at_max_tokens():
    row = _Row(prompt_len=4)
    _drive(row, [(7, -0.5)] * 8, max_tokens=8)
    assert row.turn_over and not row.hit_eos and len(row.gen_toks) == 8
    assert row.true_len == 4 + 8 - 1


def test_row_commit_turn_accumulates_trajectory_fields():
    row = _Row(prompt_len=5)
    _drive(row, [(1, -0.1), (EOS, -0.2)])
    row.commit_turn(turn=0, action="hi", reward=0.25, done=False)
    assert row.last_sample == EOS and row.hit_eos_last  # snapshots for the turn-2 feed
    row.absorb_obs([50, 51], next_turn=1)
    assert row.tokens == [1, EOS, 50, 51]
    assert row.action_mask == [1, 1, 0, 0]
    assert row.turn_ids == [0, 0, 1, 1]
    assert row.logprobs == [-0.1, -0.2, 0.0, 0.0]
    assert row.turn_rewards == [0.25]
    assert not row.done and row.gen_toks == []  # re-armed for next turn
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_rollout_batched.py -q`
Expected: FAIL — `cannot import name '_Row'`.

- [ ] **Step 3: Implement `_Row`** in `src/smelt/rollout.py` (below `GroupRollout`; needs `from dataclasses import dataclass, field`):

```python
@dataclass
class _Row:
    """One episode slot in a batched group decode. Tracks the current turn's samples
    and the accumulated Trajectory fields. Positions per the M3 design notes: the
    last sample of a turn is never fed, so true cache len = prompt_len + n - 1."""

    prompt_len: int
    tokens: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    action_mask: list[int] = field(default_factory=list)
    turn_ids: list[int] = field(default_factory=list)
    turn_rewards: list[float] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    gen_toks: list[int] = field(default_factory=list)
    gen_lps: list[float] = field(default_factory=list)
    turn_over: bool = False
    hit_eos: bool = False
    done: bool = False
    last_sample: int = -1  # gen_toks[-1] snapshotted at commit_turn (turn-2 feed head)
    hit_eos_last: bool = False  # hit_eos snapshotted at commit_turn (glue decision)
    pending_obs: str = ""  # obs returned by env.step, consumed if the row continues

    @property
    def true_len(self) -> int:
        return self.prompt_len + max(len(self.gen_toks) - 1, 0)

    def absorb(self, tok: int, lp: float, eos_ids: set[int], max_tokens: int) -> None:
        if self.turn_over:
            return
        self.gen_toks.append(tok)
        self.gen_lps.append(lp)
        if tok in eos_ids:
            self.turn_over = self.hit_eos = True
        elif len(self.gen_toks) >= max_tokens:
            self.turn_over = True

    def commit_turn(self, turn: int, action: str, reward: float, done: bool) -> None:
        n = len(self.gen_toks)
        self.tokens += self.gen_toks
        self.logprobs += self.gen_lps
        self.action_mask += [1] * n
        self.turn_ids += [turn] * n
        self.texts.append(action)
        self.turn_rewards.append(reward)
        self.done = done
        self.last_sample = self.gen_toks[-1] if self.gen_toks else -1
        self.hit_eos_last = self.hit_eos

    def absorb_obs(self, frag: list[int], next_turn: int) -> None:
        self.tokens += frag
        self.logprobs += [0.0] * len(frag)
        self.action_mask += [0] * len(frag)
        self.turn_ids += [next_turn] * len(frag)
        self.gen_toks, self.gen_lps = [], []
        self.turn_over = self.hit_eos = False

    def to_trajectory(self) -> Trajectory:
        return Trajectory(
            self.tokens,
            self.logprobs,
            self.action_mask,
            self.turn_ids,
            self.turn_rewards,
            "\n".join(self.texts),
        )
```

Note `true_len` must be read **before** `absorb_obs` clears `gen_toks` — the batched path slices the cache at the turn boundary, before any obs is absorbed. The turn-2 feed in `_continue_rows` (Task 7) is `[last_sample] + glue + frag`, and `absorb_obs` records `glue + frag` (mask 0) while `last_sample` is already recorded (mask 1, it was a sampled token).

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_rollout_batched.py -q`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add src/smelt/rollout.py tests/test_rollout_batched.py
git commit -m "feat(m3): _Row bookkeeping for batched group decode (pure, tested)"
```

---

### Task 5: Cache tile/slice helpers (array-level tests, no model)

**Files:**
- Modify: `src/smelt/rollout.py`
- Test: `tests/test_rollout_batched.py`

- [ ] **Step 1: Write the failing tests** (append to `tests/test_rollout_batched.py`):

```python
def _filled_cache(B, H, T, D, layers=2):
    from mlx_lm.models.cache import KVCache

    caches, per_layer = [], []
    for _ in range(layers):
        c = KVCache()
        k = mx.random.normal((B, H, T, D))
        v = mx.random.normal((B, H, T, D))
        c.update_and_fetch(k, v)
        caches.append(c)
        per_layer.append((k, v))
    return caches, per_layer


def test_tile_cache_replicates_rows_and_offset():
    from smelt.rollout import tile_cache

    caches, per_layer = _filled_cache(B=1, H=2, T=5, D=4)
    tiled = tile_cache(caches, group=3)
    for t, (k, v) in zip(tiled, per_layer):
        assert t.offset == 5
        for r in range(3):
            assert mx.allclose(t.keys[r : r + 1, :, :5, :], k).item()
            assert mx.allclose(t.values[r : r + 1, :, :5, :], v).item()


def test_slice_cache_extracts_row_at_true_length():
    from smelt.rollout import slice_cache, tile_cache

    caches, per_layer = _filled_cache(B=1, H=2, T=6, D=4)
    tiled = tile_cache(caches, group=2)
    # rows diverge: write junk into row 1's tail to prove slicing drops it
    for t in tiled:
        t.keys[1:2, :, 4:, :] = mx.zeros_like(t.keys[1:2, :, 4:, :])
    row1 = slice_cache(tiled, row=1, length=4)
    for s, (k, _) in zip(row1, per_layer):
        assert s.offset == 4 and s.keys.shape[0] == 1
        assert mx.allclose(s.keys[..., :4, :], k[..., :4, :]).item()
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_rollout_batched.py -k cache -q`
Expected: FAIL — `cannot import name 'tile_cache'`.

- [ ] **Step 3: Implement** in `src/smelt/rollout.py` (module gains a top-level `import mlx.core as mx` — everything else in the repo imports mlx lazily inside functions to keep import cheap; follow that convention instead if ruff or import-time cost objects: both helpers can import mx locally):

```python
def tile_cache(cache: list, group: int) -> list:
    """Tile a B=1 prefilled per-layer cache to B=group (one shared prompt prefill,
    G divergent continuations). Allocates the G copies; KV for 1.7B at ~700 tokens
    is ~80MB/row, so G=4 costs ~a quarter GB — inside the envelope."""
    from mlx_lm.models.cache import KVCache

    out = []
    for c in cache:
        k, v = c.state  # getter slices to offset
        t = KVCache()
        t.state = (mx.repeat(k, group, axis=0), mx.repeat(v, group, axis=0))
        out.append(t)
    return out


def slice_cache(cache: list, row: int, length: int) -> list:
    """Extract one row's cache truncated to its true length (drops pad garbage
    beyond L_i = prompt_len + n_i - 1; see M3 design notes)."""
    from mlx_lm.models.cache import KVCache

    out = []
    for c in cache:
        s = KVCache()
        s.state = (c.keys[row : row + 1, :, :length, :], c.values[row : row + 1, :, :length, :])
        out.append(s)
    return out
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_rollout_batched.py -q`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add src/smelt/rollout.py tests/test_rollout_batched.py
git commit -m "feat(m3): KV cache tile/slice helpers over KVCache.state"
```

---

### Task 6: Batched sampling helper

**Files:**
- Modify: `src/smelt/rollout.py`
- Test: `tests/test_rollout_batched.py`

- [ ] **Step 1: Failing test** (append):

```python
def test_sample_batch_greedy_picks_argmax_and_logprob():
    from mlx_lm.sample_utils import make_sampler

    from smelt.rollout import sample_batch

    logits = mx.array([[0.0, 2.0, 1.0], [3.0, 0.0, 0.0]])
    toks, lps = sample_batch(logits, make_sampler(temp=0.0))
    assert toks.tolist() == [1, 0]
    expect = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    assert mx.allclose(lps, mx.take_along_axis(expect, toks[:, None], axis=-1).squeeze(-1)).item()
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_rollout_batched.py -k sample -q`
Expected: FAIL — import error.

- [ ] **Step 3: Implement**

```python
def sample_batch(logits, sampler):
    """[G, V] logits -> (sampled tokens [G], their logprobs [G]). Same log-softmax
    convention as mlx-lm's generate_step, so gen-time old-logprobs stay comparable."""
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    toks = sampler(logp)
    lps = mx.take_along_axis(logp, toks[:, None], axis=-1).squeeze(-1)
    return toks, lps
```

- [ ] **Step 4: Run** `uv run pytest tests/test_rollout_batched.py -q` — Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add src/smelt/rollout.py tests/test_rollout_batched.py
git commit -m "feat(m3): batched sampling helper (tokens + gen-time logprobs)"
```

---

### Task 7: Batched group rollout — lockstep turn 1, parallel env boundary, sequential continuation

The core task. Read the design notes first; the equivalence tests are the referee.

**Files:**
- Modify: `src/smelt/rollout.py`
- Test: `tests/test_rollout_batched.py`

- [ ] **Step 1: Failing single-turn equivalence test** (append; slow):

```python
TOK_ID = "mlx-community/Qwen3-0.6B-4bit"


class ScriptEnv:
    """Deterministic two-turn env (no sandbox nondeterminism)."""

    def reset(self, seed: int) -> str:
        self.turn = 0
        return "Say the word apple."

    def step(self, action: str):
        self.turn += 1
        if self.turn == 1:
            return "Now say banana.", 0.25, False
        return "", 1.0, True


@pytest.mark.slow
def test_batched_single_turn_matches_sequential_greedy():
    from mlx_lm import load

    from smelt.rollout import RolloutEngine

    model, tokenizer = load(TOK_ID)
    engine = RolloutEngine(model, tokenizer, max_tokens=24, temperature=0.0)
    seq = engine.rollout_episode_group(ScriptEnv(), seed=5, group_size=3, max_turns=1)
    bat = engine.rollout_episode_group_batched(
        [ScriptEnv() for _ in range(3)], seed=5, max_turns=1
    )
    assert [t.tokens for t in bat.trajectories] == [t.tokens for t in seq.trajectories]
    assert [t.turn_rewards for t in bat.trajectories] == [t.turn_rewards for t in seq.trajectories]
    assert [t.action_mask for t in bat.trajectories] == [t.action_mask for t in seq.trajectories]
```

Flakiness policy: greedy argmax could in principle flip on a near-tie because batched matmul reductions reorder floats. If this test is ever red with a one-token divergence deep in a completion, first verify per-token logprob deltas are ~1e-3; only then relax the assertion to (rewards equal + masks equal + mean |Δlogprob| < 1e-3) and say so in the commit. Do not relax preemptively.

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_rollout_batched.py -k batched_single -q`
Expected: FAIL — `RolloutEngine` has no `rollout_episode_group_batched`.

- [ ] **Step 3: Implement.** Module-level helper:

```python
def _parallel_steps(envs, actions):
    """env.step for every row concurrently (CPU sandboxes; GPU is idle here).
    _safe_step preserves the per-trajectory failure contract."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=len(envs)) as ex:
        return list(ex.map(lambda ea: _safe_step(ea[0], ea[1]), zip(envs, actions)))
```

Methods on `RolloutEngine`:

```python
    def _decode_turn_batched(self, rows, cache, feed) -> None:
        """Lockstep-decode one turn for all rows from aligned positions. feed: [G, 1].
        Rows whose turn is over keep feeding pad; their tail is garbage beyond
        true_len and is dropped at slice time (design notes)."""
        eos_ids = self._eos_ids()
        pad = self.tokenizer.eos_token_id
        for _ in range(self.max_tokens):
            logits = self.model(feed, cache=cache)[:, -1, :]
            toks, lps = sample_batch(logits, self.sampler)
            mx.eval(toks, lps)
            tl, ll = toks.tolist(), lps.tolist()
            nxt = []
            for r, row in enumerate(rows):
                row.absorb(tl[r], ll[r], eos_ids, self.max_tokens)
                # feed the sample next iter only while the turn is still open;
                # the last sample of a finished turn is never fed
                nxt.append(pad if row.turn_over else tl[r])
            if all(r.turn_over for r in rows):
                return
            feed = mx.array(nxt)[:, None]

    def rollout_episode_group_batched(self, envs, seed: int, max_turns: int = 1) -> GroupRollout:
        """G episodes of one seed: turn 1 decodes in lockstep on a tiled cache, the
        turn boundary scores all rows' sandboxes in parallel, and surviving rows
        continue sequentially (M2 path) on their sliced cache row. envs: one
        instance per row (stateful envs); reset(seed) must agree across rows."""
        from mlx_lm.models.cache import make_prompt_cache

        t_dec = t_env = 0.0
        prompts = [e.reset(seed) for e in envs]
        assert all(p == prompts[0] for p in prompts), "Env.reset(seed) must be deterministic"
        ids = self.encode(prompts[0])
        base = make_prompt_cache(self.model)
        t0 = time.perf_counter()
        if len(ids) > 1:
            mx.eval(self.model(mx.array(ids[:-1])[None], cache=base))
        cache = tile_cache(base, len(envs))
        rows = [_Row(prompt_len=len(ids)) for _ in envs]
        self._decode_turn_batched(rows, cache, mx.array([ids[-1]] * len(envs))[:, None])
        t_dec += time.perf_counter() - t0
        # slice BEFORE commit/absorb_obs mutate gen_toks (true_len reads it)
        lengths = [row.true_len for row in rows]
        t0 = time.perf_counter()
        actions = [self.tokenizer.decode(r.gen_toks, skip_special_tokens=True) for r in rows]
        results = _parallel_steps(envs, actions)
        t_env += time.perf_counter() - t0
        for row, action, (obs, rew, done) in zip(rows, actions, results):
            row.commit_turn(0, action, rew, done or not row.gen_toks)
            row.pending_obs = obs
        if max_turns > 1:
            for r_idx, row in enumerate(rows):
                if row.done:
                    continue
                d, e = self._continue_rows(envs[r_idx], row, cache, r_idx, lengths[r_idx], max_turns)
                t_dec += d
                t_env += e
        return GroupRollout(prompts[0], ids, [r.to_trajectory() for r in rows], t_dec, t_env)

    def _continue_rows(self, env, row, cache, r_idx, length, max_turns):
        """Turns 2+ for one row: slice its cache at true_len, then run the M2-style
        sequential loop. Turn-2 feed mirrors M2: [last_sample] + glue + obs frag."""
        from mlx_lm.generate import stream_generate

        eos_ids = self._eos_ids()
        dec = env_t = 0.0
        row_cache = slice_cache(cache, r_idx, length)
        obs = row.pending_obs
        feed_head = [row.last_sample]
        for turn in range(1, max_turns):
            glue = [] if row.hit_eos_last else [self.tokenizer.eos_token_id]
            frag = glue + observation_ids(self.tokenizer, obs)
            row.absorb_obs(frag, next_turn=turn)
            feed = feed_head + frag
            gen_toks, gen_lps, parts = [], [], []
            t0 = time.perf_counter()
            for r in stream_generate(
                self.model,
                self.tokenizer,
                prompt=feed,
                max_tokens=self.max_tokens,
                sampler=self.sampler,
                prompt_cache=row_cache,
            ):
                gen_toks.append(r.token)
                gen_lps.append(float(r.logprobs[r.token]))
                parts.append(r.text)
            dec += time.perf_counter() - t0
            if not gen_toks:  # degenerate; end honestly (M2 contract)
                break
            for t, lp in zip(gen_toks, gen_lps):
                row.absorb(t, lp, eos_ids, self.max_tokens)
            action = "".join(parts)
            t0 = time.perf_counter()
            obs, rew, done = _safe_step(env, action)
            env_t += time.perf_counter() - t0
            row.commit_turn(turn, action, rew, done)
            feed_head = [row.last_sample]
            if done or turn == max_turns - 1:
                break
        return dec, env_t
```

Semantics guardrails while implementing:
- The single-turn `texts` join: sequential `_episode` builds `action` from `r.text` parts; the batched path decodes `gen_toks` with `skip_special_tokens=True`. Both strip specials; if the equivalence test's `turn_rewards` pass but a future env keys on exact whitespace, reconcile then (`Trajectory.text` is display/env-facing, not trained on).
- `done or not row.gen_toks`: a row that sampled nothing ends its episode honestly (M2's degenerate-break equivalent).
- The `mx.eval(toks, lps)` inside the decode loop is the per-iteration sync point (same role as stream_generate's internal eval); without it the lazy graph grows unboundedly across iterations.

- [ ] **Step 4: Run the single-turn equivalence test**

Run: `uv run pytest tests/test_rollout_batched.py -k batched_single -q`
Expected: PASS, token-exact.

- [ ] **Step 5: Run the full fast suite** (`_Row` gained fields; Task 4's tests must still pass)

Run: `uv run pytest -m "not slow" -q`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add src/smelt/rollout.py tests/test_rollout_batched.py
git commit -m "feat(m3): batched group rollout — lockstep turn-1 decode, parallel env stepping"
```

---

### Task 8: Multi-turn equivalence (cache slicing proven end-to-end)

**Files:**
- Test: `tests/test_rollout_batched.py`

- [ ] **Step 1: Failing test** (append):

```python
@pytest.mark.slow
def test_batched_multi_turn_matches_sequential_greedy():
    from mlx_lm import load

    from smelt.rollout import RolloutEngine

    model, tokenizer = load(TOK_ID)
    engine = RolloutEngine(model, tokenizer, max_tokens=24, temperature=0.0)
    seq = engine.rollout_episode_group(ScriptEnv(), seed=7, group_size=2, max_turns=3)
    bat = engine.rollout_episode_group_batched(
        [ScriptEnv() for _ in range(2)], seed=7, max_turns=3
    )
    for a, b in zip(seq.trajectories, bat.trajectories):
        assert a.tokens == b.tokens
        assert a.action_mask == b.action_mask
        assert a.turn_ids == b.turn_ids
        assert a.turn_rewards == b.turn_rewards
```

- [ ] **Step 2: Run it**

Run: `uv run pytest tests/test_rollout_batched.py -k multi_turn -q`
Expected: PASS. This only passes if slice positions and the glue/feed convention are exactly right — a one-position cache error produces immediate garbage in turn 2. Debug against the design notes, not by fudging assertions.

- [ ] **Step 3: Run both rollout test files + fast suite**

Run: `uv run pytest tests/test_rollout_batched.py tests/test_rollout_multiturn.py -q && uv run pytest -m "not slow" -q`
Expected: all green.

- [ ] **Step 4: Commit**

```bash
git add tests/test_rollout_batched.py
git commit -m "test(m3): multi-turn batched/sequential greedy equivalence (cache slicing e2e)"
```

---

### Task 9: Wire into train(): per-slot envs, config toggle, smoke gate

**Files:**
- Modify: `src/smelt/trainer.py`, `src/smelt/cli.py`
- Test: `tests/test_grpo_math.py` (config default); smoke is the integration gate

- [ ] **Step 1: Failing fast test** (append to `tests/test_grpo_math.py`):

```python
def test_batched_rollouts_default_on():
    from smelt.trainer import TrainConfig

    assert TrainConfig().batched_rollouts is True
```

- [ ] **Step 2: Implement.** `TrainConfig` gains `batched_rollouts: bool = True` (after `grad_microbatch`). In `train()` replace the single `env = get_env(...)` with:

```python
    envs = [
        get_env(cfg.task, split="train", n_examples=cfg.n_examples, seed=cfg.seed)
        for _ in range(cfg.group if cfg.batched_rollouts else 1)
    ]
    env = envs[0]
```

and inside `run_step`:

```python
            if cfg.batched_rollouts:
                groups = [
                    engine.rollout_episode_group_batched(envs[:group_size], s, cfg.max_turns)
                    for s in ep_seeds
                ]
            else:
                groups = [
                    engine.rollout_episode_group(env, s, group_size, cfg.max_turns)
                    for s in ep_seeds
                ]
```

(The OOM shrink already halves `group_size`; `envs[:group_size]` tracks it. Env construction happens once at startup — G MBPP loads ≈ seconds. FnEnv tasks build their example list G times at startup; acceptable, they're in-memory transforms.)

In `cli.py` `_add_train_flags`:

```python
    p.add_argument(
        "--no-batched-rollouts",
        dest="batched_rollouts",
        action="store_false",
        help="fall back to the sequential (pre-M3) rollout path",
    )
```

and `batched_rollouts=args.batched_rollouts,` in `_cfg_from`.

- [ ] **Step 3: Run fast suite**

Run: `uv run pytest -m "not slow" -q`
Expected: all pass.

- [ ] **Step 4: Smoke — the integration gate (GPU; only when no training run is live)**

Run: `uv run smelt smoke`
Expected: `SMOKE PASS` — slope > 0, peak < 6GB, < 5 min. Smoke uses group=4, so the batched path is exercised for real. Note the wall and tokens/s vs the last pre-M3 smoke in the commit message (honest number, whatever it is).

- [ ] **Step 5: Commit**

```bash
git add src/smelt/trainer.py src/smelt/cli.py tests/test_grpo_math.py
git commit -m "feat(m3): batched rollouts in train() (per-slot envs, --no-batched-rollouts escape)"
```

---

### Task 10: Before/after engine benchmark → benchmarks/README.md

**Files:**
- Create: `benchmarks/async_engine_bench.py`
- Modify: `benchmarks/README.md`

- [ ] **Step 1: Write the script** (complete file):

```python
"""Sequential vs batched rollout engine: same prompt, greedy decode, tokens/s.

Usage: uv run python benchmarks/async_engine_bench.py [qwen3-0.6b qwen3-1.7b ...]
Honest numbers: both engines measured in one process (warm weights), a throwaway
warmup group first, wall includes prefill; ScriptEnv keeps env.step ~0 so this
isolates decode throughput.
"""

import json
import sys
import time

from mlx_lm import load

from smelt.rollout import RolloutEngine
from smelt.trainer import MODELS


class ScriptEnv:
    def reset(self, seed):
        return "Write a Python function that reverses a string, then explain it."

    def step(self, action):
        return "", 1.0, True


def bench(model_key: str, groups: tuple[int, ...] = (2, 4, 8), max_tokens: int = 128):
    model, tok = load(MODELS[model_key])
    engine = RolloutEngine(model, tok, max_tokens=max_tokens, temperature=0.0)
    engine.rollout_episode_group(ScriptEnv(), seed=0, group_size=2, max_turns=1)  # warmup
    rows = []
    for g in groups:
        t0 = time.perf_counter()
        seq = engine.rollout_episode_group(ScriptEnv(), seed=1, group_size=g, max_turns=1)
        t_seq = time.perf_counter() - t0
        n_seq = sum(len(t.tokens) for t in seq.trajectories)
        t0 = time.perf_counter()
        bat = engine.rollout_episode_group_batched(
            [ScriptEnv() for _ in range(g)], seed=1, max_turns=1
        )
        t_bat = time.perf_counter() - t0
        n_bat = sum(len(t.tokens) for t in bat.trajectories)
        rows.append(
            {
                "model": model_key,
                "group": g,
                "seq_tok_s": round(n_seq / t_seq, 1),
                "batched_tok_s": round(n_bat / t_bat, 1),
                "speedup": round((n_bat / t_bat) / (n_seq / t_seq), 2),
            }
        )
    return rows


if __name__ == "__main__":
    out = []
    for key in sys.argv[1:] or ["qwen3-0.6b", "qwen3-1.7b"]:
        out += bench(key)
    print(json.dumps(out, indent=2))
```

- [ ] **Step 2: Run it (GPU-idle window only)**

Run: `uv run python benchmarks/async_engine_bench.py qwen3-0.6b qwen3-1.7b`
Expected: JSON rows. Hypothesis to check, not to assert: speedup ≥ ~1.5× at G=4 (memory-bandwidth amortization argument). **Whatever the number is, it goes in the README as measured.** If speedup < 1.2× at G=4 on 1.7B, flag it prominently — the Task 9 batched default becomes questionable and the honest move is to document and consider defaulting off.

- [ ] **Step 3: Record in `benchmarks/README.md`:** new "M3 async engine" section — the JSON as a markdown table, the reproduction command, and (once a post-M3 training run exists) a step-time before/after against `repair-overnight`'s logged `step_s` at matched config, configs stated explicitly.

- [ ] **Step 4: Commit**

```bash
git add benchmarks/async_engine_bench.py benchmarks/README.md
git commit -m "bench(m3): sequential vs batched engine tokens/s (measured, reproducible)"
```

---

### Task 11: Zero-copy probe (measured evidence for the report)

**Files:**
- Create: `benchmarks/zero_copy_probe.py`

- [ ] **Step 1: Write the script** (complete file):

```python
"""Measured evidence for the zero-copy shared-weights claim.

One 4-bit weight buffer serves three roles: rollout policy (base + LoRA live),
trainer base (frozen), GRPO reference (base + LoRA scale 0). This probe records
memory at each phase, then loads a literal second model copy — the counterfactual
a two-engine (separate rollout/learner) design pays on every GPU stack.

Usage: uv run python benchmarks/zero_copy_probe.py [qwen3-1.7b]
"""

import json
import sys

import mlx.core as mx
from mlx.utils import tree_flatten

from smelt.trainer import MODELS, TrainConfig, adapter_disabled, load_model, sequence_logprobs

GB = 1024**3


def snap(tag: str, phases: list) -> None:
    phases.append(
        {
            "tag": tag,
            "active_gb": round(mx.get_active_memory() / GB, 3),
            "peak_gb": round(mx.get_peak_memory() / GB, 3),
        }
    )


def main(model_key: str = "qwen3-1.7b") -> None:
    phases = []
    model, _tok = load_model(TrainConfig(model=model_key))
    mx.eval(model.parameters())
    trainable = sum(v.nbytes for _, v in tree_flatten(model.trainable_parameters()))
    total = sum(v.nbytes for _, v in tree_flatten(model.parameters()))
    snap("base+lora_loaded", phases)

    x = mx.random.randint(0, 1000, (2, 256))
    mx.eval(sequence_logprobs(model, x))
    snap("policy_forward", phases)

    with adapter_disabled(model):
        ref = sequence_logprobs(model, x)
        mx.eval(ref)  # must eval inside: scales are baked into the graph at build time
    snap("reference_forward", phases)  # claim: no weight-sized growth vs policy_forward

    from mlx_lm import load as hf_load

    second, _ = hf_load(MODELS[model_key])
    mx.eval(second.parameters())
    snap("second_copy_loaded", phases)  # counterfactual: what a two-engine design pays

    print(
        json.dumps(
            {
                "model": model_key,
                "frozen_weights_gb": round((total - trainable) / GB, 3),
                "lora_trainable_mb": round(trainable / 1024**2, 2),
                "phases": phases,
                "counterfactual_delta_gb": round(
                    phases[-1]["active_gb"] - phases[-2]["active_gb"], 3
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main(*sys.argv[1:2])
```

- [ ] **Step 2: Run (GPU-idle window only)**

Run: `uv run python benchmarks/zero_copy_probe.py qwen3-1.7b` then `... qwen3-0.6b`
Expected: `counterfactual_delta_gb ≈ frozen_weights_gb` (the money number — sharing saves one full weight copy per additional consumer) and `reference_forward` shows no weight-sized jump over `policy_forward`. If the numbers do NOT show this, either the claim or the probe is wrong — investigate before writing the report, and publish whatever is true.

- [ ] **Step 3: Commit**

```bash
git add benchmarks/zero_copy_probe.py
git commit -m "bench(m3): zero-copy probe — phase memory + second-copy counterfactual"
```

---

### Task 12: The technical report

**Files:**
- Create: `docs/reports/2026-08-zero-copy-shared-weights.md` (mkdir `docs/reports/`)

- [ ] **Step 1: Write the report** with these sections and this content (every number from Task 10/11 output, `benchmarks/README.md` history, or `runs/repair-overnight/log.jsonl` — no invented figures anywhere):

1. **Abstract** — one paragraph: on unified memory the rollout policy, trainer base, and GRPO reference share ONE 4-bit weight buffer; measured: N GB frozen weights, M MB LoRA, second-copy counterfactual +N GB; consequence: multi-turn agentic GRPO on 1.7B trains overnight under the measured peak (from repair-overnight's log) on a consumer laptop.
2. **The weight-sync tax on CUDA** — 3–4 cited paragraphs: verl's HybridFlow resharding between learner and vLLM rollout workers (https://verl.readthedocs.io/en/latest/start/agentic_rl.html), prime-rl's separate inference/training engines (https://github.com/PrimeIntellect-ai/prime-rl), AgentRL's weight broadcast (https://github.com/THUDM/AgentRL). Point: separate memory spaces make policy-weight sync a first-class engineering problem.
3. **How unified memory dissolves it** — the one-buffer/three-consumers diagram (adapt from the design spec), the `adapter_disabled` reference trick with the actual code excerpt from `trainer.py` (zero extra weight bytes), QLoRA layout (frozen 4-bit + fp16 LoRA).
4. **Measurements** — probe phase tables for 0.6B and 1.7B; `counterfactual_delta_gb` vs `frozen_weights_gb`; repair-overnight production peak/step stats from its JSONL; the Task 10 engine bench table for the throughput picture.
5. **What this does NOT claim** — no multi-node story (M6 future); LoRA-only (full-FT optimizer state would dwarf this win); quantized-frozen-base only; single GPU means decode and grad never truly run concurrently ("async" = batched decode + parallel env I/O); memory readings are post-`mx.eval` (MLX laziness caveat).
6. **Reproduction** — the exact commands (probe ×2 models, engine bench), machine line (M4 Pro 24GB, macOS version, `mlx`/`mlx-lm` versions from `uv pip list`).

- [ ] **Step 2: Verify every number** against its source (probe JSON, run JSONL, bench JSON). No number without a one-hop source.

- [ ] **Step 3: Commit**

```bash
git add docs/reports/2026-08-zero-copy-shared-weights.md
git commit -m "docs(m3): zero-copy shared-weights technical report (measured, honest)"
```

---

### Task 13: Status + docs closeout

**Files:**
- Modify: `CLAUDE.md` (Status), `README.md` (feature line + report link), `benchmarks/README.md` (only if a number landed outside Tasks 10–11)

- [ ] **Step 1:** CLAUDE.md status entry following the M0–M2 pattern: date, "**M3 landed.**", one sentence each for batched turn-1 decode + sequential continuation (position alignment is the why), parallel env sandboxes (preexec_fn removal), the measured G=4 1.7B speedup, report link, gates (test count, smoke slope/peak). Update "Next:" to M4.
- [ ] **Step 2:** README: async-engine bullet with the measured speedup; link the report.
- [ ] **Step 3:** Run `/graphify` (repo convention after significant additions).
- [ ] **Step 4: Commit**

```bash
git add CLAUDE.md README.md benchmarks/README.md
git commit -m "docs(m3): status + README closeout"
```

---

## Self-review (done at plan time)

- **Spec coverage:** spec M3 = "async rollout engine; zero-copy shared-weights architecture formalized → technical report." Engine: Tasks 1–10. Report: Tasks 11–12. Closeout: Task 13. "Async" is delivered as batched decode + parallel env I/O with the single-GPU reasoning recorded in-plan (Why this scope) and in-report (§5) — a deliberate, honest narrowing.
- **Type consistency:** `_Row` (Task 4) already carries every field Task 7 reads (`last_sample`, `hit_eos_last`, `pending_obs`, `true_len`); `tile_cache`/`slice_cache` signatures match between Tasks 5 and 7; `rollout_episode_group_batched(envs, seed, max_turns)` is identical across Tasks 7, 8, 9, 10; `GroupRollout(prompt, prompt_tokens, trajectories, decode_s, env_s)` positional use in Task 7 matches Task 1's field order.
- **Placeholder scan:** clean — every code step is complete code; the report task specifies content per section with sources, drafted at execution time from measured numbers.
- **Riskiest assumption:** greedy token-exact equivalence across batched vs single-row forwards (Tasks 7–8). The fallback policy is written into Task 7 Step 1: relax only on evidence, never preemptively.
- **Memory:** tiling adds ~(G−1) × per-row KV (~80MB/row at 1.7B/700 tokens) during rollouts — well inside the envelope; grad-side memory (the real 14.5GB scare from M2 tuning) is untouched by this plan.
- **Sequencing:** Tasks 1–6 are CPU-only (safe any time); 7–12 need the GPU idle. Matches the "no GPU work while training runs" constraint.
