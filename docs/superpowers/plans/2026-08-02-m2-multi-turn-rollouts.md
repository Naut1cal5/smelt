# M2 — Multi-Turn Tool Rollouts Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** True multi-turn environment rollouts — observation-token masking, per-turn credit assignment — replacing the M1 `as_examples` single-turn bridge, proven on a new multi-turn MBPP code-repair env.

**Architecture:** The rollout engine runs whole episodes token-in-token-out (never re-rendering chat history): generate an action, `env.step` it, inject the observation as a templated token fragment into the same growing sequence/KV cache, repeat. Each `Trajectory` carries a per-token `action_mask` (1 = model-sampled, trained; 0 = env-injected, masked) and per-turn rewards; token advantages are group-normalized **return-to-go** of the token's turn (reduces exactly to standard GRPO broadcast when rewards are terminal-only). Every task — including v0.1 reward-fn tasks (format/gsm8k) — trains through one episode path: reward-fn tasks are wrapped as single-turn envs (`FnEnv`), and `as_examples` is deleted.

**Tech Stack:** Python 3.11 / mlx + mlx-lm (pinned) / pytest / ruff / uv. No new dependencies.

**Session constraints (2026-08-02):**
- Do not start building until the `code-overnight` training run has finished — no smoke, no model loads, no GPU work while it trains. All tasks below execute after it completes.
- Commit locally per task. **Never push.** No co-author trailers in commit messages (repo convention).
- Commit prefix: `feat(m2):` / `fix(m2):` / `docs(m2):`.
- Models come from `~/.cache/huggingface` (0.6b + 1.7b already cached). MBPP is cached at `~/.cache/smelt/mbpp/`.

---

## File structure

| File | Change | Responsibility after M2 |
|---|---|---|
| `src/smelt/trainer.py` | modify | `token_advantages` (new, replaces `group_advantages`), `grpo_loss` takes `[B,T]` advantages, `pad_batch` builds mask/old-logprob/advantage rows from `Trajectory` fields (replaces `completion_mask`), train loop consumes envs via `get_env` + `TrainConfig.max_turns` |
| `src/smelt/rollout.py` | modify | `Trajectory` gains `action_mask`/`turn_ids`/`turn_rewards`; `observation_ids` template probe; `rollout_episode` + `rollout_episode_group` (replace `rollout_group`); `_safe_step` (replaces `_safe_reward`) |
| `src/smelt/envs/__init__.py` | modify | `Env` protocol (unchanged), `FnEnv` wrapper, `make_env` registry += `code-repair`, `get_env` unified factory, **delete `as_examples`** |
| `src/smelt/envs/code.py` | modify | `CodeEnv` (unchanged) + `CodeRepairEnv` (multi-turn repair loop, redacted failure feedback) |
| `src/smelt/rewards/code_exec.py` | modify | `_run_one` returns `(passed, detail)`; new public `run_tests`; `make_code_reward` reuses it (contract unchanged) |
| `src/smelt/rewards/__init__.py` | modify | `get_task` serves only `format`/`gsm8k` example factories; env names route callers to `smelt.envs.get_env` (breaks the M1 rewards→envs import cycle) |
| `src/smelt/cli.py` | modify | `--max-turns` on train + eval; eval keeps the M1 episode-seed formula; help text mentions `code-repair` |
| `tests/test_grpo_math.py` | modify | goldens for `token_advantages`, 2-D `grpo_loss`, new `pad_batch` (drop `group_advantages`/`completion_mask` tests) |
| `tests/test_rollout_multiturn.py` | create | `observation_ids` template round-trip (tokenizer-only); `rollout_episode` integration on 0.6b (marked `slow`) |
| `tests/test_code_repair.py` | create | `CodeRepairEnv` unit + adversarial (redaction, error-leak) tests |
| `tests/test_envs.py` | modify | `FnEnv`/`get_env` tests replace `as_examples` tests |
| `README.md`, `CLAUDE.md` | modify | M2 usage + status |

Design ceilings, named honestly (ponytail comments in code where they live):
- Per-turn credit uses the group's **episode-return** mean/std as baseline for every turn's return-to-go. Unbiased (action-independent baseline) but not turn-indexed; upgrade to turn-indexed baselines only if a dense-reward env shows early/late-turn imbalance.
- `sequence_logprobs` still materializes full-vocab logits. Multi-turn sequences are longer (~2.2k tokens at 3 repair turns); headroom comes from the existing `grad_microbatch` knob (4 → 2 halves logits memory). Chunk the lm_head only if a flagship multi-turn run OOMs at `grad_microbatch=1` (existing ponytail note in code).
- Code-repair feedback shows the first failing test with `==`-RHS redacted (in both the test line and the traceback), so the obvious hack — hardcoding shown expected values — is starved. Residual ceiling: an input-keyed lookup built over turns; documented, not defended.

---

### Task 1: Per-turn credit assignment (`token_advantages`)

**Files:**
- Modify: `src/smelt/trainer.py` (replace `group_advantages`, lines 10–14)
- Test: `tests/test_grpo_math.py`

- [ ] **Step 1: Write the failing tests**

Replace the `group_advantages` tests in `tests/test_grpo_math.py` with (keep the file's existing imports style — plain `mx`/pytest):

```python
from smelt.trainer import token_advantages


def _stats(returns):
    m = sum(returns) / len(returns)
    return m, (sum((r - m) ** 2 for r in returns) / len(returns)) ** 0.5


def test_terminal_only_reward_reduces_to_broadcast():
    # group of 2 episodes, terminal-only rewards 1.0 and 0.0
    mean, std = _stats([1.0, 0.0])
    adv_hi = token_advantages([0.0, 1.0], [0, 0, 1, 1], mean, std)
    adv_lo = token_advantages([0.0, 0.0], [0, 0, 1, 1], mean, std)
    # every token gets the episode-level group advantage: (R - mean) / (std + eps)
    assert all(a == adv_hi[0] for a in adv_hi)
    assert all(a == adv_lo[0] for a in adv_lo)
    assert adv_hi[0] > 0 > adv_lo[0]
    assert abs(adv_hi[0] - (1.0 - 0.5) / (0.5 + 1e-4)) < 1e-9


def test_return_to_go_credits_turns_with_future_reward_only():
    # dense rewards [0.5, 0.5]: turn-0 tokens see rtg 1.0, turn-1 tokens see rtg 0.5
    mean, std = _stats([1.0, 0.0])
    adv = token_advantages([0.5, 0.5], [0, 1, 1], mean, std)
    assert adv[0] == (1.0 - 0.5) / (0.5 + 1e-4)
    assert adv[1] == adv[2] == (0.5 - 0.5) / (0.5 + 1e-4)


def test_single_turn_matches_v01_formula():
    mean, std = _stats([0.2, 0.8])
    adv = token_advantages([0.2], [0, 0, 0], mean, std)
    assert all(abs(a - (0.2 - 0.5) / (0.3 + 1e-4)) < 1e-9 for a in adv)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_grpo_math.py -v`
Expected: FAIL — `ImportError: cannot import name 'token_advantages'`

- [ ] **Step 3: Implement**

In `src/smelt/trainer.py`, delete `group_advantages` and add in its place:

```python
def token_advantages(
    turn_rewards: list[float],
    turn_ids: list[int],
    group_mean: float,
    group_std: float,
    eps: float = 1e-4,
) -> list[float]:
    """Per-token advantage: group-normalized return-to-go of the token's turn.

    group_mean/std are over the group's episode returns. Terminal-only rewards make
    every turn's return-to-go equal the episode return, so this reduces exactly to
    the v0.1 GRPO broadcast. # ponytail: episode-level baseline for every turn;
    turn-indexed baselines only if a dense-reward env shows early/late imbalance.
    """
    rtg, acc = [0.0] * len(turn_rewards), 0.0
    for t in range(len(turn_rewards) - 1, -1, -1):
        acc += turn_rewards[t]
        rtg[t] = acc
    return [(rtg[t] - group_mean) / (group_std + eps) for t in turn_ids]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_grpo_math.py -k "broadcast or return_to_go or single_turn" -v`
Expected: PASS. (Other tests in the file that referenced `group_advantages` were removed in Step 1; `pad_batch`/`grpo_loss` goldens are updated in Tasks 2–3 and may fail until then — scope runs with `-k` meanwhile.)

- [ ] **Step 5: Commit**

```bash
git add tests/test_grpo_math.py src/smelt/trainer.py
git commit -m "feat(m2): per-turn credit assignment via group-normalized return-to-go"
```

---

### Task 2: `grpo_loss` takes per-token advantages

**Files:**
- Modify: `src/smelt/trainer.py:25-34` (`grpo_loss`)
- Test: `tests/test_grpo_math.py`

- [ ] **Step 1: Update the existing `grpo_loss` golden test**

The current golden passes `advantages` as `[B]`. Change it to pass `[B, T]` (broadcast rows) and add an interleaved case. In `tests/test_grpo_math.py`:

```python
import mlx.core as mx

from smelt.trainer import grpo_loss


def test_grpo_loss_golden_2d():
    # 1 sequence, 3 target positions, hand-computed
    new_lp = mx.array([[-1.0, -1.0, -1.0]])
    old_lp = mx.array([[-1.0, -2.0, -1.0]])
    ref_lp = mx.array([[-1.0, -1.5, -1.0]])
    adv = mx.array([[2.0, 2.0, 2.0]])  # constant row == v0.1 broadcast semantics
    mask = mx.array([[1.0, 1.0, 0.0]])
    loss, kl = grpo_loss(new_lp, old_lp, ref_lp, adv, mask, clip_eps=0.2, kl_beta=0.0)
    # pos0: ratio=1, pg=-2. pos1: ratio=e, clipped at 1.2 -> pg=-2.4. mean over mask=2
    assert abs(loss.item() - (-2.0 + -2.4) / 2) < 1e-5
    assert abs(kl.item()) < 1e-6


def test_grpo_loss_per_token_advantages_differ_across_positions():
    new_lp = mx.array([[-1.0, -1.0]])
    old_lp = mx.array([[-1.0, -1.0]])
    ref_lp = mx.array([[-1.0, -1.0]])
    mask = mx.array([[1.0, 1.0]])
    loss_a, _ = grpo_loss(new_lp, old_lp, ref_lp, mx.array([[1.0, 0.0]]), mask, 0.2, 0.0)
    loss_b, _ = grpo_loss(new_lp, old_lp, ref_lp, mx.array([[0.0, 1.0]]), mask, 0.2, 0.0)
    loss_c, _ = grpo_loss(new_lp, old_lp, ref_lp, mx.array([[0.5, 0.5]]), mask, 0.2, 0.0)
    assert abs(loss_a.item() - loss_b.item()) < 1e-6  # symmetric positions
    assert abs((loss_a.item() + loss_b.item()) / 2 - loss_c.item()) < 1e-6
```

(If the file's existing golden already covers ratio/clip math with different numbers, adapt those numbers rather than duplicating — the shape change is the point; keep hand-computed expectations.)

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_grpo_math.py -k grpo_loss -v`
Expected: FAIL — broadcasting error from `advantages[:, None]` applied to a 2-D array.

- [ ] **Step 3: Implement**

In `grpo_loss`, change:

```python
    adv = advantages[:, None]
```

to:

```python
    adv = advantages  # [B, T] per-token (constant rows reproduce v0.1 broadcast)
```

and update the docstring line to `logp/mask/advantages: [B, T]; per-token advantages`.

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_grpo_math.py -k grpo_loss -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_grpo_math.py src/smelt/trainer.py
git commit -m "feat(m2): grpo_loss takes per-token [B,T] advantages"
```

---

### Task 3: Multi-turn `Trajectory` + mask-aware `pad_batch`

**Files:**
- Modify: `src/smelt/rollout.py:8-14` (`Trajectory`)
- Modify: `src/smelt/trainer.py` (delete `completion_mask`; rewrite `pad_batch`)
- Test: `tests/test_grpo_math.py`

- [ ] **Step 1: New `Trajectory` schema**

In `src/smelt/rollout.py` replace the `Trajectory` dataclass:

```python
@dataclass
class Trajectory:
    tokens: list[int]  # completion-side tokens: sampled actions + injected obs fragments
    logprobs: list[float]  # gen-time logprob per sampled token; 0.0 at obs positions
    action_mask: list[int]  # 1 = model-sampled (trained), 0 = env-injected (masked)
    turn_ids: list[int]  # turn index per token (obs tokens take the following turn's id)
    turn_rewards: list[float]  # one reward per completed turn
    text: str  # decoded action texts, "\n"-joined (specials stripped)

    @property
    def reward(self) -> float:  # episode return; keeps v0.1 call sites (eval, logging)
        return sum(self.turn_rewards)
```

(`rollout_group` still constructs the old shape — it is deleted in Task 5; until then the slow-path is broken but nothing imports it at module scope, and the unit suite stays green.)

- [ ] **Step 2: Write the failing `pad_batch` tests**

In `tests/test_grpo_math.py`, replace any `completion_mask`/old `pad_batch` tests with:

```python
from smelt.rollout import Trajectory
from smelt.trainer import pad_batch


def _traj(tokens, mask, lps, turn_ids, turn_rewards):
    return Trajectory(tokens, lps, mask, turn_ids, turn_rewards, "")


def test_pad_batch_masks_obs_and_pad_positions():
    # prompt [7, 8]; traj A: action(2 toks) obs(1 tok) action(1 tok); traj B: action(1 tok)
    a = _traj([10, 11, 90, 12], [1, 1, 0, 1], [-0.1, -0.2, 0.0, -0.3], [0, 0, 1, 1], [0.5, 0.5])
    b = _traj([20], [1], [-0.5], [0], [1.0])
    adv = [[1.0, 1.0, 1.0, 0.0], [2.0]]
    tokens, old, mask, advm = pad_batch([7, 8], [a, b], pad_id=0, advantages=adv)
    assert tokens.shape == (2, 6) and tokens.tolist()[0] == [7, 8, 10, 11, 90, 12]
    assert tokens.tolist()[1] == [7, 8, 20, 0, 0, 0]
    # width-1 = 5 target positions; completion token j sits at target position pl-1+j = 1+j
    assert mask.tolist()[0] == [0.0, 1.0, 1.0, 0.0, 1.0]  # obs position masked
    assert mask.tolist()[1] == [0.0, 1.0, 0.0, 0.0, 0.0]  # pad positions masked
    assert old.tolist()[0] == [0.0, -0.1, -0.2, 0.0, -0.3]
    assert advm.tolist()[0] == [0.0, 1.0, 1.0, 1.0, 0.0]
    assert advm.tolist()[1] == [0.0, 2.0, 0.0, 0.0, 0.0]
```

- [ ] **Step 3: Run to verify failure**

Run: `uv run pytest tests/test_grpo_math.py -k pad_batch -v`
Expected: FAIL — old `pad_batch` has no `advantages` parameter / old `Trajectory` signature mismatch.

- [ ] **Step 4: Implement**

In `src/smelt/trainer.py`: delete `completion_mask` entirely and rewrite `pad_batch`:

```python
def pad_batch(prompt_tokens: list[int], trajs, pad_id: int, advantages: list[list[float]]):
    """Pad a group slice to a [B, W] token batch; per-target-position old-logprob, train
    mask, and advantage rows come from each trajectory's own action_mask/turn structure.
    Completion token j (seq index pl+j) is predicted at target position pl-1+j."""
    seqs = [prompt_tokens + t.tokens for t in trajs]
    width = max(len(s) for s in seqs)
    tokens = mx.array([s + [pad_id] * (width - len(s)) for s in seqs])
    pl = len(prompt_tokens)
    old_rows, mask_rows, adv_rows = [], [], []
    for t, adv in zip(trajs, advantages):
        old = [0.0] * (width - 1)
        m = [0.0] * (width - 1)
        a = [0.0] * (width - 1)
        for j, (am, lp, ad) in enumerate(zip(t.action_mask, t.logprobs, adv)):
            old[pl - 1 + j] = lp
            m[pl - 1 + j] = float(am)
            a[pl - 1 + j] = ad
        old_rows.append(old)
        mask_rows.append(m)
        adv_rows.append(a)
    return tokens, mx.array(old_rows), mx.array(mask_rows), mx.array(adv_rows)
```

`train_step` still calls the old signatures until Task 6 — it is only imported, never executed, by the unit suite, so tests stay green as long as the module compiles. If ruff flags the now-unused `completion_mask` import anywhere, remove it.

- [ ] **Step 5: Run the math suite**

Run: `uv run pytest tests/test_grpo_math.py -v && uv run ruff check src tests`
Expected: PASS / clean.

- [ ] **Step 6: Commit**

```bash
git add tests/test_grpo_math.py src/smelt/trainer.py src/smelt/rollout.py
git commit -m "feat(m2): multi-turn Trajectory schema + mask-aware pad_batch"
```

---

### Task 4: Observation-token template fragments (`observation_ids`)

**Files:**
- Modify: `src/smelt/rollout.py`
- Test: `tests/test_rollout_multiturn.py` (create)

- [ ] **Step 1: Write the failing tests** (tokenizer-only — no weights, CPU)

Create `tests/test_rollout_multiturn.py`:

```python
"""Multi-turn rollout mechanics. Tokenizer tests are CPU-only (HF cache, no weights);
model tests are marked slow."""

import re

import pytest
from transformers import AutoTokenizer

from smelt.rollout import observation_ids

TOK_ID = "mlx-community/Qwen3-0.6B-4bit"


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(TOK_ID)


def _tmpl(tok, msgs, gen):
    try:
        return tok.apply_chat_template(msgs, add_generation_prompt=gen, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, add_generation_prompt=gen)


def _norm(tok, ids):
    # Qwen3 templates may re-insert or strip empty think blocks on re-render; the
    # incremental stream is authoritative, so compare with think noise removed.
    return re.sub(r"<think>\s*</think>\s*", "", tok.decode(ids))


def test_fragment_contains_obs_and_no_marker(tok):
    frag = observation_ids(tok, "tool output: 5")
    text = tok.decode(frag)
    assert "tool output: 5" in text
    assert "␟" not in text  # probe marker never leaks


def test_incremental_stream_matches_full_render(tok):
    convo = [{"role": "user", "content": "add 2 and 3"}]
    prompt = _tmpl(tok, convo, gen=True)
    action = "I will use the tool."
    action_ids = tok.encode(action, add_special_tokens=False) + [tok.eos_token_id]
    incremental = prompt + action_ids + observation_ids(tok, "tool output: 5")
    full = _tmpl(
        tok,
        convo
        + [
            {"role": "assistant", "content": action},
            {"role": "user", "content": "tool output: 5"},
        ],
        gen=True,
    )
    assert _norm(tok, incremental) == _norm(tok, full)
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_rollout_multiturn.py -v`
Expected: FAIL — `ImportError: cannot import name 'observation_ids'`

- [ ] **Step 3: Implement**

In `src/smelt/rollout.py` (module level, after `GroupRollout`):

```python
def observation_ids(tokenizer, obs: str) -> list[int]:
    """Tokens that inject `obs` as a user message after a closed assistant turn and open
    the next assistant turn — derived by diffing two chat-template renders, so history is
    never re-rendered (token-in token-out). The fragment starts right AFTER the eos that
    closed the assistant turn."""
    marker = "␟"  # symbol-for-unit-separator: stable, never in real templates
    convo = [
        {"role": "user", "content": marker},
        {"role": "assistant", "content": marker},
    ]
    try:
        bare = tokenizer.apply_chat_template(
            convo, add_generation_prompt=False, enable_thinking=False
        )
        full = tokenizer.apply_chat_template(
            convo + [{"role": "user", "content": obs}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:  # tokenizer without a thinking switch
        bare = tokenizer.apply_chat_template(convo, add_generation_prompt=False)
        full = tokenizer.apply_chat_template(
            convo + [{"role": "user", "content": obs}], add_generation_prompt=True
        )
    eos = tokenizer.eos_token_id
    cut = max(i for i, t in enumerate(bare) if t == eos)  # eos closing the assistant turn
    if full[: cut + 1] != bare[: cut + 1]:
        raise ValueError("chat template is not append-only; cannot build obs fragments")
    return full[cut + 1 :]
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_rollout_multiturn.py -v`
Expected: PASS (2 tests). Nothing downloads — the HF cache already has this model on this machine.

- [ ] **Step 5: Commit**

```bash
git add tests/test_rollout_multiturn.py src/smelt/rollout.py
git commit -m "feat(m2): observation-token fragments via chat-template diff probe"
```

---

### Task 5: `rollout_episode` + `rollout_episode_group`

**Files:**
- Modify: `src/smelt/rollout.py` (`RolloutEngine`; delete `rollout_group` and `_safe_reward`)
- Modify: `pyproject.toml` (register `slow` marker)
- Test: `tests/test_rollout_multiturn.py`

- [ ] **Step 1: Register the `slow` marker**

In `pyproject.toml` under `[tool.pytest.ini_options]` add:

```toml
markers = ["slow: loads a model / generates tokens"]
```

- [ ] **Step 2: Write the failing integration tests**

Append to `tests/test_rollout_multiturn.py`:

```python
class EchoEnv:
    """Two-turn scripted env: rewards 0.25 then 1.0; obs injected between turns."""

    def reset(self, seed: int) -> str:
        self.turn = 0
        return "Say the word apple."

    def step(self, action: str):
        self.turn += 1
        if self.turn == 1:
            return "Now say banana.", 0.25, False
        return "", 1.0, True


@pytest.mark.slow
def test_rollout_episode_two_turns():
    from mlx_lm import load

    from smelt.rollout import RolloutEngine

    model, tokenizer = load(TOK_ID)
    engine = RolloutEngine(model, tokenizer, max_tokens=32, temperature=0.0)
    traj = engine.rollout_episode(EchoEnv(), seed=0, max_turns=3)
    assert traj.turn_rewards == [0.25, 1.0]
    assert traj.reward == 1.25
    n = len(traj.tokens)
    assert len(traj.logprobs) == len(traj.action_mask) == len(traj.turn_ids) == n
    assert 0 in traj.action_mask and 1 in traj.action_mask
    obs_text = tokenizer.decode([t for t, m in zip(traj.tokens, traj.action_mask) if m == 0])
    assert "Now say banana." in obs_text  # obs injected, masked
    assert all(b >= a for a, b in zip(traj.turn_ids, traj.turn_ids[1:]))  # nondecreasing
    assert all(lp == 0.0 for lp, m in zip(traj.logprobs, traj.action_mask) if m == 0)


@pytest.mark.slow
def test_rollout_episode_group_shares_prompt_and_seed():
    from mlx_lm import load

    from smelt.rollout import RolloutEngine

    model, tokenizer = load(TOK_ID)
    engine = RolloutEngine(model, tokenizer, max_tokens=16, temperature=1.0)
    group = engine.rollout_episode_group(EchoEnv(), seed=3, group_size=2, max_turns=2)
    assert len(group.trajectories) == 2
    assert group.prompt == "Say the word apple."
    assert all(len(t.turn_rewards) >= 1 for t in group.trajectories)
```

- [ ] **Step 3: Run to verify failure**

Run: `uv run pytest tests/test_rollout_multiturn.py -m slow -v`
Expected: FAIL — `RolloutEngine` has no attribute `rollout_episode`

- [ ] **Step 4: Implement**

In `src/smelt/rollout.py`, delete `_safe_reward` and `rollout_group`; add to `RolloutEngine`:

```python
    def _eos_ids(self) -> set[int]:
        ids = getattr(self.tokenizer, "eos_token_ids", None)
        return set(ids) if ids else {self.tokenizer.eos_token_id}

    def rollout_episode(self, env, seed: int, max_turns: int = 1) -> Trajectory:
        """One full episode, token-in token-out: the model only ever sees tokens it
        generated plus injected obs fragments — history is never re-rendered."""
        from mlx_lm.models.cache import make_prompt_cache

        ids = self.encode(env.reset(seed))
        return self._episode(env, ids, make_prompt_cache(self.model), max_turns)

    def _episode(self, env, feed: list[int], cache, max_turns: int) -> Trajectory:
        from mlx_lm.generate import stream_generate

        eos_ids = self._eos_ids()
        toks: list[int] = []
        lps: list[float] = []
        amask: list[int] = []
        tids: list[int] = []
        rewards: list[float] = []
        texts: list[str] = []
        for turn in range(max_turns):
            gen_toks, gen_lps, parts = [], [], []
            for r in stream_generate(
                self.model,
                self.tokenizer,
                prompt=feed,
                max_tokens=self.max_tokens,
                sampler=self.sampler,
                prompt_cache=cache,
            ):
                gen_toks.append(r.token)
                gen_lps.append(float(r.logprobs[r.token]))
                parts.append(r.text)
            if not gen_toks:  # degenerate; nothing sampled — end the episode honestly
                break
            action = "".join(parts)
            toks += gen_toks
            lps += gen_lps
            amask += [1] * len(gen_toks)
            tids += [turn] * len(gen_toks)
            texts.append(action)
            obs, rew, done = _safe_step(env, action)
            rewards.append(rew)
            if done or turn == max_turns - 1:
                break
            # stream_generate never fed the last sampled token through the model, so it
            # leads the next prefill; a manual eos closes truncated turns (mask 0).
            glue = [] if gen_toks[-1] in eos_ids else [self.tokenizer.eos_token_id]
            frag = glue + observation_ids(self.tokenizer, obs)
            toks += frag
            lps += [0.0] * len(frag)
            amask += [0] * len(frag)
            tids += [turn + 1] * len(frag)
            feed = gen_toks[-1:] + frag
        return Trajectory(toks, lps, amask, tids, rewards, "\n".join(texts))

    def rollout_episode_group(
        self, env, seed: int, group_size: int, max_turns: int = 1
    ) -> GroupRollout:
        """G episodes from the same seed (same problem); the shared prompt prefix is
        prefilled once and the KV cache rewound between episodes (v0.1 trick)."""
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

        prompt = env.reset(seed)
        ids = self.encode(prompt)
        cache = make_prompt_cache(self.model)
        trajectories = []
        for i in range(group_size):
            obs = env.reset(seed)  # re-arm env state for this episode
            assert obs == prompt, "Env.reset(seed) must be deterministic in seed"
            feed = ids if i == 0 else ids[-1:]
            trajectories.append(self._episode(env, feed, cache, max_turns))
            trim_prompt_cache(cache, cache[0].offset - (len(ids) - 1))
        return GroupRollout(prompt, ids, trajectories)
```

And at module level (replacing `_safe_reward`):

```python
def _safe_step(env, action: str):
    """A throwing env/reward fails the turn (reward 0, episode ends, logged), never the
    run — same contract as v0.1 _safe_reward."""
    try:
        return env.step(action)
    except Exception:  # noqa: BLE001 — spec: reward exceptions fail the trajectory only
        print(f"env.step error on action {action[:80]!r}:\n{traceback.format_exc()}")
        return "", 0.0, True
```

- [ ] **Step 5: Run to verify pass**

Run: `uv run pytest tests/test_rollout_multiturn.py -v`
Expected: PASS (4 tests, slow included).

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml tests/test_rollout_multiturn.py src/smelt/rollout.py
git commit -m "feat(m2): multi-turn episode rollouts with observation masking"
```

---

### Task 6: One env path — `FnEnv`, `get_env`, trainer/eval rewire, delete `as_examples`

**Files:**
- Modify: `src/smelt/envs/__init__.py` (add `FnEnv`, `get_env`; delete `as_examples`)
- Modify: `src/smelt/rewards/__init__.py` (`get_task` = format/gsm8k only)
- Modify: `src/smelt/trainer.py` (`TrainConfig.max_turns`, train loop on envs, `train_step` advantage plumbing)
- Modify: `src/smelt/cli.py` (`run_eval` on episodes, `--max-turns` flags)
- Test: `tests/test_envs.py`

- [ ] **Step 1: Write the failing env tests**

In `tests/test_envs.py`, delete the `as_examples` tests and add:

```python
from smelt.envs import FnEnv, get_env


def test_fnenv_wraps_examples_single_turn():
    examples = [("p0", lambda p, c: 0.25), ("p1", lambda p, c: 1.0)]
    env = FnEnv(examples)
    prompt = env.reset(seed=7)
    assert prompt in ("p0", "p1")
    assert env.reset(seed=7) == prompt  # deterministic in seed
    obs, reward, done = env.step("anything")
    assert done and obs == "" and reward in (0.25, 1.0)


def test_get_env_routes_reward_fn_tasks_and_envs():
    env = get_env("format", n_examples=4, seed=0)
    assert isinstance(env, FnEnv)
    code = get_env("code", split="test")
    assert type(code).__name__ == "CodeEnv"


def test_get_env_unknown_name():
    import pytest

    with pytest.raises(ValueError):
        get_env("nope")
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_envs.py -v`
Expected: FAIL — `ImportError: cannot import name 'FnEnv'`

- [ ] **Step 3: Implement the envs side**

In `src/smelt/envs/__init__.py`: delete `as_examples` (and the now-unused `Example` import) and add:

```python
import random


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


def get_env(name: str, *, split: str = "train", n_examples: int = 512, seed: int = 0):
    """One factory for every task: reward-fn tasks wrap as single-turn envs; env names
    route to make_env. n_examples/seed only apply to reward-fn tasks."""
    if name in ("format", "gsm8k"):
        from smelt.rewards import get_task

        return FnEnv(get_task(name)(n_examples, seed=seed))
    return make_env(name, split=split)
```

Update the module docstring (M2 landed; the bridge is gone). In `src/smelt/rewards/__init__.py`, shrink `get_task`:

```python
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
```

- [ ] **Step 4: Run env tests**

Run: `uv run pytest tests/test_envs.py tests/test_format.py tests/test_gsm8k.py -v`
Expected: PASS.

- [ ] **Step 5: Rewire the trainer**

In `src/smelt/trainer.py`:

1. `TrainConfig`: add field `max_turns: int = 1` (after `max_tokens`).
2. `train_step` — replace the advantage computation and `pad_batch` call:

```python
    for g in groups:
        returns = [t.reward for t in g.trajectories]
        gmean = sum(returns) / len(returns)
        gstd = (sum((r - gmean) ** 2 for r in returns) / len(returns)) ** 0.5
        advs = [
            token_advantages(t.turn_rewards, t.turn_ids, gmean, gstd)
            for t in g.trajectories
        ]
        for s in range(0, len(g.trajectories), cfg.grad_microbatch):
            trajs = g.trajectories[s : s + cfg.grad_microbatch]
            tokens, old_lp, mask, adv = pad_batch(
                g.prompt_tokens, trajs, pad_id, advs[s : s + cfg.grad_microbatch]
            )
            with adapter_disabled(model):
                ref_lp = sequence_logprobs(model, tokens)
                mx.eval(ref_lp)
            (loss, kl), grads = loss_and_grad(model, tokens, old_lp, ref_lp, adv, mask)
```

(the rest of the microbatch loop is unchanged; `make_loss_fn` needs no change — `adv` is now a matrix).
3. `train()` — replace the examples/data lines:

```python
    from smelt.envs import get_env

    env = get_env(cfg.task, split="train", n_examples=cfg.n_examples, seed=cfg.seed)
```

and inside the step loop replace batch selection + rollout:

```python
        ep_seeds = [rng.randrange(1 << 31) for _ in range(cfg.batch)]

        def run_step(ep_seeds=ep_seeds):
            groups = [
                engine.rollout_episode_group(env, s, group_size, cfg.max_turns)
                for s in ep_seeds
            ]
            metrics = train_step(model, optimizer, loss_and_grad, groups, cfg, pad_id)
            return groups, metrics
```

(delete the old `examples = get_task(...)` line, the `batch = [...]` line, and the `get_task` import). 4. Add turns to logging — in the metrics block:

```python
        turns = [len(t.turn_rewards) for g in groups for t in g.trajectories]
        logger.log(
            step,
            reward_mean=mean,
            reward_std=std,
            **metrics,
            turns_mean=sum(turns) / len(turns),
            tokens_per_s=gen_tokens / step_s,
            step_s=step_s,
            peak_gb=memory.peak_gb(),
            group=group_size,
        )
```

- [ ] **Step 6: Rewire eval + CLI flags**

In `src/smelt/cli.py`:

1. `_add_train_flags`: add `p.add_argument("--max-turns", type=int, default=1)`; `_cfg_from`: pass `max_turns=args.max_turns`. Update the `--reward` help to `format | gsm8k | code | code-repair | hub:<env-id>`.
2. eval parser: add `e.add_argument("--max-turns", type=int, default=1)`; update `--env` help to `code | code-repair | hub:<env-id>`.
3. `run_eval` — replace the `as_examples` import/block:

```python
    from smelt.envs import get_env

    env = get_env(args.env, split="test")
    rewards, turns = [], []
    for i in range(args.episodes):
        # same episode-seed formula as the M1 as_examples bridge, so evals stay
        # comparable across the M2 boundary (baseline vs adapter, pre vs post M2)
        traj = engine.rollout_episode(
            env, seed=args.seed * 100003 + i, max_turns=args.max_turns
        )
        rewards.append(traj.reward)
        turns.append(len(traj.turn_rewards))
        print(f"episode {i + 1}/{args.episodes}  reward={traj.reward:.3f}")
```

and add `"turns_mean": sum(turns) / max(len(turns), 1)` to the summary JSON.

- [ ] **Step 7: Full non-slow suite + lint + dead-reference sweep**

Run: `grep -rn "as_examples\|rollout_group\|group_advantages\|completion_mask" src tests` — expect zero hits (fix any).
Run: `uv run pytest -m "not slow" -q && uv run ruff check src tests && uv run ruff format --check src tests`
Expected: PASS / clean. `tests/test_hub.py` must pass unmodified (hub envs are single-turn `Env`s; only their entry point changed).

- [ ] **Step 8: Commit**

```bash
git add src/smelt tests
git commit -m "feat(m2): single episode path for all tasks; as_examples bridge removed"
```

---

### Task 7: Failure details from the sandbox (`run_tests`)

**Files:**
- Modify: `src/smelt/rewards/code_exec.py`
- Test: `tests/test_code_exec.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_code_exec.py`:

```python
from smelt.rewards.code_exec import run_tests


def test_run_tests_reports_pass_and_detail():
    code = "def add(a, b):\n    return a + b\n"
    results = run_tests(code, ["assert add(1, 2) == 3", "assert add(1, 2) == 4"])
    assert results[0] == (True, "")
    ok, detail = results[1]
    assert not ok and "AssertionError" in detail


def test_run_tests_timeout_detail():
    code = "def loop():\n    while True:\n        pass\n"
    results = run_tests(code, ["loop()"], timeout_s=1.0)
    ok, detail = results[0]
    assert not ok and "timeout" in detail
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_code_exec.py -v`
Expected: FAIL — `ImportError: cannot import name 'run_tests'`

- [ ] **Step 3: Implement**

In `src/smelt/rewards/code_exec.py`, change `_run_one` to return `(bool, str)` and add `run_tests`; `make_code_reward` reuses it (reward contract unchanged):

```python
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
```

- [ ] **Step 4: Run the sandbox suite**

Run: `uv run pytest tests/test_code_exec.py tests/test_code_env.py -v`
Expected: PASS — including all pre-existing adversarial cases (marker discipline, `os._exit`, timeout), whose reward-level contract is unchanged.

- [ ] **Step 5: Commit**

```bash
git add tests/test_code_exec.py src/smelt/rewards/code_exec.py
git commit -m "feat(m2): sandbox run_tests exposes per-test pass/detail"
```

---

### Task 8: `CodeRepairEnv` — multi-turn MBPP repair with redacted feedback

**Files:**
- Modify: `src/smelt/envs/code.py`
- Modify: `src/smelt/envs/__init__.py` (`make_env` registry)
- Test: `tests/test_code_repair.py` (create)

- [ ] **Step 1: Write the failing tests**

Create `tests/test_code_repair.py`:

```python
"""CodeRepairEnv: multi-turn repair loop. Uses a 1-problem fixture file, no network."""

import json

import pytest

from smelt.envs import make_env
from smelt.envs.code import CodeRepairEnv, _redact

PROBLEM = {
    "task_id": 700,
    "text": "Write a function add(a, b) returning the sum.",
    "test_list": [
        "assert add(1, 2) == 3",
        "assert add(2, 2) == 4",
        "assert add(-1, 1) == 0",
    ],
    "test_setup_code": "",
}


@pytest.fixture
def env(tmp_path):
    p = tmp_path / "mbpp.jsonl"
    p.write_text(json.dumps(PROBLEM) + "\n")
    return CodeRepairEnv(split="train", path=p)


def _fenced(code: str) -> str:
    return f"```python\n{code}\n```"


def test_redact_hides_expected_values():
    assert _redact("assert add(1, 2) == 3") == "assert add(1, 2) == <expected output hidden>"
    two = "x = 1\nassert f(x) == [1, 2]"
    assert "<expected output hidden>" in _redact(two) and "[1, 2]" not in _redact(two)


def test_full_pass_ends_episode_with_final_fraction(env):
    env.reset(seed=0)
    obs, reward, done = env.step(_fenced("def add(a, b):\n    return a + b"))
    assert done and reward == 1.0 and obs == ""


def test_repair_loop_rewards_improvement_deltas(env):
    env.reset(seed=0)
    obs, r1, done = env.step(_fenced("def add(a, b):\n    return a - b + 4"))  # only 2+2 passes
    assert not done and abs(r1 - 1 / 3) < 1e-9
    assert "failed" in obs.lower() and "```python" in obs
    obs2, r2, done2 = env.step(_fenced("def add(a, b):\n    return a + b"))
    assert done2 and abs(r2 - 2 / 3) < 1e-9  # delta to 3/3; episode return telescopes to 1.0


def test_feedback_never_leaks_expected_values(env):
    env.reset(seed=0)
    obs, _, done = env.step(_fenced("def add(a, b):\n    return 99"))
    assert not done
    # neither the redacted test line nor the traceback tail may contain an RHS literal
    for literal in ("== 3", "== 4", "== 0"):
        assert literal not in obs


def test_registry_knows_code_repair():
    env = make_env("code-repair", split="test")
    assert type(env).__name__ == "CodeRepairEnv"
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_code_repair.py -v`
Expected: FAIL — `ImportError: cannot import name 'CodeRepairEnv'`

- [ ] **Step 3: Implement**

In `src/smelt/envs/code.py` add `re` to the imports and, below `CodeEnv`:

```python
FEEDBACK = (
    "Your solution failed. First failing test:\n{test}\nError:\n{error}\n\n"
    "Fix the function and reply with the corrected ```python code block."
)


def _redact(text: str) -> str:
    """Hide expected values (the RHS of ==) per line — in test lines AND tracebacks,
    which quote the failing assert's source line."""
    return re.sub(r"==.*$", "== <expected output hidden>", text, flags=re.MULTILINE)


class CodeRepairEnv:
    """Multi-turn MBPP repair: propose -> run tests -> see first (redacted) failure ->
    fix. Per-turn reward = pass-fraction delta, so the episode return telescopes to the
    final pass fraction — same scale as single-turn CodeEnv, comparable in evals.
    # ponytail: redaction starves value-hardcoding; an input-keyed lookup built across
    # turns is the residual hack ceiling (documented, not defended)."""

    def __init__(self, split: str = "train", timeout_s: float = 5.0, path: Path | None = None):
        self.problems = _dataset(split, path)
        self.timeout_s = timeout_s

    def reset(self, seed: int) -> str:
        p = self.problems[random.Random(seed).randrange(len(self.problems))]
        setup = p.get("test_setup_code") or ""
        self._tests = [f"{setup}\n{t}" if setup else t for t in p["test_list"]]
        self._prev = 0.0
        return PROMPT.format(text=p["text"], example_test=p["test_list"][0])

    def step(self, action: str) -> tuple[str, float, bool]:
        results = run_tests(extract_code(action), self._tests, self.timeout_s)
        frac = sum(ok for ok, _ in results) / len(results)
        reward, self._prev = frac - self._prev, frac
        if frac == 1.0:
            return "", reward, True
        idx = next(i for i, (ok, _) in enumerate(results) if not ok)
        detail = _redact(results[idx][1][-400:])
        return FEEDBACK.format(test=_redact(self._tests[idx]), error=detail), reward, False
```

Update the file's import from code_exec to `from smelt.rewards.code_exec import extract_code, make_code_reward, run_tests`. In `src/smelt/envs/__init__.py`, extend `make_env`:

```python
    if name == "code-repair":
        from smelt.envs.code import CodeRepairEnv

        return CodeRepairEnv(split=split)
```

and update the `ValueError` to `available: code, code-repair, hub:<env-id>`.

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_code_repair.py tests/test_code_env.py tests/test_envs.py -v`
Expected: PASS. The leak test is the important one — it exercises the traceback-quotes-source-line channel end to end through the real sandbox.

- [ ] **Step 5: Commit**

```bash
git add tests/test_code_repair.py src/smelt/envs/code.py src/smelt/envs/__init__.py
git commit -m "feat(m2): CodeRepairEnv — multi-turn MBPP repair with redacted feedback"
```

---

### Task 9: Gates — full suite, smoke, multi-turn sanity run (GPU; only after code-overnight finishes)

**Files:** none new — verification only.

- [ ] **Step 1: Full test suite including slow**

Run: `uv run pytest -q`
Expected: PASS (all files, `slow` included).

- [ ] **Step 2: Lint/format**

Run: `uv run ruff check src tests && uv run ruff format --check src tests`
Expected: clean.

- [ ] **Step 3: Smoke stays green (single-turn regression through the env path)**

Run: `uv run smelt smoke`
Expected: `SMOKE PASS` (slope > 0, peak < 6GB, < 5 min). This is the M2 regression gate: the format task now flows FnEnv → rollout_episode(max_turns=1) → token_advantages and must behave like v0.1.

- [ ] **Step 4: Multi-turn sanity train (0.6b, 5 steps)**

Run: `uv run smelt train --reward code-repair --model qwen3-0.6b --steps 5 --max-turns 3 --max-tokens 384 --run-name m2-repair-sanity`
Then inspect: `uv run python -c "import json, pathlib; [print({k: round(json.loads(l)[k], 3) for k in ('reward_mean', 'reward_std', 'turns_mean', 'peak_gb', 'step_s')}) for l in pathlib.Path('runs/m2-repair-sanity/log.jsonl').read_text().splitlines()]"`
Expected: completes without OOM; `turns_mean` present (>1 on steps where first tries fail — a 1.0 with high `reward_mean` is legitimate); peak_gb < 8. If a later 1.7B/4B multi-turn run approaches the 16GB budget, set `grad_microbatch: 2` before reaching for lm_head chunking (see design ceilings).

- [ ] **Step 5: Commit anything the gates forced** (only if fixes were needed)

```bash
git add -A && git commit -m "fix(m2): gate fixes from smoke + multi-turn sanity"
```

---

### Task 10: Docs — README, CLAUDE.md status

**Files:**
- Modify: `README.md`
- Modify: `CLAUDE.md`

- [ ] **Step 1: README**

Add an "M2 — multi-turn rollouts" section mirroring the M1 section's tone: the episode loop (generate → step → inject obs → repeat, one growing sequence/KV cache), observation masking + per-turn return-to-go in two sentences, usage examples `smelt train --reward code-repair --max-turns 3 --max-tokens 512` and `smelt eval --env code-repair --max-turns 3`, and the design ceilings (episode-level baseline; redaction's residual hack ceiling). Honest numbers only — nothing unmeasured.

- [ ] **Step 2: CLAUDE.md status**

Append one Status entry (same style as M1's): date, "M2 landed" with the two mechanisms and the sanity numbers, plus updated "Next:" line (M3 async rollout engine + zero-copy technical report per the design spec). Keep the code-training `--max-tokens 512` note; add that repair runs want `--max-turns 3`.

- [ ] **Step 3: Commit**

```bash
git add README.md CLAUDE.md
git commit -m "docs(m2): multi-turn rollouts — usage, mechanics, honest limits"
```

- [ ] **Step 4: Refresh the knowledge graph**

Run `/graphify` (per CLAUDE.md convention after significant additions).

---

## Self-review (done at plan-writing time)

- **Spec coverage:** observation-token masking (Tasks 3–5), per-turn credit assignment (Task 1, wired in Task 6), bridge replacement (Task 6), multi-turn proof env (Tasks 7–8), regression + memory honesty (Task 9), docs (Task 10). The "first trained specialist writeup" half of the M2 milestone rides on the code-overnight experiment recorded in `benchmarks/README.md` (separate work item this session).
- **Placeholder scan:** every code step carries full code; no TBDs. Task 2 Step 1 and Task 10 describe adaptations of existing prose/tests in words where the exact incumbent text is on disk — the acceptance commands pin the outcome.
- **Type consistency:** `Trajectory(tokens, logprobs, action_mask, turn_ids, turn_rewards, text)` construction sites (Task 3 test fixture, Task 5 `_episode`) match; `pad_batch(prompt_tokens, trajs, pad_id, advantages)` matches between Task 3 tests and Task 6 `train_step`; `token_advantages(turn_rewards, turn_ids, group_mean, group_std)` matches Tasks 1/6; `run_tests(code, tests, timeout_s)` matches Tasks 7/8; `get_env(name, *, split, n_examples, seed)` matches Task 6 definition and call sites (eval passes only `split`).
- **Judgment calls recorded:** eval episode-seed formula preserved for cross-milestone comparability; `Trajectory.reward` kept as a property so v0.1 call sites survive; `group_advantages`/`completion_mask`/`rollout_group`/`as_examples` deleted rather than deprecated (no external consumers).
