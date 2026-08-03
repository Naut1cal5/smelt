# smelt

**Environment-in-the-loop RL post-training for MLX / Apple Silicon.**
smelt runs GRPO reinforcement learning against verifiable rewards and pluggable task
environments to specialize small local models (0.6B–4B) on a consumer MacBook, overnight,
in ≤16GB of unified memory. The trained artifact is a LoRA adapter. No CUDA, no Docker,
no cloud — `uv sync` and a Mac is the entire stack.

This README documents **v0.1 (milestones M0+M1) — what is implemented and measured today**.
The design spec with the full roadmap is at
[docs/superpowers/specs/2026-08-02-forge-mlx-design.md](docs/superpowers/specs/2026-08-02-forge-mlx-design.md).

## Why this exists

- [mlx-lm-lora](https://github.com/Goekdeniz-Guelmez/mlx-lm-lora) brings RL algorithms to MLX,
  but its RL is dataset-in/single-turn/static-reward — no environments, no held-out eval loop.
- Every production agentic-RL trainer (verl, prime-rl, AgentRL) is CUDA/vLLM-only.
- Apple has not merged even single-turn GRPO into mlx-lm.

The niche smelt fills: RL post-training that treats **unified memory as an architectural
advantage** rather than a constraint to work around.

## The core claim: three models, one weight buffer

A GRPO trainer needs three copies of the policy in play per step:

1. the **rollout policy** that samples completions,
2. the **trainable policy** that gets gradients,
3. the frozen **reference policy** for the KL penalty.

On CUDA clusters these are separate processes with separate weight shards and an
engineering-heavy resharding path between learner and rollout workers. On Apple Silicon,
smelt holds **one 4-bit quantized base** (frozen) plus fp16 LoRA deltas, and derives all
three roles from it:

- rollout policy = base + LoRA (live weights, sampled with mlx-lm)
- trainable policy = the same modules; gradients flow only into LoRA params
- reference policy = the same weights with every `LoRALinear.scale` set to `0.0`
  (a context manager toggles scales for the reference forward pass — a *free* reference
  model, zero extra memory, exact by construction)

Rollout generation, the training forward/backward, and the reference forward all read the
same buffer in unified memory. There is no weight synchronization step anywhere in the
codebase — it cannot drift, because there is nothing to synchronize.

## What one GRPO step does (exactly)

```
sample B prompts ──► for each: generate G completions (shared prefix KV cache)
        │                         │  gen-time logprobs of each sampled token
        ▼                         ▼
   reward fn per completion ──► group-normalize: A_i = (r_i − mean_g) / (std_g + 1e-4)
        │
        ▼
   for each microbatch of sequences:
       ref_logp  = forward with LoRA scale 0          (no grad)
       new_logp  = forward with LoRA live             (grad)
       ratio ρ_t = exp(new_logp_t − old_logp_t)       (old = gen-time logprobs)
       L = Σ_t mask_t · [ −min(ρ_t·A, clip(ρ_t, 1−ε, 1+ε)·A) + β·k3_t ] / Σ_t mask_t
       k3_t = exp(ref_t − new_t) − (ref_t − new_t) − 1     (Schulman k3 KL estimator)
        │
        ▼
   accumulate grads across microbatches → mean → clip global norm to 1.0
   → Adam update on LoRA params only → log {reward, KL, tok/s, peak_mem}
```

Implementation notes that matter:

- **Token-mean loss** over completion tokens only. `completion_mask` selects target
  positions `p ∈ [prompt_len−1, seq_len−1)` over `tokens[:, 1:]`; prompt and padding
  contribute nothing. Sequences are padded with `eos` to the batch max.
- **PPO-style clipping** with `clip_eps = 0.2` (default), advantages broadcast per
  sequence. Advantage normalization is **per group** (the G completions of one prompt),
  never across groups.
- **Old logprobs are generation-time logprobs** of the sampled tokens under the model's
  untempered distribution, captured during streaming generation — no separate
  "recompute old policy" forward pass.
- **fp32 log-softmax** in `sequence_logprobs` (logits cast up before `logsumexp`) for a
  numerically stable KL at 4-bit.
- **Microbatched gradient accumulation** (`grad_microbatch = 4` sequences per forward)
  bounds the `[B·G, T, vocab]` logits tensor — the actual memory ceiling at small scale.
- Gradient checkpointing via mlx-lm's tuner utility; optimizer state exists only for
  LoRA params (rank 8, scale 20, last 16 layers by default).

Defaults were tuned empirically on the smoke tier and are recorded in code:
`lr = 1e-5` (≥2e-5 with scale-20 LoRA collapses Qwen3-0.6B — KL explodes, reward → 0),
`kl_beta = 0.04`, grad-norm clip 1.0, and rollout temperature ≥1.2 on easy prompts —
below that, all G completions of a group are near-identical, the group std → 0, and the
advantage signal vanishes.

## Rollout engine: batched group decode (M3)

`RolloutEngine.rollout_episode_group_batched` exploits that all G episodes of a group
share the same initial prompt (same `reset(seed)`):

1. Encode + prefill the prompt **once** at B=1, then tile the KV cache to B=G
   (`tile_cache`, stock `KVCache` — rows stay position-aligned through turn 1).
2. Decode all G episodes of turn 1 **in lockstep** ([G,1] forwards): decode is
   memory-bandwidth-bound on the 4-bit weights, so one batched read serves G rows.
   Measured: aggregate tokens/s ×2.2 at G=4 and ×2.6 at G=8 on 1.7B (×2.29/×2.92 at
   0.6B); `smelt smoke` wall 29 s → 13 s. Token-exact vs sequential under greedy
   (equivalence-tested, single- and multi-turn).
3. At the turn boundary, all G `env.step` sandboxes run **concurrently** in a thread
   pool (pure-CPU subprocesses; rlimits set in-child — no `preexec_fn`, which is not
   fork-safe with threads).
4. Rows that continue (multi-turn) get their cache row sliced out at its true length
   (`slice_cache`) and proceed through the sequential per-row path — observation tokens
   are prefilled, never re-rendered. `--no-batched-rollouts` falls back to the pre-M3
   sequential engine (prefill once, rewind via `trim_prompt_cache` between episodes).

There is deliberately **no decode/grad overlap**: on one GPU both phases contend for the
same silicon, so verl-style generate-ahead buys nothing — the reasoning and the measured
zero-copy shared-weights architecture (one 4-bit buffer = rollout policy + trainer base +
GRPO reference) are in
[docs/reports/2026-08-zero-copy-shared-weights.md](docs/reports/2026-08-zero-copy-shared-weights.md).

Each `Trajectory` records `{tokens, gen-time logprobs, action_mask, turn_ids,
turn_rewards, decoded actions}`. An env or reward that throws fails **that turn**
(reward 0.0, episode ends, traceback logged); it can never kill a run.

## Environments

The `Env` protocol (`src/smelt/envs/`):

```python
class Env(Protocol):
    def reset(self, seed: int) -> str: ...                     # initial observation (the prompt)
    def step(self, action: str) -> tuple[str, float, bool]: ...# (observation, reward, done)
```

The contract that makes this work with GRPO: **`reset(seed)` is deterministic in the
seed** — the same seed replays the same episode, so the G rollouts of a group all start
from the same problem with no env cloning. Since M2, *everything* trains through this
protocol: `get_env(name)` is the one task factory, and v0.1's reward-fn tasks
(`format`, `gsm8k`) wrap as single-turn `FnEnv`s. The M1 `as_examples` bridge is gone.

```bash
uv run smelt train --reward code --model qwen3-1.7b --max-tokens 512     # MBPP env
uv run smelt train --reward code-repair --max-turns 3 --max-tokens 512   # multi-turn (M2)
uv run smelt train --reward hub:<env-id> ...                             # Environments Hub
```

### CodeEnv — sandboxed MBPP code execution

- Data: google-research `mbpp.jsonl` (974 problems), fetched with stdlib urllib, cached at
  `~/.cache/smelt/mbpp/`. **Split convention honored:** `task_id` 601–974 = train (374
  problems), 11–510 = held-out test (500 problems). Training and eval cannot leak.
- Observation: problem statement + the first test case (so the model sees the expected
  function signature) + an instruction to answer in a ` ```python ` block.
- Reward: **fraction of the problem's asserts that pass**, each executed in its own
  sandboxed subprocess (partial credit; `test_setup_code` prepended when present).

### HubEnv — Prime Intellect Environments Hub adapter

Adapts any [verifiers](https://github.com/willccbb/verifiers)-style environment
(2,500+ community envs) into the `Env` protocol. Verified against **verifiers 0.2.1**,
whose actual scoring API is `await rubric.score_rollout(state)` mutating
`state["reward"]`: the adapter builds a plain state dict
`{prompt, completion, answer, info, trajectory}` (completion as chat messages or a raw
string, matching the env's `message_type`) and reads the weighted reward back.
`verifiers` is an **optional extra** (`uv pip install 'smelt[hub]'`), imported lazily
only when a `hub:` task is requested — the core has zero heavyweight dependencies.

### Held-out evaluation

```bash
uv run smelt eval --env code --model qwen3-1.7b --adapter runs/<name> --episodes 50
```

Greedy decode (temperature 0, group size 1) over the **test split**, optional LoRA
adapter loaded over the base, per-episode rewards + JSON summary (pass `--max-turns 3`
for multi-turn envs). Episode *i* uses seed `seed·100003 + i` — the same formula since
M1, so before/after and pre/post-M2 evals stay comparable. This is the specialization
number a training reward curve cannot give you — the motivating lesson from v0.1's
overnight run (below).

## Multi-turn rollouts (M2)

One episode is one growing token sequence: generate an action, `env.step` it, splice the
observation back in as tokens, keep generating — same KV cache throughout, history never
re-rendered ("token-in token-out"). The observation fragment
(`<|im_start|>user\n{obs}<|im_end|>\n<|im_start|>assistant\n…`) is derived from the
tokenizer's own chat template by a marker-anchored probe (`observation_ids`), not
hardcoded ChatML — and a round-trip test pins the incremental stream to the template's
full render.

Two mechanisms make the gradient honest:

- **Observation-token masking.** Every `Trajectory` carries a per-token `action_mask`:
  1 for tokens the model sampled, 0 for env-injected observation tokens (and the manual
  eos that closes a truncated turn). Masked positions contribute nothing to the loss —
  the model is never trained to predict the environment.
- **Per-turn credit assignment.** Each turn gets its own reward from `env.step`; a
  token's advantage is the group-normalized **return-to-go** of its turn (sum of that
  turn's and later rewards). With terminal-only rewards this reduces exactly to the
  standard GRPO episode broadcast — the v0.1 behavior is a special case, and `smelt
  smoke` still gates it.

Honest ceilings: the baseline for every turn is the group's *episode-return* mean/std
(unbiased, but not turn-indexed); multi-turn sequences are longer, so if a flagship run
approaches the memory budget, halve `grad_microbatch` before anything fancier.

### CodeRepairEnv — propose → run tests → fix

The first native multi-turn env (`--reward code-repair`): MBPP problems where a wrong
solution comes back with the **first failing test and its traceback**, expected values
redacted (`== <expected output hidden>` — in the test line *and* the traceback, which
quotes the assert's source). Per-turn reward is the pass-fraction *delta*, so the episode
return telescopes to the final pass fraction — directly comparable to single-turn
`CodeEnv` numbers. Redaction starves the obvious hack (hardcoding shown expected values);
an input-keyed lookup accumulated across turns remains possible and is documented in the
code rather than pretended away.

## Reward layer: verifiable and hack-resistant

Every reward is a pure function `(prompt, completion) -> float ∈ [0, 1]` with unit tests
including **adversarial cases** — the reward-hacking tests are the test suite:

- **`format`** — 4×0.25 partial credit: has `<answer>`, has `</answer>`, exactly one
  non-empty block, ≤10 chars of trailing text. Smoke-tier signal.
- **`gsm8k`** — `0.9·exact_match + 0.1·format`. Gold answers from the raw
  openai/grade-school-math JSONL; numeric normalization strips commas/`$`/`%` and
  canonicalizes `42.0 → 42`. The exact-match answer is the *last* `<answer>` block, so
  prompt-injection of the gold string into earlier text doesn't score.
- **`code` sandbox** (`make_code_reward`) — per-test isolation:
  - solution extracted from the completion's fenced blocks, preferring the last block
    that *defines* something (`def`/`class`) — models love to append a separate
    "example usage" fence, which must not shadow the solution;
  - each assert runs in its own `python -I` subprocess (isolated mode: no cwd on
    `sys.path`, no user site), `env={}`, in a throwaway tempdir;
  - rlimits: 5s CPU, 512MB address space, 64 procs (best-effort on macOS) + a hard wall
    timeout backstop;
  - pass = exit 0 **and** the last stdout line equals a per-run random nonce
    (`FORGE_OK_<16 hex>`). Printing "all tests passed" scores 0 (unknown nonce);
    `os._exit(0)` at import scores 0 (nonce never printed); infinite loops time out.

  Ceiling stated honestly: this is process-level isolation, not a jail — no
  filesystem/network namespace (the upgrade path is a macOS `sandbox-exec` profile).

## Memory envelope

- `mx.set_memory_limit` enforced per run (16GB default, 6GB smoke, 8GB `--polite`);
  per-step peak reported from `mx.get_peak_memory`.
- OOM policy — **never silently degrade**: on a Metal allocation failure, clear the MLX
  cache, halve the rollout group size (floor 2, announced on the console), retry once;
  a second OOM aborts with an actionable sizing hint.
- `--polite` preset for daytime use: 8GB cap, group ≤ 4, batch 1, microbatch 2.

## Reproducibility & logging

- Per-step seeding: `mx.random.seed(seed·100003 + step)`; prompt sampling from
  `random.Random(seed + step)`. Same config + seed ⇒ same run.
- `runs/<name>/config.json` stores the full config + a sha256 config hash;
  `runs/<name>/log.jsonl` is append-only, one JSON object per step:
  `{step, ts, reward_mean, reward_std, loss, kl, tokens_per_s, step_s, peak_gb, group}`.
  No cloud logging of any kind; plots are generated from the JSONL by `benchmarks/plot.py`.
- Checkpoint every 25 steps (LoRA adapter + optimizer state + step counter as
  safetensors/JSON); `--resume runs/<name>` continues a run.

## Measured numbers (M4 Pro, 24GB — reproduced by `benchmarks/`)

| What | Result |
|---|---|
| `smelt smoke` (0.6B, 20 GRPO steps, format reward) | reward slope **+0.0118**, peak **1.65GB**, **~30s** |
| Overnight 1.7B GSM8K, 300 steps, group 8, seed 0 | 3.2h, peak **6.78GB**, ~74 tok/s rollout |
| ...its honest finding | reward 0.705 → 0.727, slope ≈ 0: Qwen3-1.7B already solves ~70% of GSM8K zero-shot — easy static datasets give GRPO nothing to learn. **This is why M1 built environments + held-out eval.** |
| `smelt bench` 4B flagship tier | 18.5 tok/s rollout, peak 3.05GB |
| 0.6B greedy on held-out MBPP (post-M1 baseline) | 0.44 mean reward (small-n sanity, 3 episodes) |

Full protocol and scorecards: [benchmarks/README.md](benchmarks/README.md).

## Hardware envelope

| Tier | Model (4-bit) | Measured RL-step peak | Role |
|---|---|---|---|
| smoke | Qwen3-0.6B | 1.6 GB | CI gate, fast iteration |
| **dev** | **Qwen3-1.7B** | 1.8–6.8 GB | daily development, `--polite` runs |
| **flagship** | **Qwen3-4B** | 3.1 GB bench, <16 GB budget | published overnight benchmarks |
| — | >4B | — | not supported for RL in v0.1 |

Any HF model id also passes through (`--model mlx-community/...`); the tier names are
pinned defaults. Models download to `~/.cache/huggingface`, never into the repo.

## Install & CLI

```bash
uv sync                          # Python 3.11+, deps: mlx ≥0.32, mlx-lm ≥0.31 (that's it)
uv run smelt smoke               # the CI gate: asserts reward slope > 0, peak < 6GB, < 5 min
uv run smelt train --reward gsm8k --model qwen3-1.7b --steps 300 --run-name overnight
uv run smelt train --reward code --model qwen3-1.7b --max-tokens 512 --polite
uv run smelt eval  --env code --model qwen3-1.7b --adapter runs/overnight
uv run smelt bench --model qwen3-4b   # tokens/s, step wall-clock, peak memory — honest
```

Key train flags: `--group` (G completions/prompt, default 4) · `--batch` (prompts/step,
default 2) · `--max-tokens` · `--temperature` · `--lr` · `--kl-beta` · `--seed` ·
`--resume` · `--polite`. Tasks: `format | gsm8k | code | hub:<env-id>`.

## Tests

```bash
uv run pytest -m "not slow"   # 64 tests, seconds, no model loads
uv run pytest                 # +2 slow tests: real 0.6b multi-turn episodes
```

Covered: GRPO math against hand-computed tensors (return-to-go advantages, observation
masking, per-token clipped loss), reward functions incl. the adversarial sandbox cases,
chat-template fragment round-trip, real 2-turn episodes on 0.6b (obs injected + masked),
repair-env feedback redaction (no expected-value leaks, traceback included), MBPP split
hygiene, hub adapter against a verifiers-0.2.1-shaped fake, OOM retry policy, JSONL
round-trip. The sandbox tests execute real subprocesses.

## Honest limitations

- **Per-turn credit uses an episode-level baseline.** Return-to-go per turn, but
  normalized against the group's episode returns — not turn-indexed values. Fine for
  terminal-ish rewards; revisit if a dense-reward env shows early/late-turn imbalance.
- Rollout generation dominates wall-clock (synchronous engine); multi-turn multiplies
  it. Runs are overnight-scale by design. Async rollouts are M3.
- The code sandbox is process isolation, not a security boundary.
- Small models need care: token budgets that truncate mid-code-block score an honest 0
  (use `--max-tokens 512` for MBPP), and low sampling temperature on easy prompts
  collapses the group advantage. The defaults encode what we measured, not what we hoped.

## Roadmap (abridged)

M3 async rollouts + zero-copy technical report → M4 hack-resistant reward library →
M5 specialist recipes/zoo → M6 distributed rollouts over Thunderbolt. Details and
rationale: the [design spec](docs/superpowers/specs/2026-08-02-forge-mlx-design.md).
