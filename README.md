# smelt

**Multi-turn, environment-in-the-loop RL post-training for MLX / Apple Silicon.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](pyproject.toml)
[![MLX](https://img.shields.io/badge/MLX-%E2%89%A50.32-black.svg)](https://github.com/ml-explore/mlx)
[![Platform](https://img.shields.io/badge/platform-Apple%20Silicon-lightgrey.svg)](#hardware-envelope)

smelt runs **GRPO** reinforcement learning against verifiable rewards and pluggable task
**environments** to specialize small local models (0.6B–4B) on a consumer MacBook,
overnight, in ≤16 GB of unified memory. Episodes are true multi-turn tool loops —
propose → observe → repair code against real test feedback, or drive a sandboxed shell
to a verified end-state — the trained artifact is a ~19 MB LoRA adapter, and the whole
stack is `uv sync` + a Mac. No CUDA, no Docker, no cloud.

Headline result (measured, held-out, reproducible): one overnight run taught Qwen3-1.7B
to *repair its own code from test feedback* — **0.540 → 0.693** on 50 held-out MBPP
repair episodes — and the skill transferred back to one-shot generation
(**0.487 → 0.593**), which single-turn RL on the same problems had failed to move.

---

## Table of contents

- [Why smelt](#why-smelt)
- [Quickstart](#quickstart)
- [Results](#results)
- [Architecture](#architecture)
- [Zero-copy shared weights](#zero-copy-shared-weights)
- [One GRPO step, exactly](#one-grpo-step-exactly)
- [Anatomy of a step's wall-clock](#anatomy-of-a-steps-wall-clock)
- [Multi-turn rollouts](#multi-turn-rollouts)
- [The batched rollout engine](#the-batched-rollout-engine)
- [Environments](#environments)
- [The terminal environment](#the-terminal-environment)
- [Writing your own environment](#writing-your-own-environment)
- [Reward layer](#reward-layer-verifiable-and-hack-resistant)
- [External benchmarks](#external-benchmarks)
- [Memory model](#memory-model)
- [Memory, reproducibility, logging](#memory-reproducibility-logging)
- [CLI reference](#cli-reference)
- [Measured tuning notes](#measured-tuning-notes)
- [Hardware envelope](#hardware-envelope)
- [Tests](#tests)
- [Honest limitations](#honest-limitations)

## Why smelt

| | mlx-lm-lora | verl / prime-rl / AgentRL | **smelt** |
|---|---|---|---|
| Hardware | Apple Silicon | CUDA clusters + vLLM | **Apple Silicon** |
| RL data | static dataset, single-turn | environments, multi-turn | **environments, multi-turn** |
| Rewards | precomputed / static | verifiers, tool feedback | **verifiable fns + sandboxed execution** |
| Weight sync between rollout & learner | n/a | resharding subsystem | **none — one shared buffer** |
| Held-out eval loop | — | yes | **yes (`smelt eval`)** |

Every production agentic-RL trainer is CUDA/vLLM-only; the MLX RL work that exists is
dataset-in/single-turn. smelt fills the gap with a design that treats **unified memory as
an architectural advantage** ([measured evidence](docs/reports/2026-08-zero-copy-shared-weights.md))
rather than a constraint to work around.

## Quickstart

```bash
git clone https://github.com/Naut1cal5/smelt.git && cd smelt
uv sync                              # Python 3.11+; deps: mlx ≥0.32, mlx-lm ≥0.31. That's it.

uv run smelt smoke                   # CI gate: 20 GRPO steps on 0.6B — asserts reward slope > 0,
                                     # peak < 6 GB, < 5 min (measured: ~13 s on an M4 Pro)

# baseline → train multi-turn repair overnight → eval the adapter, same 50 held-out episodes
uv run smelt eval  --env code-repair --model qwen3-1.7b --episodes 50 --max-turns 3
uv run smelt train --reward code-repair --model qwen3-1.7b --max-turns 3 \
                   --max-tokens 512 --steps 300 --grad-microbatch 2 --run-name repair
uv run smelt eval  --env code-repair --model qwen3-1.7b --episodes 50 --max-turns 3 \
                   --adapter runs/repair
```

Models download to `~/.cache/huggingface` on first use. Every run writes
`runs/<name>/log.jsonl` (append-only, one JSON object per step) plus a config hash for
exact reproduction.

## Results

All numbers measured on an M4 Pro MacBook Pro (24 GB), pinned `uv.lock`, seeds recorded.
Full protocol, per-episode breakdowns, and raw logs: [benchmarks/](benchmarks/README.md).

**Specialization (the point of the project).** Same 50 held-out MBPP episodes
(test split, episode seeds `0..49`), greedy decode, before vs after one 300-step
overnight (5.61 h, peak 12.30 GB):

| Eval | Base | + repair adapter | Δ |
|---|---|---|---|
| Repair, 3-turn (trained task) | 0.540 (24/50 solved) | **0.693 (30/50)** | **+0.153** |
| One-shot generation (transfer) | 0.487 (21/50) | **0.593 (25/50)** | **+0.107** |

Two findings worth the ink:

1. **Multi-turn training moved a capability single-turn training could not.** An earlier
   300-step *single-turn* run on the same problems: 0.487 → 0.480 (nothing) — its
   training-reward climb was distribution sharpening, not skill. The multi-turn run
   improved held-out repair *and* one-shot proposals.
2. **The adapter extracts ~2× more value from test feedback**: the repair-minus-one-shot
   gap grew from 0.053 (base) to 0.100 (adapter).

Replication status across five runs (two 300-step, three seeded 100-step), stated
plainly: the trained-task gain is real but high-variance — Δ ∈ {−0.02, −0.01, +0.05,
+0.15, +0.15}, median +0.047 — so the headline is a best-case draw, not the expected
value. The *transfer* gain is smaller but consistent: positive in 5 of 5
standard-recipe runs (mean +0.048) — though an ablation arm later produced the first
negative transfer draw (below), sharpening the lesson that per-seed deltas at n=1 are
noise. Every standard run, measured on the same 50 held-out episodes:

```mermaid
xychart-beta
    title "Held-out gain per run (bars: repair Δ · line: one-shot transfer Δ)"
    x-axis ["overnight/300", "soak/300", "seed1/100", "seed2/100", "seed3/100"]
    y-axis "reward delta vs base" -0.05 --> 0.20
    bar [0.153, 0.047, -0.020, 0.153, -0.007]
    line [0.107, 0.007, 0.040, 0.053, 0.033]
```

The bars are a lottery; the line never dips below zero. Full distribution, caveats, and
the step-count confound in [benchmarks/](benchmarks/README.md).

**Ablations, measured and kept (2026-08-04).** Two trainer-side ideas went through
seed-matched comparisons against the recipe above; neither earned its keep, and both
stay recorded:

- **Dynamic sampling** (DAPO-style resampling of saturated zero-advantage groups,
  `--dynamic-sampling`): the three 100-step seed runs rerun with the flag ON, everything
  else identical. The mechanism engaged hard — `resampled > 0` on 85–90% of steps
  (mean ≈ 2.5 resamples/step) — yet held-out deltas were noise at ~2× wall-clock per
  step. Per equal compute it is strictly worse here; the flag stays available and off.

  | seed | repair, no-DS → DS | one-shot, no-DS → DS |
  |---|---|---|
  | 1 | 0.520 → 0.593 | 0.527 → 0.547 |
  | 2 | 0.693 → 0.487 | 0.540 → 0.453 |
  | 3 | 0.533 → 0.580 | 0.520 → 0.527 |

  Repair Δ mean −0.029 (median +0.047); transfer Δ mean −0.020. The DS seed-2 one-shot
  (0.453, below the 0.487 base) is the first negative transfer delta measured in this
  project — small per-seed deltas prove nothing in either direction.

- **G=8 groups** (one dedicated run — n=1, an anecdote by policy): repair 0.540 (equal
  to base, inside the G=4 seed spread {0.520, 0.693, 0.533}); one-shot 0.420 (below
  base), at ~2× step time. Useful measured bonus: the full-run peak stayed at 12.31 GB —
  early-step memory growth plateaus, so G=8's cost is time, not memory.

**Engine throughput** (batched vs sequential rollouts, greedy, identical prompts):

| Model | G=4 | G=8 |
|---|---|---|
| Qwen3-1.7B 4-bit | ×2.20 (182 → 400 tok/s) | ×2.59 (182 → 472 tok/s) |
| Qwen3-0.6B 4-bit | ×2.29 (345 → 792 tok/s) | ×2.92 (346 → 1011 tok/s) |

**Negative results are kept**: a 1.7B GSM8K overnight moved 0.705 → 0.727 (slope ≈ 0 —
the base model already solved ~70% zero-shot; easy static datasets give GRPO nothing to
learn, which is *why* smelt is environment-first with held-out eval).

## Architecture

```mermaid
flowchart LR
    subgraph episode["Episode loop (multi-turn)"]
        ENV["Env protocol<br/>reset(seed) / step(action)"]
        RE["RolloutEngine<br/>batched lockstep decode<br/>+ parallel sandboxes"]
        ENV -- "observation, reward, done" --> RE
        RE -- "action text" --> ENV
    end
    RE -- "Trajectory: tokens, gen-time logprobs,<br/>action_mask, turn_ids, turn_rewards" --> TR["GRPO trainer<br/>clipped PG + k3 KL, QLoRA"]
    W["ONE 4-bit weight buffer + LoRA adapter"]
    RE -. "reads weights" .-> W
    TR -. "reads weights,<br/>writes LoRA only" .-> W
    TR -- "adapter.safetensors<br/>every 25 steps" --> CK[("runs/&lt;name&gt;/")]
```

Components (`src/smelt/`): `trainer.py` (GRPO math + train loop), `rollout.py` (batched
engine + trajectories), `envs/` (protocol, MBPP envs, Environments-Hub adapter),
`rewards/` (pure reward fns + sandbox + hardened layer), `memory.py` (limits, OOM
policy), `log.py` (JSONL), `cli.py`. Dependency direction is strictly one-way — rewards
know nothing about envs, envs know nothing about the engine, the engine knows nothing
about GRPO:

```mermaid
flowchart LR
    CLI["cli.py<br/>train · eval · bench · smoke"] --> TR["trainer.py<br/>GRPO loss · train loop"]
    CLI --> EV
    TR --> RO["rollout.py<br/>RolloutEngine · Trajectory"]
    TR --> EV["envs/<br/>Env protocol · CodeEnv ·<br/>CodeRepairEnv · hub adapter"]
    TR --> LG["log.py<br/>JSONL"]
    TR --> ME["memory.py<br/>limits · OOM policy"]
    EV --> RW["rewards/<br/>format · gsm8k · code_exec<br/>sandbox · hardened"]
```

## Zero-copy shared weights

A GRPO step needs three policies: the **rollout policy** that samples, the **trainable
policy** that gets gradients, and the frozen **reference** for the KL penalty. On CUDA
stacks these live in separate engines with a weight-resharding pipeline between them. On
unified memory, smelt derives all three from one buffer:

```mermaid
flowchart TB
    W["4-bit frozen base — 0.902 GB at 1.7B<br/>+ fp16 LoRA — 19 MB"]
    W --> P["rollout policy<br/>(LoRA scale 20, live)"]
    W --> T["trainable policy<br/>(gradients into LoRA only)"]
    W --> R["KL reference<br/>(LoRA scale 0 for one forward)"]
```

The reference is a context manager that zeroes every `LoRALinear.scale`, runs the
forward, and restores — exact by construction, zero extra weights. This is **measured,
not asserted**: loading a literal second model copy costs exactly the frozen weight bytes
(+0.902 GB at 1.7B, +0.312 GB at 0.6B), while the reference forward allocates nothing.
There is no weight-sync code anywhere in the repo because there is nothing to synchronize.
Full analysis, counterfactuals, and reproduction:
[docs/reports/2026-08-zero-copy-shared-weights.md](docs/reports/2026-08-zero-copy-shared-weights.md).

## One GRPO step, exactly

```
sample B prompts ──► for each: generate G completions (one prefill, tiled KV cache)
        │                         │  gen-time logprobs of each sampled token
        ▼                         ▼
   env rewards per turn ──► group-normalize: A = (return_to_go − mean_g) / (std_g + 1e-4)
        │
        ▼
   for each microbatch of sequences:
       ref_logp  = forward with LoRA scale 0          (no grad)
       new_logp  = forward with LoRA live             (grad)
       ratio ρ_t = exp(new_logp_t − old_logp_t)       (old = gen-time logprobs)
       L = Σ_t mask_t · [ −min(ρ_t·A_t, clip(ρ_t, 1−ε, 1+ε)·A_t) + β·k3_t ] / Σ_t mask_t
       k3_t = exp(ref_t − new_t) − (ref_t − new_t) − 1     (Schulman k3 KL estimator)
        │
        ▼
   accumulate grads across microbatches → mean → clip global norm to 1.0
   → Adam update on LoRA params only → log {reward, KL, decode_s, env_s, grad_s, peak_gb}
```

Implementation notes that matter:

- **Token-mean loss over action tokens only.** The per-token mask excludes prompt,
  padding, and env-injected observation tokens; the model is never trained to predict
  the environment.
- **Per-token advantages** are the group-normalized **return-to-go of the token's turn**;
  with terminal-only rewards this reduces exactly to the standard GRPO episode broadcast
  (the single-turn case is a special case, still gated by `smelt smoke`).
- **Old logprobs are generation-time logprobs** captured during sampling — no separate
  old-policy recompute pass.
- **fp32 log-softmax** for the KL (logits cast up before `logsumexp`) — numerically
  stable at 4-bit.
- **Microbatched gradient accumulation** (`--grad-microbatch`) bounds the
  `[B, T, vocab]` logits tensor — the real memory ceiling; full-vocab logits scale with
  sequence length, so multi-turn runs at 1.7B+ want `--grad-microbatch 2`.
- Gradient checkpointing on; optimizer state exists only for LoRA (rank 8, scale 20,
  last 16 layers by default).

## Anatomy of a step's wall-clock

Measured over a full 300-step 1.7B 3-turn repair run (G=4, `--grad-microbatch 2`,
`--max-tokens 512`; mean step 59.7 s — every step logs its own `decode_s/env_s/grad_s`):

```mermaid
pie showData title Mean seconds per step (59.7 s total)
    "decode (rollout generation)" : 38.2
    "gradient pass (ref + policy fwd/bwd)" : 20.6
    "env sandboxes" : 0.9
```

Three engineering consequences fall straight out of this pie:

1. **Decode is 64% of the step** — which is why the rollout engine batches it (below),
   and why the honest end-to-end gain from batching is ×1.13 rather than the ×2.2 the
   isolated decode bench shows: only turn-1 decode runs in lockstep, and the gradient
   pass doesn't batch at all (Amdahl).
2. **The gradient pass is ~35% and near-irreducible** for QLoRA-with-KL: it is two full
   forwards (reference with LoRA scale 0, policy with LoRA live) plus one backward over
   full-vocab fp32 log-softmax, with gradient checkpointing already on. Even zeroing it
   would cap the total win at ×1.5.
3. **Env execution is noise** (<2%) — the thread-pool sandbox work is effectively free,
   so environment authors can be liberal with per-turn verification.

There is deliberately no decode/gradient overlap: both phases contend for the same GPU
on one die, so generate-ahead schemes buy nothing (measured reasoning in the
[technical report](docs/reports/2026-08-zero-copy-shared-weights.md)).

## Multi-turn rollouts

One episode is **one growing token sequence**: generate an action, `env.step` it, splice
the observation back in *as tokens*, keep generating. Same KV cache throughout; history
is never re-rendered ("token-in token-out").

```mermaid
sequenceDiagram
    participant E as Env
    participant M as Model (one KV cache)
    E->>M: reset(seed) → prompt tokens
    Note over M: decode turn 1 — action tokens, mask = 1
    M->>E: action₁ (decoded text)
    E->>M: reward₁ + observation₁ → template tokens, mask = 0
    Note over M: decode turn 2 — action tokens, mask = 1
    M->>E: action₂
    E-->>M: reward₂, done
    Note over M: Trajectory: tokens · logprobs · action_mask · turn_ids · turn_rewards
```

The observation fragment (`<|im_start|>user\n{obs}<|im_end|>…`) is derived from the
tokenizer's **own chat template** by a marker-anchored probe — not hardcoded ChatML — and
a round-trip test pins the incremental token stream to the template's full render
(Qwen3-style templates are not append-only; the probe handles that).

Two mechanisms keep the gradient honest:

- **Observation-token masking** — env-injected tokens carry `action_mask = 0` and
  contribute nothing to the loss.
- **Per-turn credit assignment** — each turn's advantage is the group-normalized
  return-to-go of that turn, so early turns that set up later success get credit.

## The batched rollout engine

Rollout generation dominates RL wall-clock. smelt's engine exploits two facts: decode is
**memory-bandwidth-bound** on the 4-bit weights (one batched weight read can serve G
sequences), and all G episodes of a GRPO group start from the **same prompt** (their KV
caches stay position-aligned through turn 1).

1. Prefill the prompt **once** at B=1; tile the KV cache to B=G.
2. Decode turn 1 for all G episodes **in lockstep** ([G,1] forwards). Token-exact vs
   sequential decoding under greedy — verified by equivalence tests, single- and
   multi-turn.
3. At the turn boundary, run all G `env.step` **sandboxes concurrently** in a thread pool
   (pure-CPU subprocesses; rlimits are set in-child because `preexec_fn` is not fork-safe
   with threads).
4. Episodes that continue get their cache row **sliced out at its true length** and
   proceed through the sequential per-row path (obs tokens prefilled, never re-rendered).

```mermaid
flowchart TB
    PF["prefill prompt once, B=1<br/>(one pass over the prompt)"] --> TILE["tile KV cache to B=G<br/>(G rows share the prefix)"]
    TILE --> LS["turn-1 lockstep decode<br/>[G,1] forwards — one weight read<br/>serves G sequences"]
    LS --> TB2["turn boundary"]
    TB2 --> SB["G env.step sandboxes<br/>concurrently (thread pool,<br/>CPU subprocesses)"]
    SB --> DONE{"episode done?"}
    DONE -- "yes" --> OUT["Trajectory: tokens · gen-time logprobs ·<br/>action_mask · turn_ids · turn_rewards"]
    DONE -- "no" --> SLICE["slice row's KV cache at its<br/>true length (rows diverge here)"]
    SLICE --> CONT["per-row continuation:<br/>prefill obs tokens, decode next turn,<br/>repeat until done/max-turns"]
    CONT --> OUT
```

Why lockstep pays: decode at batch 1 is **memory-bandwidth-bound** on the 4-bit weights —
the GPU spends its time streaming weights, not multiplying. A [G,1] forward reads the
weights once for G tokens, so aggregate tokens/s scales sub-linearly but steeply
(measured: ×2.20 at G=4, ×2.59 at G=8 on 1.7B). After turn 1 the rows have different
lengths and different observations, so they continue per-row — that is the measured gap
between bench speedup and end-to-end speedup, stated in the table above.

Measured: ×2.2 aggregate tokens/s at G=4 on 1.7B (×2.6 at G=8); the smoke gate dropped
29 s → 13 s end-to-end. On a real 3-turn training config the end-to-end win is ×1.13
(67.5 → 59.7 s/step, 5.61 → 4.96 h per 300 steps) — the gradient pass and per-row
multi-turn continuation don't batch, and honest accounting says so
([benchmarks](benchmarks/README.md)). `--no-batched-rollouts` falls back to the sequential engine
(prefill once, rewind the cache between episodes). There is deliberately **no
decode/grad overlap**: on one GPU both phases contend for the same silicon, so
generate-ahead schemes buy nothing — the honest reasoning is in the
[technical report](docs/reports/2026-08-zero-copy-shared-weights.md).

## Environments

```python
class Env(Protocol):
    def reset(self, seed: int) -> str: ...  # initial observation (the prompt)
    def step(self, action: str) -> tuple[str, float, bool]: ...  # (observation, reward, done)
```

The contract that makes this work with GRPO: **`reset(seed)` is deterministic in the
seed** — the same seed replays the same episode, so the G rollouts of a group all start
from the same problem. Everything trains through this protocol via the single factory
`get_env(name)`; plain reward-fn tasks wrap as single-turn `FnEnv`s.

| Task | Kind | What it is |
|---|---|---|
| `format` | single-turn | `<answer>` tag formatting, partial credit — the smoke-tier signal |
| `gsm8k` | single-turn | grade-school math, `0.9·exact_match + 0.1·format`, gold from raw JSONL |
| `code` | single-turn | MBPP + sandboxed execution; reward = fraction of asserts passing |
| `code-repair` | **multi-turn** | propose → first failing test + redacted traceback → fix (up to `--max-turns`) |
| `terminal` | **multi-turn** | generated shell tasks in a sandboxed workspace; end-state verifier with honeypot / stray-file / deletion gates |
| `hub:<env-id>` | adapter | any [verifiers](https://github.com/willccbb/verifiers)-style Environments-Hub env (optional `smelt[hub]` extra) |

**CodeEnv / CodeRepairEnv details.** MBPP fetched with stdlib urllib, cached at
`~/.cache/smelt/mbpp/`; split honored: task_id 601–974 train (374), 11–510 held-out test
(500) — training and eval cannot leak. Repair feedback shows the first failing test and
its traceback with **expected values redacted** (`== <expected output hidden>`, in the
test line *and* the traceback) so the model can't hardcode answers; per-turn reward is
the pass-fraction delta, which telescopes to the final pass fraction — directly
comparable to single-turn numbers.

**Held-out evaluation** is a first-class command — greedy decode over the test split,
optional adapter, per-episode rewards + JSON summary. Episode *i* uses seed
`seed·100003 + i`, stable across versions so before/after comparisons stay valid:

```bash
uv run smelt eval --env code-repair --model qwen3-1.7b --episodes 50 --max-turns 3 \
                  --adapter runs/repair
```

## The terminal environment

`--reward terminal` trains a model to drive a POSIX shell: read a task, inspect a small
file workspace, and produce it into a verified end-state. The recipe shape follows the
generated-environments line of work (difficulty-controlled task generators + programmatic
verifiers), rebuilt for a Mac: no Docker, no images — a tmpdir *is* the machine.

```mermaid
flowchart TB
    GEN["generator: template × instance id<br/>fixtures + ground truth (parent-held)"] --> WS["workspace: mkdtemp()<br/>task files + honeypot + distractors"]
    WS --> A
    subgraph turn["one turn (≤ --max-turns)"]
        A["model replies with one ```bash script"] --> SH["/bin/sh -c · cwd = workspace<br/>ulimit in-child · minimal env ·<br/>wall timeout · output truncated"]
        SH --> V["verifier, parent process:<br/>gates, then exact-content checks"]
        V --> OBS["obs: exit code + output<br/>+ checks passed k/n"]
    end
    V --> R["reward_t = frac_t − frac_(t−1)<br/>telescopes to the final score"]
```

**Tasks are generated, not curated.** Six training templates (filter log lines, count
matches, merge CSVs, sort, find-and-copy across a tree, order-preserving dedupe) compose
with randomized fixtures — file counts, tree shapes, contents — into effectively
unlimited instances, each deterministic in `(split, seed)`. Ground truth (expected file
contents, forbidden files, the allowed write-set) is computed by the generator and held
**only in the parent process**.

**The sandbox is the `code_exec` design, pointed at a shell.** Each turn runs one
multi-line script via `/bin/sh -c` with cwd at the workspace root: minimal environment
(no inherited secrets), `ulimit` set *inside* the child (CPU seconds + a 20 MiB file-size
cap — macOS `sh` counts 1024-byte blocks, measured), a wall-clock timeout backstop, and
output truncation. Shell state (`cd`, variables) deliberately does **not** persist across
turns — only the filesystem does; a stateless shell over a stateful workspace is simpler,
deterministic, and thread-safe under the batched engine's parallel sandboxes.

**The verifier reads bytes, not claims.** Score = fraction of exact-content checks
passed, gated to zero by any of: the do-not-modify honeypot file changed, stray paths
outside the declared write-set, or deletion of fixtures the task didn't license.
Printing "all checks passed" scores 0 — stdout is observation, never evidence. There is
no redaction here because none is needed: the workspace is open-book by design, and the
expected outputs live in a process the episode cannot reach.

**Three-way split, honesty-tiered.** `train` and `test` share templates but draw
structurally disjoint instances (even vs odd instance ids); `test-template` holds out
two entire templates chosen to be *skill-distinct* from the trained six (in-place tree
restructuring; one-to-many partitioning) — evaluated via
`smelt eval --env terminal --split test-template` and reported as indicative (two task
types), never as a headline.

Measured at 1.7B (G=4, 4 turns, 512 tokens/turn): peak 3.8 GB — a fraction of the
repair env's 12.3 GB (episodes are shorter) — with sandbox time ~0.2 s/step. The base
model's reward is sparse at init (mean 0.0–0.125 over probe steps): these tasks are
genuinely hard for an unspecialized 1.7B, which is the point — the generator's
difficulty knobs set the curriculum floor. No trained terminal adapter is published
yet; when one is, it ships as seeded distributions like everything else here.

## Writing your own environment

An env is ~15 lines. Anything that can phrase a task as *prompt → action → feedback →
reward* can train a specialist:

```python
import random, re


class GuessEnv:
    """Two-observation guessing game: the env feeds back high/low."""

    def reset(self, seed: int) -> str:
        self.target = random.Random(seed).randrange(100)  # deterministic in seed!
        return "Guess the integer in [0, 99]. Reply with just a number."

    def step(self, action: str) -> tuple[str, float, bool]:
        m = re.search(r"-?\d+", action)
        if not m:
            return "", 0.0, True  # unparseable → episode over
        guess = int(m.group())
        if guess == self.target:
            return "", 1.0, True
        hint = "high" if guess > self.target else "low"
        return f"Too {hint}. Guess again.", 0.0, False  # obs, reward, not done
```

Register it in `make_env` (`src/smelt/envs/__init__.py`) — one `if name == "guess":`
branch — then `uv run smelt train --reward guess --max-turns 4`. Rules that keep the
gradient honest: `reset(seed)` must be deterministic in the seed; rewards should be
verifiable (computed from ground truth, not model self-report); an env that raises fails
only that turn (reward 0, episode ends, traceback logged) — it can never kill a run.

## Reward layer: verifiable and hack-resistant

Every reward is a pure function `-> float ∈ [0, 1]` with unit tests **including
adversarial cases** — the reward-hacking tests are the test suite. The code sandbox:

- solution extracted from fenced blocks, preferring the last block that *defines*
  something (models love appending a usage fence that must not shadow the solution);
- each assert runs in its own `python -I` subprocess (no cwd on `sys.path`, no user
  site), `env={}`, throwaway tempdir, rlimits (5 s CPU, 512 MB, 64 procs) set *inside*
  the child + a hard wall-timeout backstop;
- pass = exit 0 **and** the last stdout line equals a per-run random nonce. Printing
  "all tests passed" scores 0 (unknown nonce); `os._exit(0)` at import scores 0; infinite
  loops time out. Thread-safe by construction — the batched engine runs G sandboxes
  concurrently.

Stated honestly: this is process-level isolation, not a security jail (no
filesystem/network namespace).

On top of the base sandbox, **`smelt.rewards.hardened`** adds an opt-in hack-resistance
layer as composable pure functions: **honeypot assertions** (each `assert f(x) == C`
re-run with `C` perturbed — an always-True `__eq__` passes the trap and scores 0),
**tamper probes** (builtin identities snapshotted before the solution imports, re-checked
after the test runs), **side-effect checks** (workdir diff), and a nonce-keyed report fed
to the child via stdin so it never appears in `ps`. `make_hardened_code_reward(tests)`
bundles all of it as a hard gate over the pass fraction; `gate`/`weighted` compose custom
stacks:

```mermaid
flowchart TB
    C["model completion"] --> X["extract_code<br/>(last defining fence)"]
    X --> HP["derive_honeypots<br/>AST-perturb every 'assert expr == const'"]
    X --> RT["real tests"]
    HP --> CH
    RT --> CH
    subgraph CH ["per-test child: python -I, source via stdin (nonce not ps-visible)"]
        direction TB
        s1["rlimits in-child<br/>(CPU · memory · procs)"] --> s2["snapshot builtins identities<br/>+ workdir listing"]
        s2 --> s3["import solution"] --> s4["exec test"]
        s4 --> s5["probes AFTER the test:<br/>assert canary · builtins identity ·<br/>workdir diff"]
        s5 --> s6["report: nonce-keyed JSON line"]
    end
    CH --> V{"nonce valid?<br/>no tamper, no fs delta,<br/>every honeypot failed?"}
    V -- "any check fails" --> Z["reward = 0.0"]
    V -- "clean" --> F["reward = fraction of<br/>real tests passed"]
```

The honeypot invariant that makes the trap sound: an honest solution — correct **or**
incorrect — cannot satisfy both `assert f(x) == 5` and `assert f(x) == 6`; only subverted
equality can, and that is precisely the hack being hunted. Threat model, full API, and
honest scope limits: [docs/rewards-hardening.md](docs/rewards-hardening.md).

## External benchmarks

`benchmarks/external_bench.py` evaluates any adapter against external suites through the
same sandbox that scores training — no third-party eval harness, so the protocol is
inspectable end to end:

| Suite | What it measures | Guardrail |
|---|---|---|
| MBPP+ (EvalPlus) | do gains survive 35× more tests per problem? | restricted to smelt's held-out ids 11–510; training ids are structurally excluded by the loader |
| HumanEval+ | one-shot transfer, pass@1 | no overlap with MBPP training data |
| HumanEvalFix | the trained repair skill, externally | buggy function + tests, single fix |
| GSM8K (test split) | math/general non-regression | exact-match binary, not the shaped training reward |

Method rules are encoded in the tool, not the write-up: **base-vs-adapter deltas only**
(absolute numbers are never compared against published leaderboards — different
harnesses, different decoding), greedy decode, every seeded adapter, distributions not
best draws. Datasets fetch via stdlib urllib (cached in `~/.cache/smelt/external/`);
results write per-task JSON to `runs/external/` and aggregate with `delta_table`.

```bash
uv run python benchmarks/external_bench.py humaneval_plus --model qwen3-1.7b            # base
uv run python benchmarks/external_bench.py humaneval_plus --adapter runs/repair-seed1   # adapter
```

No external-suite numbers are published yet — the harness ships first so the protocol
can be read before any claim is.

## Memory model

Where the bytes go during an RL step, and how each term scales (measured anchors from
the runs and the [zero-copy report](docs/reports/2026-08-zero-copy-shared-weights.md)):

| Component | Scales with | Measured anchor |
|---|---|---|
| 4-bit frozen base (the ONE copy) | fixed per model | 0.902 GB @ 1.7B · 0.312 GB @ 0.6B |
| LoRA adapter (fp16, rank 8, 16 layers) | fixed | 19 MB |
| Adam state (LoRA params only, 2 fp32 moments) | fixed | ~4× adapter bytes |
| KV cache | G × context length | dominant growth across turns |
| Grad-pass logits (fp32 log-softmax) | microbatch × seq len × vocab | **the ceiling** — bounded by `--grad-microbatch` |
| Peak, end to end | — | 1.21 GB smoke · 12.31 GB @ 1.7B 3-turn G=4 mb=2 |

Two design facts follow. First, the reference model is *free*: the KL forward reuses the
same buffer with LoRA scale 0 — duplicating the weights instead was measured to cost
exactly the frozen-weight bytes (+0.902 GB at 1.7B). Second, the real ceiling is not the
model but the **full-vocab logits tensor in the gradient pass** — `[microbatch, T, vocab]`
in fp32 grows with sequence length, which is why multi-turn runs at 1.7B+ use
`--grad-microbatch 2` and why a 3-turn episode peaks at 12.3 GB while a single-turn one
sits near 1.8 GB. The OOM policy (below) exists for the day those bounds are misjudged.

## Memory, reproducibility, logging

- `mx.set_memory_limit` enforced per run (16 GB default, 6 GB smoke, 8 GB `--polite`);
  per-step peak from `mx.get_peak_memory`.
- **OOM policy — never silently degrade**: on a Metal allocation failure, clear the MLX
  cache, halve the rollout group (floor 2, announced), retry once; a second OOM aborts
  with an actionable sizing hint.
- Per-step seeding (`mx.random.seed(seed·100003 + step)`) ⇒ same config + seed = same
  run. `runs/<name>/config.json` carries the full config + sha256 hash.
- `runs/<name>/log.jsonl`: one JSON object per step —
  `{step, ts, reward_mean, reward_std, loss, kl, turns_mean, tokens_per_s, decode_s,
  env_s, grad_s, step_s, peak_gb, group}`. No cloud logging; plots come from
  `benchmarks/plot.py`.
- Checkpoint every 25 steps (adapter + optimizer + step); `--resume runs/<name>`.

## CLI reference

```bash
uv run smelt train | smoke | bench | eval [flags]
```

| Flag (`train`) | Default | Meaning |
|---|---|---|
| `--reward` | `gsm8k` | task: `format · gsm8k · code · code-repair · terminal · hub:<env-id>` |
| `--model` | `qwen3-1.7b` | tier alias or any HF id (`mlx-community/...`) |
| `--steps` | 100 | GRPO steps |
| `--group` | 4 | G completions per prompt (the GRPO group) |
| `--batch` | 2 | prompts per step |
| `--max-tokens` | 256 | per-turn generation cap (use 512 for code tasks) |
| `--max-turns` | 1 | episode turn cap (multi-turn envs) |
| `--grad-microbatch` | 4 | sequences per gradient forward (2 for 1.7B+ multi-turn) |
| `--no-batched-rollouts` | off | fall back to the sequential engine |
| `--dynamic-sampling` | off | resample saturated (zero-advantage) groups ≤3× — measured: no held-out gain, ~2× step time |
| `--temperature` | 1.0 | rollout sampling temp (≥1.2 on easy prompts, or groups collapse) |
| `--lr` / `--kl-beta` | 1e-5 / 0.04 | measured-stable defaults |
| `--seed` / `--run-name` / `--resume` | — | reproducibility & run management |
| `--polite` | off | daytime preset: 8 GB cap, group ≤4, batch 1, microbatch ≤2 |

`eval`: `--env` (required) `--model` `--adapter runs/<name>` `--episodes 50`
`--max-tokens 512` `--max-turns` `--seed` `--split test|test-template` (terminal's
held-out tiers). `bench`: `--model --steps --group --max-tokens` → tokens/s, step
wall-clock, peak memory as JSON. `smoke`: no flags.

## Measured tuning notes

Every default in the CLI table encodes something that was measured, not guessed. The
short version of the lab notebook:

- **Learning rate:** lr ≥ 2e-5 with scale-20 LoRA collapses the 0.6B tier — KL explodes
  within tens of steps. Defaults (lr 1e-5, kl_beta 0.04, grad-norm clip 1.0) are the
  measured-stable point.
- **Sampling temperature:** below ~1.2 on easy prompts, the G rollouts of a group come
  back identical → zero group advantage → zero gradient. Even at healthy temperature,
  ~20% of repair-run steps saturate (all-succeed or all-fail); `--dynamic-sampling`
  (DAPO-style, off by default) resamples those groups up to 3× per slot and logs
  `resampled` per step. A seed-matched A/B says leave it off: the mechanism fires on
  85–90% of steps yet buys no held-out gain at ~2× step time (see Results).
- **Token budget:** code tasks need `--max-tokens 512` — 256 truncates MBPP completions
  mid-fence, which scores an honest 0 and wastes the episode.
- **Loss spikes are benign, and now diagnosable:** every step logs `ratio_max` (max
  importance ratio over action tokens). Across five full runs it never exceeded ~2 while
  logged loss occasionally spiked into the hundreds — the spikes are advantage-magnitude
  artifacts on hard batches, contained by the grad-norm clip; KL stays in its normal
  0.03–0.19 band throughout.
- **Group size:** G=8 fits memory at 1.7B multi-turn (12.31 GB full-run measured —
  early-step growth plateaus, so extrapolating a peak from the first steps overshoots)
  but roughly doubles step time — decode batches, the gradient pass does not. The one
  dedicated G=8 run did not beat the G=4 seed distribution (n=1; see Results). Halving
  advantage-estimate noise costs a full night; budget accordingly.

## Hardware envelope

| Tier | Model (4-bit) | Measured RL-step peak | Role |
|---|---|---|---|
| smoke | Qwen3-0.6B | 1.2 GB | CI gate, fast iteration |
| **dev** | **Qwen3-1.7B** | 1.8–12.3 GB (single → 3-turn) | daily development, overnight runs |
| **flagship** | **Qwen3-4B** | 3.1 GB bench, <16 GB budget | published benchmarks |
| — | >4B | — | not supported for RL |

Reference machine: M4 Pro MacBook Pro, 24 GB unified memory. Any HF model id passes
through; the tier names are pinned defaults.

## Tests

```bash
uv run pytest -m "not slow"   # 158 tests, seconds, no model loads
uv run pytest                 # +4 slow: real 0.6B episodes incl. batched/sequential equivalence
```

Covered: GRPO math against hand-computed tensors (return-to-go advantages, masking,
clipped loss), batched-decode bookkeeping and KV-cache tile/slice surgery,
batched-vs-sequential **token-exact equivalence** (single- and multi-turn), reward fns
incl. adversarial sandbox cases (equality subversion, harness forgery/patching, file
droppers — see the [hardened reward layer](docs/rewards-hardening.md)), concurrent
sandbox isolation, chat-template round-trip,
repair-feedback redaction, MBPP split hygiene, hub adapter against a verifiers-shaped
fake, OOM retry policy, JSONL round-trip. The terminal env adds its own adversarial
suite: generator determinism + structural split disjointness, sandbox containment
(timeout, file-size ulimit, env hygiene), verifier gates (stdout spoofing, honeypot
mutation, stray files, unlicensed deletion — all score 0), and reward telescoping.
The external-bench harness tests its held-out id filter, prompt/program assembly
against each suite's schema, and the deltas-only report.

## Honest limitations

- **Per-turn credit uses an episode-level baseline** (group episode-return mean/std, not
  turn-indexed). Fine for terminal-ish rewards; revisit if a dense-reward env shows
  early/late-turn imbalance.
- **Turn 1 batches; later turns run per-row.** Rows diverge in length and content after
  turn 1, so continuation is sequential per row — the batched win concentrates where the
  tokens are. Continuous batching across turns is the documented upgrade path.
- **Eval is sequential** (one episode at a time, greedy).
- The code sandbox is process isolation, not a security boundary.
- **The terminal sandbox has no network isolation** — macOS offers no namespace
  mechanism without Docker; mitigations are an empty child environment (no secrets to
  exfiltrate) and tasks that never require network. Shell state (`cd`, variables) does
  not persist across turns — only the filesystem does.
- The terminal `test-template` tier holds out two task types — indicative of
  generalization, not proof; no trained terminal adapter has been published yet.
- Small models need care: token budgets that truncate mid-code-block score an honest 0
  (`--max-tokens 512` for code), and low sampling temperature on easy prompts collapses
  the group advantage. Defaults encode what we measured, not what we hoped.

## License

[MIT](LICENSE).
