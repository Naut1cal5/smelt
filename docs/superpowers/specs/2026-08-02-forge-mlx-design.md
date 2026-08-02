# forge-mlx — Design Spec

**Date:** 2026-08-02 · **Status:** approved for implementation · **Owner:** Aarush (GitHub: Naut1cal5)

## What this is

**forge-mlx is a multi-turn, environment-in-the-loop agentic RL post-training framework native to MLX/Apple Silicon** — "the verl for Mac." It lets anyone plug a tool-use environment into a GRPO training loop and specialize a 1.5–4B model on their own Mac overnight. Trained artifact: a LoRA adapter that makes a small local model genuinely good at one narrow agentic domain (a CLI tool, a repo, a task family).

**Product thesis:** overnight specialization on consumer hardware, not SOTA-chasing. The 24GB constraint is the product, not a limitation.

## Why this exists (verified 2026-08-02)

- [mlx-lm-lora](https://github.com/Goekdeniz-Guelmez/mlx-lm-lora) (405★) has 12 RL algorithms but its RL is **dataset-in, single-turn, static rewards** — no environments, no tool-call rollouts, no multi-turn credit assignment.
- Every real agentic-RL trainer ([verl](https://verl.readthedocs.io/en/latest/start/agentic_rl.html), [prime-rl](https://github.com/PrimeIntellect-ai/prime-rl), [AgentRL](https://github.com/THUDM/AgentRL), AI2 Tmax) is CUDA/vLLM. The one solo terminal-RL project rented 32×H100s.
- Apple hasn't merged even single-turn GRPO into mlx-lm ([open PR](https://github.com/ml-explore/mlx-examples/pull/1233)); their team is small and inference-focused → low steamroll risk.
- Tailwinds: [Prime Intellect Environments Hub](https://www.primeintellect.ai/blog/environments) (2,500+ environments, OpenAI-compatible rollout API that mlx-lm already serves) and WWDC 2026's JACCL/RDMA-over-Thunderbolt distributed primitives.

**Novel architectural claim (the technical report):** on unified memory, the rollout engine, the trainer's frozen base, and the GRPO reference model can share ONE copy of the quantized weights zero-copy. CUDA RL infra burns enormous engineering on weight resharding between learner and rollout workers; on Apple Silicon the problem dissolves. forge-mlx is designed around this from day one.

## Hardware envelope (locked)

M4 Pro MacBook Pro, 24GB unified memory. Safe MLX training budget ~14–16GB.

| Tier | Model | RL-step memory | Role |
|---|---|---|---|
| smoke | Qwen3-0.6B 4-bit | ~3GB | CI, unit tests, fast iteration |
| **dev** | **Qwen3-1.7B 4-bit** | ~5–8GB | Daily development, polite-mode runs |
| **flagship** | **Qwen3-4B 4-bit** | ~9–14GB | Published benchmark runs, overnight |
| heavy | 8B 4-bit | ~15–18GB | SFT/LoRA only, labeled "heavy" |
| — | >8B | doesn't fit | unsupported for training |

QLoRA everywhere: 4-bit frozen base + fp16/bf16 LoRA adapters. GRPO groups of 4–8. Rollout generation dominates wall-clock; runs are overnight-scale by design.

## Architecture

```
┌─────────────┐   prompts    ┌──────────────────┐   trajectories   ┌────────────┐
│ Environment │◄────────────►│  Rollout Engine   │─────────────────►│  Trainer   │
│ (tools,     │  obs/reward  │  (batched mlx-lm  │  (tokens, masks, │  (GRPO on  │
│  verifier)  │              │   generation, KV  │   rewards)       │   LoRA)    │
└─────────────┘              │   cache reuse)    │                  └─────┬──────┘
       ▲                     └────────┬──────────┘                        │
       │                              │         shared 4-bit base weights │
       │                              ▼         (zero-copy, unified mem)  ▼
┌──────┴──────┐              ┌──────────────────────────────────────────────┐
│ Reward layer│              │   ONE weight buffer: rollout policy = base + │
│ (verifiable,│              │   LoRA(live); reference = base + LoRA(off)   │
│ hack-resist)│              └──────────────────────────────────────────────┘
```

### Components

1. **Trainer** (`src/forge/trainer.py`) — GRPO first (group-relative advantage, no critic, PPO-style clip), DAPO/GSPO variants later. KL-to-reference computed against the *same base weights with the adapter disabled* — a free reference model, unique to this design. Optimizer state on LoRA params only. Gradient checkpointing on.
2. **Rollout engine** (`src/forge/rollout.py`) — batched generation via mlx-lm with prompt/KV-cache reuse across a group (all G rollouts share the prompt prefix cache). v0.1 synchronous; async workers in M3. Emits `Trajectory{tokens, logprobs, mask, reward, meta}`.
3. **Environment interface** (`src/forge/envs/`) — v0.1: `RewardFn(prompt, completion) -> float` (pure functions, trivially testable). M1: `Env` protocol (`reset() -> obs`, `step(action) -> (obs, reward, done)`) + adapter for verifiers-style OpenAI-compatible environments so the Environments Hub plugs in.
4. **Reward layer** (`src/forge/rewards/`) — verifiable rewards (exact-match, format, code-execution-in-sandbox) plus hack-resistance components from day one: honeypot assertions, side-effect checks, tamper probes (traceharness DNA). Every reward is a composable, unit-tested pure function.
5. **Memory manager** (`src/forge/memory.py`) — wraps `mx.set_memory_limit`/`mx.set_wired_limit`; `--polite` preset caps memory + batch for daytime runs; peak-memory tracking via `mx.get_peak_memory` reported per step.
6. **Logging** (`src/forge/log.py`) — append-only JSONL per run (`runs/<name>/log.jsonl`) + terminal reward curve. No cloud dependencies. Plots generated from JSONL by a small script.
7. **CLI** (`src/forge/cli.py`) — `forge train --model qwen3-1.7b --reward gsm8k --group 8 --polite`, `forge bench`, `forge smoke`.

### Data flow (one GRPO step)

sample prompt batch → for each prompt, generate G completions (shared prefix cache) → score each with reward fn → group-normalize advantages → masked logprob recompute under training graph → clipped policy-gradient update on LoRA → log {reward mean/std, KL, tokens/s, peak-mem} → repeat.

### Error handling

- OOM: memory manager catches Metal allocation failures → halves rollout batch, retries once, else aborts with a sizing hint. Never silently degrades.
- Reward exceptions: a throwing reward fn fails the *trajectory* (reward = 0, logged with traceback), never the run.
- Resume: run state (adapter + optimizer + step) checkpointed every N steps; `forge train --resume runs/<name>`.
- Determinism: fixed `mx.random.seed` + logged config hash makes smoke runs reproducible for tests.

## Testing

- `pytest` + 0.6B smoke tier. `forge smoke` = 20 GRPO steps on 0.6B with a format reward, asserts reward slope > 0 and peak-mem < 6GB, runs in <5 min. This is the CI gate.
- Reward fns: pure-function unit tests including adversarial cases (the hack-resistance tests ARE the test suite).
- Trainer math: golden tests for advantage normalization, masking, and clip against hand-computed tensors.
- Benchmark protocol (`benchmarks/`): tokens/s, step wall-clock, peak memory, reward curves — reproducible scripts, honest reporting (the owner's signature strength).

## Milestones

- **M0 — v0.1 (weeks 1–3):** end-to-end single-turn GRPO on 1.7B QLoRA with verifiable rewards (format + GSM8K-subset + sandboxed code-exec). Smoke test green. First benchmark: reward curve overnight on 4B + throughput comparison vs mlx-lm-lora.
- **M1 (4–6):** `Env` protocol, verifiers/Environments-Hub adapter, sandboxed code-exec environment.
- **M2 (7–10):** true multi-turn tool rollouts — observation-token masking, per-turn credit assignment. First trained specialist writeup ("what 300 GRPO steps on a MacBook buys you").
- **M3 (11–14):** async rollout engine; zero-copy shared-weights architecture formalized → technical report.
- **M4:** hack-resistant reward library as a standalone, documented module.
- **M5:** recipes + LoRA specialist zoo; mini-replication of Tmax-style terminal RL at 1.7B.
- **M6:** distributed rollouts over JACCL/Thunderbolt (ride Apple's stack).

## Non-goals

- No CUDA path, ever (that market is saturated; Mac-native is the moat).
- No Docker requirement (container-free envs are why this runs fast on laptops).
- No SOTA claims; benchmarks measure *specialization gain per overnight run*, honestly.
- No agent-memory/tracing/eval products (owner's existing repos; forge consumes those ideas as its reward layer, doesn't rebuild them).
- Models never live in the repo (HF cache at `~/.cache/huggingface`).

## v0.1 success criteria

1. `forge smoke` green in <5 min on the M4 Pro.
2. Overnight 1.7B run on GSM8K-subset: measurable reward improvement, reproducible with fixed seed.
3. Peak memory <16GB at flagship tier, <8GB at dev tier (polite mode).
4. Throughput benchmark vs mlx-lm-lora published in `benchmarks/`.
5. README that explains the gap, the thesis, and the honest constraints.

## Stack

Python 3.11+, `uv` for env/deps, `mlx` + `mlx-lm` (pinned), `ruff` + `pytest`. Stdlib elsewhere; every new dependency needs a reason in the PR description.
