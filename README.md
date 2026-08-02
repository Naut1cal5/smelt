# forge-mlx

**Multi-turn, environment-in-the-loop agentic RL post-training for MLX / Apple Silicon.**
The verl for Mac: plug a tool-use environment into a GRPO loop and specialize a 1.5–4B
model overnight on a consumer MacBook. The trained artifact is a LoRA adapter that makes a
small local model genuinely good at one narrow agentic domain.

## The gap

- [mlx-lm-lora](https://github.com/Goekdeniz-Guelmez/mlx-lm-lora) has 12 RL algorithms, but its RL is dataset-in, single-turn, static-reward — no environments, no tool-call rollouts, no multi-turn credit assignment.
- Every real agentic-RL trainer (verl, prime-rl, AgentRL) is CUDA/vLLM-only.
- Apple hasn't merged even single-turn GRPO into mlx-lm.

## The thesis

**The 24GB constraint is the product.** On unified memory, the rollout engine, the trainer's
frozen base, and the GRPO reference model share **one** copy of the 4-bit weights:

- rollout policy = base + LoRA (live)
- reference model = base + LoRA (scale 0) — a *free* reference, no second weight copy
- CUDA RL infra burns enormous engineering on weight resharding between learner and rollout
  workers; on Apple Silicon the problem dissolves.

Overnight specialization on consumer hardware, not SOTA-chasing.

## Hardware envelope (M4 Pro, 24GB)

| Tier | Model | Measured peak (RL step) | Role |
|---|---|---|---|
| smoke | Qwen3-0.6B 4-bit | 1.6 GB | CI gate, fast iteration |
| **dev** | **Qwen3-1.7B 4-bit** | 1.8 GB | daily development, `--polite` runs |
| **flagship** | **Qwen3-4B 4-bit** | budget < 16 GB | published overnight benchmarks |
| — | > 4B | — | not supported for RL in v0.1 |

## Quickstart

```bash
uv sync
uv run forge smoke                  # 20 GRPO steps on 0.6B, <1 min, asserts reward slope > 0
uv run forge train --reward gsm8k --model qwen3-1.7b --steps 300 --run-name overnight-1.7b
uv run forge train --reward gsm8k --polite   # daytime: 8GB cap, smaller batches
uv run forge bench --model qwen3-1.7b        # honest tokens/s, step time, peak memory
```

Models download to `~/.cache/huggingface` (never into this repo). Runs log to
`runs/<name>/log.jsonl` — append-only JSONL, no cloud anything.

## What works today (v0.1 / M0)

- Single-turn GRPO on QLoRA (4-bit frozen base + LoRA), group-relative advantages,
  PPO-style clip, KL(k3) to the free reference model, gradient checkpointing, grad clipping.
- Rollout engine with shared prompt-prefix KV cache across each group.
- Verifiable rewards: format, GSM8K exact-match, sandboxed code execution — every reward is
  a pure function with adversarial (reward-hacking) unit tests.
- Memory envelope: `--polite` preset, peak tracking per step, OOM halve-and-retry-once.
- Checkpoint/resume, seed-fixed determinism, config hashing.
- [benchmarks/](benchmarks/README.md) with honest measured numbers.

Honest constraints: rollouts dominate wall-clock (runs are overnight-scale by design);
the code sandbox is process-level isolation, not a jail; 0.6B collapses if you train it
hot (the defaults exist for a reason — see smoke tuning notes in `src/forge/cli.py`).

## Roadmap

M1 `Env` protocol + Environments-Hub adapter · M2 true multi-turn tool rollouts ·
M3 async rollouts + zero-copy technical report · M4 hack-resistant reward library ·
M5 recipes + specialist zoo · M6 distributed rollouts over Thunderbolt.

Design spec: [docs/superpowers/specs/2026-08-02-forge-mlx-design.md](docs/superpowers/specs/2026-08-02-forge-mlx-design.md)
