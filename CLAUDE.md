# forge-mlx

Multi-turn, environment-in-the-loop agentic RL post-training for MLX/Apple Silicon — "the verl for Mac." Specialize 1.5–4B models overnight on consumer hardware via GRPO + QLoRA.

**Read first:** [docs/superpowers/specs/2026-08-02-forge-mlx-design.md](docs/superpowers/specs/2026-08-02-forge-mlx-design.md) — the approved design spec. It is the source of truth for architecture, milestones, and scope. Do not re-litigate decisions recorded there.

## Hard constraints

- Target machine: M4 Pro MacBook Pro, 24GB unified memory. Training budget ≤16GB peak.
- Model tiers: 0.6B = smoke/CI · 1.7B = dev workhorse · 4B = flagship benchmarks · 8B = SFT-only "heavy" · >8B unsupported.
- QLoRA only (4-bit frozen base + LoRA). Rollouts, trainer base, and GRPO reference share ONE weight copy (zero-copy on unified memory) — this thesis shapes all memory design.
- No CUDA paths. No Docker requirements. No cloud logging dependencies. Models stay in `~/.cache/huggingface`, never in the repo.

## Conventions

- Python 3.11+, `uv` for env/deps, `ruff` for lint/format, `pytest` for tests.
- Layout: `src/forge/` (trainer, rollout, envs/, rewards/, memory, log, cli) · `tests/` · `benchmarks/` · `docs/` · `runs/` (gitignored).
- Every reward function is a pure function with unit tests, including adversarial (reward-hacking) cases.
- `forge smoke` (20 GRPO steps on 0.6B, <5 min, asserts reward slope > 0) must stay green — run it before claiming any trainer change works.
- Benchmarks are reproducible scripts with honest numbers: tokens/s, step wall-clock, `mx.get_peak_memory`, seed-fixed reward curves.
- Long/heavy runs: prefer `--polite` (memory-capped) during the day; full-throughput runs are overnight.

## Status

- 2026-08-02: spec approved, repo scaffolded, no code yet. Next: implementation plan for M0/v0.1 (single-turn GRPO end-to-end on 1.7B), then build.
- When code lands: run `/graphify` after significant additions so `graphify-out/` stays a current map for future sessions.
