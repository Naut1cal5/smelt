# smelt

Multi-turn, environment-in-the-loop agentic RL post-training for MLX/Apple Silicon — "the verl for Mac." Specialize 1.5–4B models overnight on consumer hardware via GRPO + QLoRA.

**Read first:** [docs/superpowers/specs/2026-08-02-forge-mlx-design.md](docs/superpowers/specs/2026-08-02-forge-mlx-design.md) — the approved design spec. It is the source of truth for architecture, milestones, and scope. Do not re-litigate decisions recorded there.

## Hard constraints

- Target machine: M4 Pro MacBook Pro, 24GB unified memory. Training budget ≤16GB peak.
- Model tiers: 0.6B = smoke/CI · 1.7B = dev workhorse · 4B = flagship benchmarks · 8B = SFT-only "heavy" · >8B unsupported.
- QLoRA only (4-bit frozen base + LoRA). Rollouts, trainer base, and GRPO reference share ONE weight copy (zero-copy on unified memory) — this thesis shapes all memory design.
- No CUDA paths. No Docker requirements. No cloud logging dependencies. Models stay in `~/.cache/huggingface`, never in the repo.

## Conventions

- Python 3.11+, `uv` for env/deps, `ruff` for lint/format, `pytest` for tests.
- Layout: `src/smelt/` (trainer, rollout, envs/, rewards/, memory, log, cli) · `tests/` · `benchmarks/` · `docs/` · `runs/` (gitignored).
- Every reward function is a pure function with unit tests, including adversarial (reward-hacking) cases.
- `smelt smoke` (20 GRPO steps on 0.6B, <5 min, asserts reward slope > 0) must stay green — run it before claiming any trainer change works.
- Benchmarks are reproducible scripts with honest numbers: tokens/s, step wall-clock, `mx.get_peak_memory`, seed-fixed reward curves.
- Long/heavy runs: prefer `--polite` (memory-capped) during the day; full-throughput runs are overnight.

## Status

- 2026-08-02: renamed forge-mlx → **smelt** (repo/package/CLI; local folder name and dated spec/plan files unchanged).
- 2026-08-02: **M0/v0.1 landed.** Single-turn GRPO end-to-end (trainer, rollout engine, format/gsm8k/code-exec rewards, memory envelope, JSONL logging, CLI). `smelt smoke` green (slope +0.0118, peak 1.65GB, 30s). Plan: [docs/superpowers/plans/2026-08-02-m0-single-turn-grpo.md](docs/superpowers/plans/2026-08-02-m0-single-turn-grpo.md).
- 2026-08-02: **Overnight 1.7B GSM8K run done** (300 steps, 3.2h, peak 6.78GB): reward 0.705→0.727 window means, slope ≈ 0 — base model already ~70% on this subset, little GRPO headroom. Full scorecard + honest finding in `benchmarks/README.md`. 4B bench row measured (18.5 tok/s, 3.05GB). mlx-lm-lora matched comparison pending (their dataset loader blocks CLI config selection).
- **Next: M1** — `Env` protocol (`reset/step`), verifiers/Environments-Hub adapter, code-exec environment. Motivated directly by the overnight finding: training reward on easy static datasets saturates; environments + held-out eval are where specialization gains become measurable.
- Tuning facts (measured): lr ≥2e-5 with scale-20 LoRA collapses 0.6B (KL explodes); defaults are lr 1e-5, kl_beta 0.04, grad-norm clip 1.0. Rollout sampling needs temp ≥1.2 on easy prompts or groups are identical (zero advantage).
- Gotcha: iCloud re-applies `UF_HIDDEN` to `.venv` contents, which makes Python skip the editable `.pth` → `chflags -R nohidden .venv` if `import smelt` fails (pytest is immune via `pythonpath = ["src"]`).
- When code lands: run `/graphify` after significant additions so `graphify-out/` stays a current map for future sessions.
