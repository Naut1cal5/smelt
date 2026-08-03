# smelt

Multi-turn, environment-in-the-loop agentic RL post-training for MLX/Apple Silicon — "the verl for Mac." Specialize 1.5–4B models overnight on consumer hardware via GRPO + QLoRA.

## Hard constraints

- Target machine: M4 Pro MacBook Pro, 24GB unified memory. Training budget ≤16GB peak.
- Model tiers: 0.6B = smoke/CI · 1.7B = dev workhorse · 4B = flagship benchmarks · 8B = SFT-only "heavy" · >8B unsupported.
- QLoRA only (4-bit frozen base + LoRA). Rollouts, trainer base, and GRPO reference share ONE weight copy (zero-copy on unified memory) — this thesis shapes all memory design. Measured evidence: `docs/reports/2026-08-zero-copy-shared-weights.md`.
- No CUDA paths. No Docker requirements. No cloud logging dependencies. Models stay in `~/.cache/huggingface`, never in the repo.

## Conventions

- Python 3.11+, `uv` for env/deps, `ruff` for lint/format, `pytest` for tests.
- Layout: `src/smelt/` (trainer, rollout, envs/, rewards/, memory, log, cli) · `tests/` · `benchmarks/` · `docs/` · `runs/` (gitignored).
- Every reward function is a pure function with unit tests, including adversarial (reward-hacking) cases.
- `smelt smoke` (20 GRPO steps on 0.6B, <5 min, asserts reward slope > 0) must stay green — run it before claiming any trainer change works.
- Benchmarks are reproducible scripts with honest numbers: tokens/s, step wall-clock, `mx.get_peak_memory`, seed-fixed reward curves.
- Long/heavy runs: prefer `--polite` (memory-capped) during the day; full-throughput runs are overnight.

## Status

- 2026-08-02: **M0/v0.1 landed.** Single-turn GRPO end-to-end (trainer, rollout engine, format/gsm8k/code-exec rewards, memory envelope, JSONL logging, CLI). `smelt smoke` green.
- 2026-08-02: **Overnight 1.7B GSM8K run** (300 steps, 3.2h, peak 6.78GB): reward 0.705→0.727, slope ≈ 0 — base model already ~70% on this subset, little GRPO headroom. Full scorecard in `benchmarks/README.md`.
- 2026-08-02: **M1 landed.** `Env` protocol (`reset(seed)/step`); CodeEnv (MBPP, honest 601–974/11–510 train/test split); Environments-Hub adapter (optional `smelt[hub]` extra); `smelt eval` held-out greedy eval.
- 2026-08-02: **Single-turn MBPP experiment — honest no-transfer.** Baseline 0.487 → adapter 0.480 on 50 held-out episodes: training-reward climb was sharpening, not new capability. Analysis in `benchmarks/README.md`.
- 2026-08-02: **M2 landed.** True multi-turn rollouts: token-in-token-out episodes, observation-token masking (`Trajectory.action_mask`), per-turn credit = group-normalized return-to-go. One env path (`get_env`). New `CodeRepairEnv` (`--reward code-repair --max-turns 3`): propose → first failing test + redacted traceback → fix.
- 2026-08-03: **Repair overnight (1.7B, 3-turn) — first positive transfer.** Held-out repair 0.540→**0.693** (24→30/50 solved), one-shot transfer 0.487→**0.593** (21→25/50). Feedback-extraction gap doubled (0.053→0.100). 300 steps, 5.61h, peak 12.30GB. Full scorecard + caveats in `benchmarks/README.md`.
- 2026-08-03: **M3 landed.** Batched group rollouts: turn-1 lockstep decode on a tiled KV cache, parallel env sandboxes at turn boundaries (rlimits in-child — `preexec_fn` is not fork-safe with threads), sequential per-row continuation; `--no-batched-rollouts` escape hatch. Measured ×2.20 @ G=4 / ×2.59 @ G=8 on 1.7B; smoke 29s→13s. Token-exact vs sequential under greedy. Zero-copy report: `docs/reports/2026-08-zero-copy-shared-weights.md`. Gates: 78 tests, smoke green.

## Tuning facts (measured)

- lr ≥2e-5 with scale-20 LoRA collapses 0.6B (KL explodes); defaults are lr 1e-5, kl_beta 0.04, grad-norm clip 1.0.
- Rollout sampling needs temp ≥1.2 on easy prompts or groups are identical (zero advantage).
- Multi-turn memory: full-vocab logits scale with sequence length — use `--grad-microbatch 2` (or less) for 1.7B+ multi-turn runs.
- Code training runs want `--max-tokens 512` (256 truncates MBPP completions mid-fence → honest zeros).

## Gotcha

- iCloud re-applies `UF_HIDDEN` to `.venv` contents, which makes Python skip the editable `.pth` → `chflags -R nohidden .venv` if `import smelt` fails (pytest is immune via `pythonpath = ["src"]`).
