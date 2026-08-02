# Benchmarks

Reproducible protocol. Every number here was measured on the reference machine (M4 Pro
MacBook Pro, 24GB unified memory, macOS 25.5) with the pinned `uv.lock` — or is explicitly
marked pending. No cherry-picking: `smelt bench` prints what it prints.

## Protocol

Throughput (format task, group 4, 256 max tokens, temp 1.0, seed 0):

```bash
uv run smelt bench --model qwen3-0.6b --steps 5
uv run smelt bench --model qwen3-1.7b --steps 5
uv run smelt bench --model qwen3-4b --steps 5
```

Reported: rollout `tokens_per_s`, `step_s` wall-clock (steady steps, warmup dropped),
`peak_gb` via `mx.get_peak_memory`.

## Results (2026-08-02, mlx 0.32.0 / mlx-lm 0.31.3)

| Tier | Model | Rollout tok/s | Step wall-clock | Peak memory |
|---|---|---|---|---|
| smoke | Qwen3-0.6B 4-bit | 95.8 | 1.16 s | 1.52 GB |
| dev | Qwen3-1.7B 4-bit | 33.8 | 1.12 s | 1.75 GB |
| flagship | Qwen3-4B 4-bit | 18.5 | 2.05 s | 3.05 GB |

Smoke gate (20 GRPO steps, 0.6B, format reward, seed 7): reward slope **+0.0118**,
peak **1.65 GB**, wall **29 s**. Reproduce with `uv run smelt smoke`.

## Overnight run — 1.7B on GSM8K (2026-08-02, seed 0)

```bash
uv run smelt train --model qwen3-1.7b --reward gsm8k --steps 300 --group 8 --run-name overnight-1.7b
```

Measured: **300 steps in 3.21 h**, mean 38.7 s/step, mean rollout 73.6 tok/s, peak **6.78 GB**
(dev-tier budget is 8 GB — comfortable). Reward: first-25-step mean **0.705** → last-50-step
mean **0.727**; whole-run slope ≈ 0 (curve: `benchmarks/overnight-1.7b-reward.png`).

**Honest finding:** Qwen3-1.7B already solves ~70% of this GSM8K subset zero-shot in the
`<answer>` format, so GRPO had little headroom — the gain is real but marginal, and per-step
means (2 prompts/step) are dominated by question-difficulty noise. Specialization gains at
this tier need a harder task family, a stricter verifier, or a weaker base — exactly what the
M1 environment work enables. A held-out eval split (not just training reward) is the right
metric and lands with M1.

Flagship overnight (4B, `--max-tokens 512`) remains pending; the 4B bench row above confirms
it fits the memory budget with wide margin.

## v0.1 success criteria scorecard

1. `smelt smoke` green < 5 min — **yes** (29 s).
2. Overnight 1.7B GSM8K improvement — **marginal** (0.705 → 0.727; base already ~70%, see above).
3. Peak < 16 GB flagship / < 8 GB dev — **yes** (3.05 GB bench @ 4B; 6.78 GB overnight @ 1.7B).
4. Throughput benchmark vs mlx-lm-lora — **partial** (smelt numbers published; matched
   mlx-lm-lora run pending, see below).
5. README with gap/thesis/constraints — **yes**.

## vs mlx-lm-lora (single-turn GRPO)

mlx-lm-lora (405★) trains GRPO dataset-in/single-turn — no environments, no tool rollouts.
The honest comparison is therefore *single-turn throughput only*, same model + group size:

Status (2026-08-02): attempted. The CLI installs and runs
(`uvx --from mlx-lm-lora python -m mlx_lm_lora.train ...`), but its `--data` loader cannot
select a HF dataset config from the command line — `--data openai/gsm8k` fails with
"Config name is missing. Please pick one among: ['main', 'socratic']", and GRPO group
size / completion length appear to be config-file-only. A *matched* run (same prompts,
group 4, 256 max tokens) therefore needs a locally re-formatted dataset in their schema.
Rather than publish a mismatched number, this stays **pending** with the repro above.

What mlx-lm-lora cannot express at any speed: environment-in-the-loop rewards (M1) and
multi-turn credit assignment (M2) — that gap is the point of smelt, and it is
architectural, not a benchmark delta.
