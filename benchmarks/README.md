# Benchmarks

Reproducible protocol. Every number here was measured on the reference machine (M4 Pro
MacBook Pro, 24GB unified memory, macOS 25.5) with the pinned `uv.lock` — or is explicitly
marked pending. No cherry-picking: `forge bench` prints what it prints.

## Protocol

Throughput (format task, group 4, 256 max tokens, temp 1.0, seed 0):

```bash
uv run forge bench --model qwen3-0.6b --steps 5
uv run forge bench --model qwen3-1.7b --steps 5
uv run forge bench --model qwen3-4b --steps 5
```

Reported: rollout `tokens_per_s`, `step_s` wall-clock (steady steps, warmup dropped),
`peak_gb` via `mx.get_peak_memory`.

## Results (2026-08-02, mlx 0.32.0 / mlx-lm 0.31.3)

| Tier | Model | Rollout tok/s | Step wall-clock | Peak memory |
|---|---|---|---|---|
| smoke | Qwen3-0.6B 4-bit | 95.8 | 1.16 s | 1.52 GB |
| dev | Qwen3-1.7B 4-bit | 33.8 | 1.12 s | 1.75 GB |
| flagship | Qwen3-4B 4-bit | *pending* | *pending* | *pending* |

Smoke gate (20 GRPO steps, 0.6B, format reward, seed 7): reward slope **+0.0118**,
peak **1.65 GB**, wall **29 s**. Reproduce with `uv run forge smoke`.

## Overnight flagship run (pending)

```bash
uv run forge train --model qwen3-4b --reward gsm8k --steps 300 --group 8 \
  --max-tokens 512 --run-name overnight-4b
uv run --extra plot python benchmarks/plot.py runs/overnight-4b
```

Success criterion: measurable reward improvement on GSM8K-subset, reproducible with the
fixed seed, peak < 16 GB. Daytime variant: add `--polite` (8 GB cap, group 4, batch 1).

## vs mlx-lm-lora (single-turn GRPO)

mlx-lm-lora (405★) trains GRPO dataset-in/single-turn — no environments, no tool rollouts.
The honest comparison is therefore *single-turn throughput only*, same model + group size:

```bash
uvx --from mlx-lm-lora mlx_lm_lora.train --model mlx-community/Qwen3-1.7B-4bit \
  --train-mode grpo --group-size 4 --max-completion-length 256 ...
```

Numbers to fill after a matched run: tokens/s and step wall-clock at 1.7B, group 4,
256 max tokens. What mlx-lm-lora cannot express at any speed: environment-in-the-loop
rewards (M1) and multi-turn credit assignment (M2) — that gap is the point of forge-mlx,
and it is architectural, not a benchmark delta.
