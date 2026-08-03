# Contributing

## Setup

```bash
uv sync                        # Python 3.11+; mlx ≥0.32, mlx-lm ≥0.31
uv run pytest -m "not slow"    # fast suite (no model loads), seconds
uv run pytest                  # + slow tests: real 0.6B episodes on Apple Silicon
uv run ruff check . && uv run ruff format --check .
```

## Ground rules

- **`uv run smelt smoke` must stay green** (20 GRPO steps on 0.6B: reward slope > 0,
  peak < 6 GB, < 5 min). Run it before claiming any trainer or engine change works.
- **Every reward function is a pure function with unit tests, including adversarial
  (reward-hacking) cases.** The hack-resistance tests are the test suite.
- **Benchmarks are reproducible scripts with honest numbers** — tokens/s, step
  wall-clock, `mx.get_peak_memory`, fixed seeds. Negative results are kept, not hidden.
- Memory budget: ≤16 GB peak on the 24 GB reference machine (M4 Pro). Multi-turn runs
  at 1.7B+ want `--grad-microbatch 2`.
- No CUDA paths, no Docker requirements, no cloud logging. Models stay in
  `~/.cache/huggingface`, never in the repo.
- Every new dependency needs a stated reason in the PR description.

## Layout

`src/smelt/` — trainer, rollout, `envs/`, `rewards/`, memory, log, cli ·
`tests/` · `benchmarks/` · `docs/reports/` · `runs/` (gitignored run artifacts).
