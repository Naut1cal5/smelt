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

## Overnight run — 1.7B on MBPP code-exec, held-out before/after (2026-08-02, seed 0)

First specialization experiment with the M1 held-out protocol: greedy eval on the same 50
held-out MBPP episodes (test split 11–510, episode seeds `0..49`) before and after training.

```bash
uv run smelt eval  --env code --model qwen3-1.7b --episodes 50            # before
uv run smelt train --reward code --model qwen3-1.7b --max-tokens 512 \
                   --steps 300 --run-name code-overnight                  # 300 steps
uv run smelt eval  --env code --model qwen3-1.7b --episodes 50 \
                   --adapter runs/code-overnight                          # after
```

Training measured: **300 steps in 2.45 h**, peak **10.28 GB** (16 GB budget), sampled
training reward first-10-step mean **0.388** → last-10-step mean **0.621** (temp 1.0,
group 4 × batch 2; curve: `benchmarks/code-overnight-reward.png`).

Held-out result (the metric that counts):

| | reward mean (50 eps) | fully solved |
|---|---|---|
| base, greedy | **0.487** | 21/50 |
| + code-overnight adapter, greedy | **0.480** | 21/50 |

Per-episode: 4 improved, 4 regressed, 42 unchanged.

**Honest finding:** the training-reward climb did not transfer. What 300 GRPO steps bought
here is *sharpening* — the sampled (temp 1.0) policy on training problems moved toward the
model's greedy mode — not new held-out capability (greedy pass rate unchanged, 21/50).
Consistent with the small data budget (300 steps × 8 completions ≈ 2.4k episodes over 374
train problems) and with GRPO's known tendency to concentrate probability on already-likely
solutions. The single-turn task also caps what "specialization" can mean: the model never
sees its own failures. That is precisely the M2 bet — multi-turn repair (propose → run
tests → fix) gives the policy a trainable skill the base model demonstrably lacks, instead
of re-weighting one-shot sampling. Raw logs: `runs/eval-code-baseline.log`,
`runs/eval-code-adapter.log`, `runs/code-overnight/log.jsonl`.

## Overnight run — 1.7B multi-turn code-repair, held-out before/after (2026-08-02→03, seed 0)

First **multi-turn** specialization experiment (M2 machinery): propose → first failing test +
redacted traceback → fix, up to 3 turns, per-turn reward = pass-fraction delta.

```bash
uv run smelt eval  --env code-repair --model qwen3-1.7b --episodes 50 --max-turns 3   # before
uv run smelt train --reward code-repair --model qwen3-1.7b --max-turns 3 \
                   --max-tokens 512 --steps 300 --grad-microbatch 2 \
                   --run-name repair-overnight                                        # 300 steps
uv run smelt eval  --env code-repair --model qwen3-1.7b --episodes 50 --max-turns 3 \
                   --adapter runs/repair-overnight                                    # after
uv run smelt eval  --env code --model qwen3-1.7b --episodes 50 \
                   --adapter runs/repair-overnight                                    # transfer
```

Training measured: **300 steps in 5.61 h**, mean 67.5 s/step, mean rollout 83.9 tok/s, peak
**12.30 GB** (16 GB budget; `--grad-microbatch 2`). Sampled training reward rose from 0.463
(first-10 mean) to a ~0.61 plateau by ~step 15 and stayed flat thereafter (whole-run slope
≈ 0) — the interesting movement happened on held-out episodes, not the training curve.

Held-out results (same 50 test-split episodes, seeds `0..49`, greedy):

| | reward mean (50 eps) | fully solved | turns mean |
|---|---|---|---|
| repair 3-turn, base | **0.540** | 24/50 | 2.10 |
| repair 3-turn, + adapter | **0.693** | 30/50 | 1.94 |
| one-shot, base (M1 protocol) | **0.487** | 21/50 | 1 |
| one-shot, + repair adapter | **0.593** | 25/50 | 1 |

Per-episode (repair): 12 improved, 2 regressed, 36 unchanged. Per-episode (one-shot
transfer): 11 improved, 3 regressed, 36 unchanged.

**Honest finding — first positive transfer.** Multi-turn repair training moved held-out
capability (+0.153 on the trained task), where single-turn training on the *same problems*
moved nothing (0.487 → 0.480 above). And it decomposes: the repair adapter is also better
one-shot (+0.107 — repair training improved proposals, which single-turn GRPO failed to do),
*and* it extracts roughly twice the value from test feedback (repair-minus-one-shot gap:
base 0.053 → adapter 0.100). Caveats stated plainly: one seed, one model tier, 50 episodes,
greedy-only eval, MBPP only; the training-reward plateau by step ~15 suggests a shorter run
might buy most of this — untested. Raw logs: `runs/eval-repair-baseline.log`,
`runs/eval-repair-adapter.log`, `runs/eval-code-repair-adapter.log`,
`runs/repair-overnight/log.jsonl`.

## M3 async engine — sequential vs batched rollouts (2026-08-03)

Batched turn-1 group decode (lockstep [G,1] forwards on a tiled KV cache) + parallel env
sandboxes at turn boundaries. Greedy, 128 max tokens, same prompt, one process, warm
weights; ScriptEnv keeps env.step ~0 so this isolates decode throughput.

```bash
uv run python benchmarks/async_engine_bench.py qwen3-0.6b qwen3-1.7b
```

| Model | Group | Sequential tok/s | Batched tok/s | Speedup |
|---|---|---|---|---|
| Qwen3-0.6B 4-bit | 2 | 342.4 | 525.4 | 1.53× |
| Qwen3-0.6B 4-bit | 4 | 345.4 | 791.5 | **2.29×** |
| Qwen3-0.6B 4-bit | 8 | 346.1 | 1011.2 | 2.92× |
| Qwen3-1.7B 4-bit | 2 | 179.9 | 290.5 | 1.61× |
| Qwen3-1.7B 4-bit | 4 | 182.0 | 400.0 | **2.20×** |
| Qwen3-1.7B 4-bit | 8 | 182.2 | 471.6 | 2.59× |

Sub-linear in G as expected: per-iteration Python/sampling overhead plus rows finishing at
different lengths (finished rows pad until the last row ends). End-to-end: `smelt smoke`
wall dropped 29 s → **13 s** through the batched path (same gate, slope +0.0069, peak
1.21 GB). Correctness gate: batched decode is token-exact vs the sequential engine under
greedy, single- and multi-turn (`tests/test_rollout_batched.py`). Step-time before/after
on a real training config: next section.

## Post-M3 soak — repair config re-run on the batched engine (2026-08-03)

Same command as the repair overnight above (`--reward code-repair --model qwen3-1.7b
--max-turns 3 --max-tokens 512 --steps 300 --grad-microbatch 2`), run name
`repair-m3-soak`. Two questions: (1) what does the batched engine buy end-to-end on a
real training config, and (2) does the repair/transfer result replicate?

**End-to-end step time** (300 steps each, identical config, same machine):

| | pre-M3 sequential (`repair-overnight`) | batched (`repair-m3-soak`) |
|---|---|---|
| wall clock, 300 steps | 5.61 h | **4.96 h** |
| step_s mean / median | 67.5 / 66.7 | **59.7 / 57.8** |
| rollout tok/s mean | 83.9 | **106.9** (+27%) |
| peak memory | 12.30 GB | 12.31 GB |

Breakdown (mean / median, new fields — the pre-M3 log predates them): decode 38.2 / 37.3 s,
env 0.93 / 0.46 s, grad 20.6 / 20.1 s; the three sum to the step time. **Why ×1.13 end-to-end
when the engine bench shows ×2.20 at G=4:** Amdahl. The gradient pass (~35% of the step) is
untouched by M3; batching applies only to turn-1 lockstep decode, and multi-turn episodes
spend most decode in the per-row continuation path; the bench isolated turn-1 greedy decode
at 128 tokens with a no-op env. The parallel-sandbox change did land fully: env time is
under 1 s/step. Soak health: 300/300 steps, zero engine errors, flat 12.31 GB, KL mean
0.061 (max 0.181), 20% saturated steps — statistically indistinguishable from the
sequential run (0.066 / 0.186 / 21%). Sporadic large loss values on hard batches appear in
both runs (33 vs 41 steps with |loss| > 10; grad-norm clip keeps them from destabilizing
KL) — a property of the objective, not the engine.

**Replication of the repair/transfer result — honest miss on magnitude.** Same 50 held-out
episodes, same protocol as above:

| | reward mean (50 eps) | fully solved | turns mean |
|---|---|---|---|
| repair 3-turn, base | 0.540 | 24/50 | 2.10 |
| repair 3-turn, + `repair-overnight` adapter (pre-M3) | 0.693 | 30/50 | 1.94 |
| repair 3-turn, + `repair-m3-soak` adapter | **0.587** | 25/50 | 2.10 |
| one-shot, base | 0.487 | 21/50 | 1 |
| one-shot, + `repair-overnight` adapter (pre-M3) | 0.593 | 25/50 | 1 |
| one-shot, + `repair-m3-soak` adapter | **0.493** | 21/50 | 1 |

The trained-task gain replicates in direction but not size (+0.047 vs +0.153), and the
one-shot transfer does not replicate (+0.007 vs +0.107). The two runs are independent
draws — the batched engine consumes the RNG stream differently, so identical seeds still
produce different sampled trajectories. Conclusion we stand behind: 300-step multi-turn
repair training on 1.7B reliably improves the trained task by *some* margin, but the
+0.15/+0.11 numbers above are the better half of (at least) two runs, and the transfer
claim is 1-for-2. More seeds are the only cure. Raw logs:
`runs/repair-m3-soak/log.jsonl`, `runs/eval-repair-m3-soak.log`,
`runs/eval-code-m3-soak.log`.

## 3-seed effect-size distribution (2026-08-03)

The cure, administered: seeds 1/2/3 × **100 steps** (chosen on the plateau-by-step-15
hypothesis), same repair config at G=4, each evaluated on the same 50 held-out episodes.
All five runs to date:

| Run | Steps | Repair (base 0.540) | Δ | One-shot (base 0.487) | Δ |
|---|---|---|---|---|---|
| `repair-overnight` (seed 0, sequential) | 300 | 0.693 | +0.153 | 0.593 | +0.107 |
| `repair-m3-soak` (seed 0, batched) | 300 | 0.587 | +0.047 | 0.493 | +0.007 |
| `repair-seed1` | 100 | 0.520 | −0.020 | 0.527 | +0.040 |
| `repair-seed2` | 100 | 0.693 | +0.153 | 0.540 | +0.053 |
| `repair-seed3` | 100 | 0.533 | −0.007 | 0.520 | +0.033 |

Two honest findings that invert the story the first two runs told:

1. **The trained-task gain is high-variance and unreliable**: Δ ∈ {−0.020, −0.007, +0.047,
   +0.153, +0.153}, mean +0.065, median +0.047 — two big winners, three ≈ zero. At 100
   steps the median is ≈ 0, so the headline +0.153 is a best-case draw, not the expected
   value of an overnight.
2. **The transfer gain is small but *consistent***: Δ ∈ {+0.007, +0.033, +0.040, +0.053,
   +0.107}, mean +0.048, **positive in 5 of 5 runs** (one-sided sign test p ≈ 0.03). The
   effect the soak replication appeared to kill is actually the more dependable one —
   repair training reliably buys a few points of one-shot ability, and occasionally a lot
   of repair ability.

Caveats: the 100-vs-300-step confound is real — both 300-step runs beat two of three
100-step runs on the trained task, which *weakens* the plateau hypothesis (held-out gains
may keep accruing after the training-reward curve flattens). `ratio_max` (new diagnostic)
stayed ≤ ~2 throughout all three runs — loss spikes are advantage-magnitude artifacts,
not ratio explosions. Peaks 12.22/12.29/12.10 GB.

**Decision-gate outcome** (set before the experiment): the repair gain does not reliably
clear +0.05, so the next investment is the task/reward signal (harder envs, curriculum,
the hardened reward layer), not engine surgery. Raw: `runs/repair-seed{1,2,3}/log.jsonl`,
`runs/eval-{repair,code}-seed{1,2,3}.log`.

## Dynamic-sampling A/B — negative result (2026-08-04)

Seed-matched A/B of `--dynamic-sampling` (DAPO-style resampling of saturated
zero-advantage groups, up to 3 tries): reran seeds 1/2/3 × 100 steps with the flag ON,
everything else identical to the 3-seed baseline above; same 50-episode held-out evals.

| seed | repair (no DS) | repair (DS) | Δ | one-shot (no DS) | one-shot (DS) | Δ |
|---|---|---|---|---|---|---|
| 1 | 0.520 | 0.593 | +0.073 | 0.527 | 0.547 | +0.020 |
| 2 | 0.693 | 0.487 | **−0.207** | 0.540 | 0.453 | −0.087 |
| 3 | 0.533 | 0.580 | +0.047 | 0.520 | 0.527 | +0.007 |

- **The feature was active, so the A/B is informative**: `resampled > 0` on 85–90% of
  steps in every run (mean ≈ 2.5 resamples/step, max 6).
- **It did not help**: repair Δ mean −0.029 (median +0.047), one-shot Δ mean −0.020
  (median +0.007) — the deltas sit inside the seed-noise band established above, and
  the largest single effect is a big loss (seed 2, whose no-DS draw was a lottery
  winner at 0.693).
- **It costs ~2× wall-clock for the same step count**: mean step 105–108s (DS) vs
  46–58s (baseline); per equal *compute* DS is strictly worse here. (Step times were
  nearly identical across all three DS runs, including two on an otherwise idle
  machine — the cost is the extra rollouts, not background load.)
- Notable: DS seed-2 one-shot (0.453) landed *below base* (0.487) — the first negative
  transfer delta in the project (previously positive 5/5). One more reason to treat
  small per-seed transfer deltas as noise-dominated at n=1.

**Conclusion**: keep `--dynamic-sampling` default OFF; reclaiming saturated steps does
not buy held-out reward on repair at this scale and doubles step time. Consistent with
the decision-gate outcome above: the frontier is the task/reward signal, not trainer
mechanics. Runs: peaks 12.29/12.29/12.26 GB, zero engine errors, watchdog never fired.
Raw: `runs/repair-ds-seed{1,2,3}/log.jsonl`, `runs/eval-{repair,code}-repair-ds-seed{1,2,3}.log`,
`runs/phase0-orchestrator.log`.

## G=8 single-run comparison — indicative only, n=1 (2026-08-04)

One dedicated G=8 run (`repair-g8-s1`: `--group 8`, seed 1, no DS, otherwise the seed
config) vs the G=4 seed distribution. **Single draw — anecdote, not a claim.**

| | repair (held-out) | one-shot |
|---|---|---|
| G=4 seeds {1,2,3} | 0.520 / 0.693 / 0.533 | 0.527 / 0.540 / 0.520 |
| base | 0.540 | 0.487 |
| `repair-g8-s1` (n=1) | 0.540 | **0.420** |

Repair lands at base, inside the G=4 spread; one-shot lands *below* base and below the
entire G=4 spread. Nothing here motivates spending nights on more G=8 seeds. Memory
surprise: peak 12.31GB — the probe's 13–14GB projection never materialized over 100
steps (the probe extrapolated from early-step growth that plateaus). Step time ≈2×
G=4 as expected. Raw: `runs/repair-g8-s1/log.jsonl`, `runs/eval-{repair,code}-repair-g8-s1.log`.

## Zero-copy shared weights — measured (2026-08-03)

One 4-bit weight buffer serves rollout policy, trainer base, and GRPO reference
(adapter scale 0). The probe snapshots memory per phase, then loads a literal second
model copy — the counterfactual any two-engine (separate rollout/learner) design pays.

```bash
uv run python benchmarks/zero_copy_probe.py qwen3-1.7b
```

| | 0.6B | 1.7B |
|---|---|---|
| Frozen 4-bit weights | 0.312 GB | 0.902 GB |
| LoRA trainable | 11.0 MB | 19.0 MB |
| Reference-forward extra weight memory | **0** (active returns to load baseline) | **0** |
| Second-copy counterfactual delta | **0.312 GB** | **0.902 GB** |

`counterfactual_delta_gb == frozen_weights_gb` to the MB on both tiers: every weight
consumer that is *not* shared costs one full weight copy; smelt pays that zero times.
Full analysis: `docs/reports/2026-08-zero-copy-shared-weights.md`.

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
