# Zero-Copy Shared Weights: What Unified Memory Dissolves in Agentic RL Post-Training

**smelt technical report · 2026-08-03 · M4 Pro MacBook Pro, 24 GB unified memory · mlx 0.32.0 / mlx-lm 0.31.3**

## Abstract

Every CUDA-based agentic-RL trainer maintains at least two copies of the policy weights —
one in the rollout/inference engine, one in the learner — and pays a per-step engineering
and latency tax to keep them synchronized. On Apple Silicon's unified memory, smelt keeps
**one** 4-bit weight buffer serving three roles simultaneously: the rollout policy
(base + live LoRA), the trainer's frozen base, and the GRPO reference model (same weights,
LoRA scale 0). This is measured, not asserted: the frozen 1.7B base is 0.902 GB, and
loading a literal second copy — the counterfactual a two-engine design pays — costs
exactly +0.902 GB, while the reference forward allocates zero extra weight memory. The
trained artifact rides on a 19 MB LoRA adapter. Consequence: a 300-step multi-turn
(3-turn) GRPO run on Qwen3-1.7B — the `repair-overnight` experiment that produced smelt's
first positive held-out transfer — completed in 5.61 h with a peak of 12.30 GB, inside a
consumer laptop's memory budget, with no weight-sync machinery in the codebase at all.

## 1. The weight-sync tax on CUDA stacks

Separate memory spaces force separate weight copies, and separate copies force
synchronization:

- **verl** organizes training around HybridFlow: rollouts run in a vLLM/SGLang inference
  engine, learning runs in FSDP/Megatron workers, and every policy update must be
  resharded and pushed from learner layout to inference layout before the next rollout
  batch is on-policy. Its agentic-RL docs treat weight resharding between the two engines
  as a first-class subsystem (https://verl.readthedocs.io/en/latest/start/agentic_rl.html).
- **prime-rl** (https://github.com/PrimeIntellect-ai/prime-rl) splits orchestrator,
  trainer, and inference into separate processes with an explicit weight-transfer step
  between trainer and inference engine each update.
- **AgentRL** (https://github.com/THUDM/AgentRL) likewise broadcasts updated weights from
  the training cluster to rollout workers as a distinct pipeline stage.

None of this is incidental complexity — on discrete-GPU clusters it is *required*: the
inference engine's KV-cache-optimized layout and the trainer's sharded layout genuinely
live in different memories. The tax is paid in engineering surface (resharding code,
version skew between engines), in step latency (sync barriers), and in memory (≥2 full
policy copies resident somewhere at all times).

A second, quieter copy hides in the RL algorithm itself: GRPO/PPO-style objectives need a
**reference model** for the KL term. The standard implementation loads it as a separate
frozen model — a third full weight copy.

## 2. How unified memory dissolves it

On Apple Silicon, CPU and GPU address one physical memory. MLX arrays are device-agnostic
buffers; there is no host/device transfer and no reason for an inference engine and a
trainer to hold distinct weight storage. smelt's design (locked in the 2026-08-02 design
spec) exploits this three ways with one QLoRA model object:

```
             ┌──────────────────────────────────────────────┐
             │   ONE weight buffer: 4-bit frozen base       │
             │   + fp16 LoRA (19 MB at 1.7B)                │
             └───────┬──────────────┬───────────────┬───────┘
                     │              │               │
             rollout policy   trainer base    GRPO reference
             (LoRA scale 20)  (frozen, grads  (LoRA scale 0 —
                              on LoRA only)    same buffer)
```

1. **Rollout engine and trainer share the model object.** The M3 batched rollout engine
   (`RolloutEngine`) and the GRPO trainer literally hold the same Python object; a LoRA
   update is visible to the next rollout with no copy, no reshard, no sync step. The
   "weight synchronization" subsystem of CUDA stacks does not exist in this codebase —
   there is nothing to synchronize.

2. **The reference model is free.** The KL reference is the same weights with every LoRA
   scale set to 0 for the duration of one forward pass
   (`src/smelt/trainer.py::adapter_disabled`):

   ```python
   @contextmanager
   def adapter_disabled(model):
       """Free GRPO reference model: same base weights with every LoRA scale set to 0."""
       mods = [m for _, m in model.named_modules() if isinstance(m, LoRALinear)]
       scales = [m.scale for m in mods]
       for m in mods:
           m.scale = 0.0
       try:
           yield
       finally:
           for m, s in zip(mods, scales):
               m.scale = s
   ```

   Because the base is frozen and only scales change, the reference forward reads the
   same buffer. Measured below: zero additional weight allocation.

3. **QLoRA keeps the shared buffer small.** The base is 4-bit quantized (0.902 GB at
   1.7B); optimizer state exists only for the 19 MB adapter. The buffer being shared is
   also the *only* large buffer in the system.

## 3. Measurements

All numbers from `benchmarks/zero_copy_probe.py` (phase snapshots via
`mx.get_active_memory` / `mx.get_peak_memory`, taken after `mx.eval`),
`benchmarks/async_engine_bench.py`, and `runs/repair-overnight/log.jsonl`. Machine:
M4 Pro MacBook Pro, 24 GB, macOS 25.5.

### 3.1 One buffer, three consumers (probe)

| Phase (active GB) | 0.6B | 1.7B |
|---|---|---|
| base + LoRA loaded | 0.323 | 0.920 |
| after policy forward | 0.323 | 1.209* |
| after reference forward (`adapter_disabled`) | 0.323 | 0.920 |
| after loading a second model copy | 0.635 | 1.822 |

\* transient logprob output still live at snapshot time; freed by the next phase.

| Derived | 0.6B | 1.7B |
|---|---|---|
| Frozen 4-bit weight bytes | 0.312 GB | 0.902 GB |
| LoRA trainable bytes | 11.0 MB | 19.0 MB |
| **Second-copy counterfactual delta** | **0.312 GB** | **0.902 GB** |
| Reference-forward weight allocation | 0 | 0 |

The decisive row: the counterfactual delta equals the frozen weight bytes **to the MB** on
both tiers. Every consumer that does not share the buffer costs one full weight copy; a
CUDA-style three-consumer design (inference engine + learner + reference) would hold
~2.7 GB of 1.7B weights where smelt holds 0.9 GB — and at the flagship 4B tier the same
ratio applies against a much tighter 24 GB ceiling.

### 3.2 What sharing enables end-to-end (production run)

The `repair-overnight` experiment (2026-08-02→03; multi-turn code-repair, the first
positive-transfer result in `benchmarks/README.md`): Qwen3-1.7B, 3 turns × 512 tokens,
300 GRPO steps, groups of 4 × batch 2, `grad_microbatch 2` — **5.61 h wall, peak
12.30 GB**, mean 67.5 s/step, 83.9 rollout tok/s (synchronous pre-M3 engine). Rollouts,
gradient recompute, and per-step reference forwards all ran against one weight buffer on
one laptop, overnight, on battery-safe memory margins.

### 3.3 The M3 engine on top (throughput)

Sharing also means the rollout engine can batch without duplicating anything: turn 1 of a
GRPO group decodes all G episodes in lockstep on a KV cache tiled from one prompt prefill
(`benchmarks/async_engine_bench.py`, greedy, 128 tokens):

| Model | G | Sequential tok/s | Batched tok/s | Speedup |
|---|---|---|---|---|
| 0.6B | 4 | 345.4 | 791.5 | 2.29× |
| 0.6B | 8 | 346.1 | 1011.2 | 2.92× |
| 1.7B | 4 | 182.0 | 400.0 | 2.20× |
| 1.7B | 8 | 182.2 | 471.6 | 2.59× |

Correctness gate: batched decode is token-exact against the sequential engine under
greedy decoding, single- and multi-turn (`tests/test_rollout_batched.py`). End-to-end,
`smelt smoke` dropped 29 s → 13 s through the batched path.

## 4. What this report does NOT claim

- **No multi-node story.** Everything here is one machine, one memory. Distributed
  rollouts (M6, JACCL/Thunderbolt) are future work and will reintroduce real transfer
  costs.
- **LoRA-only.** Full fine-tuning would carry optimizer state the size of the model
  (×2–3 in fp32 moments), dwarfing the saved weight copy. The zero-copy win is
  load-bearing *because* training is QLoRA.
- **Frozen quantized base only.** If the base itself trained, rollout-vs-trainer weight
  layouts could diverge again (quantized inference vs fp gradients).
- **"Async" ≠ parallel GPU.** On one GPU, decode and gradient computation never truly
  overlap; smelt's M3 concurrency is batched decode plus parallel *CPU* env sandboxes at
  turn boundaries. A verl-style generate-ahead scheme buys nothing here and was
  deliberately not built.
- **Memory readings are MLX-lazy-aware but allocator-granular.** Snapshots are taken
  after `mx.eval`; `active_gb` includes short-lived outputs (see the 1.7B
  `policy_forward` row) and the allocator's buffer pooling. The counterfactual delta is
  the robust signal, and it lands exactly on the weight-byte count.

## 5. Reproduction

```bash
uv run python benchmarks/zero_copy_probe.py qwen3-1.7b
uv run python benchmarks/zero_copy_probe.py qwen3-0.6b
uv run python benchmarks/async_engine_bench.py qwen3-0.6b qwen3-1.7b
```

Machine: M4 Pro MacBook Pro, 24 GB unified memory, macOS 25.5. Environment: pinned
`uv.lock` (mlx 0.32.0, mlx-lm 0.31.3, Python 3.11). Production-run evidence:
`runs/repair-overnight/log.jsonl` (config hash in `runs/repair-overnight/config.json`).
