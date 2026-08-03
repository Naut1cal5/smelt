"""GRPO trainer: QLoRA on a 4-bit frozen base; reference = same weights with adapter scale 0."""

from __future__ import annotations

import mlx.core as mx

# ---------------- pure math (unit-tested, model-free) ----------------


def token_advantages(
    turn_rewards: list[float],
    turn_ids: list[int],
    group_mean: float,
    group_std: float,
    eps: float = 1e-4,
) -> list[float]:
    """Per-token advantage: group-normalized return-to-go of the token's turn.

    group_mean/std are over the group's episode returns. Terminal-only rewards make
    every turn's return-to-go equal the episode return, so this reduces exactly to
    the v0.1 GRPO broadcast. Design note: episode-level baseline for every turn;
    turn-indexed baselines only if a dense-reward env shows early/late imbalance.
    """
    rtg, acc = [0.0] * len(turn_rewards), 0.0
    for t in range(len(turn_rewards) - 1, -1, -1):
        acc += turn_rewards[t]
        rtg[t] = acc
    return [(rtg[t] - group_mean) / (group_std + eps) for t in turn_ids]


def grpo_loss(new_logp, old_logp, ref_logp, advantages, mask, clip_eps: float, kl_beta: float):
    """Token-mean clipped PG + k3 KL to reference. logp/mask/advantages: [B, T].

    Also returns the max masked importance ratio — the loss-spike diagnostic:
    spikes with a huge ratio_max are old-vs-new policy divergence on rare tokens
    (clip handles the gradient; the raw PG term still inflates the logged loss)."""
    adv = advantages  # per-token; constant rows reproduce the v0.1 broadcast
    ratio = mx.exp(new_logp - old_logp)
    pg = -mx.minimum(ratio * adv, mx.clip(ratio, 1 - clip_eps, 1 + clip_eps) * adv)
    kl = mx.exp(ref_logp - new_logp) - (ref_logp - new_logp) - 1
    denom = mx.maximum(mask.sum(), 1)
    loss = ((pg + kl_beta * kl) * mask).sum() / denom
    kl_mean = (kl * mask).sum() / denom
    ratio_max = (ratio * mask).max()
    return loss, kl_mean, ratio_max


def sample_nondegenerate(sample, max_resamples: int):
    """DAPO-style degenerate-group filter: a group whose episode returns are all
    identical has zero advantage and contributes nothing to the gradient. Draw
    again (fresh episode seed) up to max_resamples times; keep the last draw if
    the budget runs out, so a step never blocks on an all-easy/all-hard pocket."""
    g = sample()
    n = 0
    while n < max_resamples and len({t.reward for t in g.trajectories}) == 1:
        g = sample()
        n += 1
    return g, n


# ---------------- model plumbing ----------------

import hashlib
import json
import random
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

MODELS = {
    "qwen3-0.6b": "mlx-community/Qwen3-0.6B-4bit",  # smoke/CI
    "qwen3-1.7b": "mlx-community/Qwen3-1.7B-4bit",  # dev workhorse
    "qwen3-4b": "mlx-community/Qwen3-4B-4bit",  # flagship benchmarks
}  # 8B is SFT-only per spec; no SFT trainer in v0.1, so no 8B entry.


@dataclass
class TrainConfig:
    model: str = "qwen3-1.7b"
    task: str = "gsm8k"
    steps: int = 100
    group: int = 4  # G completions per prompt
    batch: int = 2  # prompts per step
    max_tokens: int = 256  # per-turn generation cap
    max_turns: int = 1  # episode turn cap; >1 enables multi-turn envs (M2)
    temperature: float = 1.0
    top_p: float = 1.0
    lr: float = 1e-5  # >=2e-5 destabilized 0.6B in smoke tuning; scale-20 LoRA amplifies steps
    kl_beta: float = 0.04
    clip_eps: float = 0.2
    seed: int = 0
    grad_microbatch: int = 4  # sequences per gradient forward; bounds logits memory
    batched_rollouts: bool = True  # M3: lockstep turn-1 group decode + parallel env stepping
    dynamic_sampling: bool = False  # DAPO-style: resample zero-advantage (saturated) groups
    lora_rank: int = 8
    lora_layers: int = 16
    grad_checkpoint: bool = True
    checkpoint_every: int = 25
    memory_limit_gb: float = 16.0
    n_examples: int = 512
    run_name: str | None = None
    resume: str | None = None

    def config_hash(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:8]


def load_model(cfg: TrainConfig):
    from mlx_lm import load
    from mlx_lm.tuner.utils import linear_to_lora_layers

    model, tokenizer = load(MODELS.get(cfg.model, cfg.model))
    model.freeze()
    linear_to_lora_layers(
        model, cfg.lora_layers, {"rank": cfg.lora_rank, "scale": 20.0, "dropout": 0.0}
    )
    return model, tokenizer


@contextmanager
def adapter_disabled(model):
    """Free GRPO reference model: same base weights with every LoRA scale set to 0.

    Scales are python floats baked into the graph at build time, so callers must
    mx.eval() anything built inside this context before it exits.
    """
    from mlx_lm.tuner.lora import LoRALinear

    mods = [m for _, m in model.named_modules() if isinstance(m, LoRALinear)]
    scales = [m.scale for m in mods]
    for m in mods:
        m.scale = 0.0
    try:
        yield
    finally:
        for m, s in zip(mods, scales):
            m.scale = s


def sequence_logprobs(model, tokens: mx.array) -> mx.array:
    """Per-token logprobs of tokens[:, 1:] under the model. fp32 softmax for stable KL.

    Memory note: full-vocab logits are materialized; chunk the lm_head if flagship
    runs OOM.
    """
    logits = model(tokens[:, :-1]).astype(mx.float32)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    return mx.take_along_axis(logp, tokens[:, 1:, None], axis=-1).squeeze(-1)


def pad_batch(prompt_tokens: list[int], trajs, pad_id: int, advantages: list[list[float]]):
    """Pad a group slice to a [B, W] token batch; per-target-position old-logprob, train
    mask, and advantage rows come from each trajectory's own action_mask/turn structure.
    Completion token j (seq index pl+j) is predicted at target position pl-1+j."""
    seqs = [prompt_tokens + t.tokens for t in trajs]
    width = max(len(s) for s in seqs)
    tokens = mx.array([s + [pad_id] * (width - len(s)) for s in seqs])
    pl = len(prompt_tokens)
    old_rows, mask_rows, adv_rows = [], [], []
    for t, adv in zip(trajs, advantages):
        old = [0.0] * (width - 1)
        m = [0.0] * (width - 1)
        a = [0.0] * (width - 1)
        for j, (am, lp, ad) in enumerate(zip(t.action_mask, t.logprobs, adv)):
            old[pl - 1 + j] = lp
            m[pl - 1 + j] = float(am)
            a[pl - 1 + j] = ad
        old_rows.append(old)
        mask_rows.append(m)
        adv_rows.append(a)
    return tokens, mx.array(old_rows), mx.array(mask_rows), mx.array(adv_rows)


def make_loss_fn(cfg: TrainConfig):
    def loss_fn(model, tokens, old_lp, ref_lp, adv, mask):
        new_lp = sequence_logprobs(model, tokens)
        return grpo_loss(new_lp, old_lp, ref_lp, adv, mask, cfg.clip_eps, cfg.kl_beta)

    return loss_fn


def train_step(model, optimizer, loss_and_grad, groups, cfg: TrainConfig, pad_id: int):
    import mlx.optimizers as optim
    from mlx.utils import tree_map

    total_grads, n_micro = None, 0
    loss_sum = kl_sum = ratio_max = 0.0
    for g in groups:
        returns = [t.reward for t in g.trajectories]
        gmean = sum(returns) / len(returns)
        gstd = (sum((r - gmean) ** 2 for r in returns) / len(returns)) ** 0.5
        advs = [token_advantages(t.turn_rewards, t.turn_ids, gmean, gstd) for t in g.trajectories]
        for s in range(0, len(g.trajectories), cfg.grad_microbatch):
            trajs = g.trajectories[s : s + cfg.grad_microbatch]
            tokens, old_lp, mask, adv = pad_batch(
                g.prompt_tokens, trajs, pad_id, advs[s : s + cfg.grad_microbatch]
            )
            with adapter_disabled(model):
                ref_lp = sequence_logprobs(model, tokens)
                mx.eval(ref_lp)
            (loss, kl, rmax), grads = loss_and_grad(model, tokens, old_lp, ref_lp, adv, mask)
            total_grads = grads if total_grads is None else tree_map(mx.add, total_grads, grads)
            mx.eval(total_grads)
            loss_sum += loss.item()
            kl_sum += kl.item()
            ratio_max = max(ratio_max, rmax.item())
            n_micro += 1
    total_grads = tree_map(lambda x: x / n_micro, total_grads)
    total_grads, _ = optim.clip_grad_norm(total_grads, max_norm=1.0)
    optimizer.update(model, total_grads)
    mx.eval(model.trainable_parameters(), optimizer.state)
    return {"loss": loss_sum / n_micro, "kl": kl_sum / n_micro, "ratio_max": ratio_max}


def save_checkpoint(run_dir: Path, model, optimizer, step: int) -> None:
    from mlx.utils import tree_flatten

    mx.save_safetensors(
        str(run_dir / "adapter.safetensors"), dict(tree_flatten(model.trainable_parameters()))
    )
    try:
        mx.save_safetensors(
            str(run_dir / "optimizer.safetensors"), dict(tree_flatten(optimizer.state))
        )
    except Exception:  # noqa: BLE001, S110 — best-effort save; adapter+step always land
        pass  # optimizer resume is best-effort by design; adapter + step always land
    (run_dir / "state.json").write_text(json.dumps({"step": step}))


def load_checkpoint(run_dir: Path, model, optimizer) -> int:
    from mlx.utils import tree_unflatten

    model.update(tree_unflatten(list(mx.load(str(run_dir / "adapter.safetensors")).items())))
    opt_file = run_dir / "optimizer.safetensors"
    if opt_file.exists():
        try:
            optimizer.state = tree_unflatten(list(mx.load(str(opt_file)).items()))
        except Exception:  # noqa: BLE001 — any restore failure degrades to fresh optimizer
            print("warning: optimizer state not restorable; resuming with fresh optimizer")
    return json.loads((run_dir / "state.json").read_text())["step"]


def train(cfg: TrainConfig) -> Path:
    import mlx.optimizers as optim
    from mlx import nn

    from smelt import log as flog
    from smelt import memory
    from smelt.envs import get_env
    from smelt.rollout import RolloutEngine

    memory.setup(cfg.memory_limit_gb)
    mx.random.seed(cfg.seed)
    model, tokenizer = load_model(cfg)
    if cfg.grad_checkpoint:
        from mlx_lm.tuner.trainer import grad_checkpoint

        grad_checkpoint(model.layers[0])

    run_dir = (
        Path(cfg.resume)
        if cfg.resume
        else (Path("runs") / (cfg.run_name or time.strftime("%Y%m%d-%H%M%S")))
    )
    optimizer = optim.Adam(learning_rate=cfg.lr)
    start_step = load_checkpoint(run_dir, model, optimizer) if cfg.resume else 0

    envs = [
        get_env(cfg.task, split="train", n_examples=cfg.n_examples, seed=cfg.seed)
        for _ in range(cfg.group if cfg.batched_rollouts else 1)
    ]
    env = envs[0]
    engine = RolloutEngine(model, tokenizer, cfg.max_tokens, cfg.temperature, cfg.top_p)
    loss_and_grad = nn.value_and_grad(model, make_loss_fn(cfg))
    pad_id = tokenizer.eos_token_id
    logger = flog.RunLogger(run_dir)
    (run_dir / "config.json").write_text(
        json.dumps(asdict(cfg) | {"hash": cfg.config_hash()}, indent=2)
    )

    group_size = cfg.group  # may be halved once by the OOM policy, loudly

    for step in range(start_step, cfg.steps):
        mx.random.seed(cfg.seed * 100003 + step)
        t0 = time.time()

        def run_step(step=step):
            # rng is rebuilt per attempt so an OOM retry replays the same seed
            # sequence; the non-dynamic path draws the exact seeds it always did.
            rng = random.Random(cfg.seed + step)

            def sample_group(s):
                if cfg.batched_rollouts:
                    return engine.rollout_episode_group_batched(envs[:group_size], s, cfg.max_turns)
                return engine.rollout_episode_group(env, s, group_size, cfg.max_turns)

            groups, resampled = [], 0
            for _ in range(cfg.batch):
                if cfg.dynamic_sampling:
                    g, n = sample_nondegenerate(
                        lambda: sample_group(rng.randrange(1 << 31)), max_resamples=3
                    )
                    resampled += n
                else:
                    g = sample_group(rng.randrange(1 << 31))
                groups.append(g)
            tg = time.time()
            metrics = train_step(model, optimizer, loss_and_grad, groups, cfg, pad_id)
            metrics |= {
                "decode_s": sum(g.decode_s for g in groups),
                "env_s": sum(g.env_s for g in groups),
                "grad_s": time.time() - tg,
                "resampled": resampled,
            }
            return groups, metrics

        def shrink():
            nonlocal group_size
            group_size = max(2, group_size // 2)
            print(f"!! OOM: halving group size to {group_size} for the rest of the run")

        groups, metrics = memory.with_oom_retry(run_step, shrink)
        gen_tokens = sum(len(t.tokens) for g in groups for t in g.trajectories)
        rewards = [t.reward for g in groups for t in g.trajectories]
        n = len(rewards)
        mean = sum(rewards) / n
        std = (sum((r - mean) ** 2 for r in rewards) / n) ** 0.5
        step_s = time.time() - t0
        turns = [len(t.turn_rewards) for g in groups for t in g.trajectories]
        logger.log(
            step,
            reward_mean=mean,
            reward_std=std,
            **metrics,
            turns_mean=sum(turns) / len(turns),
            tokens_per_s=gen_tokens / step_s,
            step_s=step_s,
            peak_gb=memory.peak_gb(),
            group=group_size,
        )
        if (step + 1) % cfg.checkpoint_every == 0:
            save_checkpoint(run_dir, model, optimizer, step + 1)

    save_checkpoint(run_dir, model, optimizer, cfg.steps)
    means = [r["reward_mean"] for r in flog.read_run(run_dir)]
    print(f"reward curve: {flog.sparkline(means)}")
    logger.close()
    return run_dir
