"""GRPO trainer: QLoRA on a 4-bit frozen base; reference = same weights with adapter scale 0."""

from __future__ import annotations

import mlx.core as mx

# ---------------- pure math (unit-tested, model-free) ----------------


def group_advantages(rewards: mx.array, group_size: int, eps: float = 1e-4) -> mx.array:
    """Group-relative advantages: (r - group mean) / (group std + eps). rewards: [N]."""
    r = rewards.reshape(-1, group_size)
    adv = (r - r.mean(axis=1, keepdims=True)) / (r.std(axis=1, keepdims=True) + eps)
    return adv.reshape(-1)


def completion_mask(prompt_lens: list[int], seq_lens: list[int], width: int) -> mx.array:
    """Mask over target positions (tokens[:, 1:]) selecting completion tokens only."""
    pos = mx.arange(width)[None, :]
    pl = mx.array(prompt_lens)[:, None]
    sl = mx.array(seq_lens)[:, None]
    return ((pos >= pl - 1) & (pos < sl - 1)).astype(mx.float32)


def grpo_loss(new_logp, old_logp, ref_logp, advantages, mask, clip_eps: float, kl_beta: float):
    """Token-mean clipped PG + k3 KL to reference. logp/mask: [B, T]; advantages: [B]."""
    adv = advantages[:, None]
    ratio = mx.exp(new_logp - old_logp)
    pg = -mx.minimum(ratio * adv, mx.clip(ratio, 1 - clip_eps, 1 + clip_eps) * adv)
    kl = mx.exp(ref_logp - new_logp) - (ref_logp - new_logp) - 1
    denom = mx.maximum(mask.sum(), 1)
    loss = ((pg + kl_beta * kl) * mask).sum() / denom
    kl_mean = (kl * mask).sum() / denom
    return loss, kl_mean
