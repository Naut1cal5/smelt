"""Batched rollout mechanics. Bookkeeping and cache surgery are model-free;
equivalence tests load 0.6B and are marked slow."""

import mlx.core as mx
import pytest

from smelt.rollout import _Row

EOS = 99


def _drive(row, samples, max_tokens=8):
    """Feed sampled (token, logprob) pairs until the turn ends; return #consumed."""
    for i, (t, lp) in enumerate(samples):
        row.absorb(t, lp, {EOS}, max_tokens)
        if row.turn_over:
            return i + 1
    return len(samples)


def test_row_eos_ends_turn_and_true_len():
    row = _Row(prompt_len=10)
    used = _drive(row, [(1, -0.1), (2, -0.2), (EOS, -0.3)])
    assert used == 3
    assert row.gen_toks == [1, 2, EOS] and row.hit_eos
    assert row.true_len == 10 + 3 - 1  # last sample never fed: L = P + n - 1


def test_row_truncation_at_max_tokens():
    row = _Row(prompt_len=4)
    _drive(row, [(7, -0.5)] * 8, max_tokens=8)
    assert row.turn_over and not row.hit_eos and len(row.gen_toks) == 8
    assert row.true_len == 4 + 8 - 1


def test_row_commit_turn_accumulates_trajectory_fields():
    row = _Row(prompt_len=5)
    _drive(row, [(1, -0.1), (EOS, -0.2)])
    row.commit_turn(turn=0, action="hi", reward=0.25, done=False)
    assert row.last_sample == EOS and row.hit_eos_last  # snapshots for the turn-2 feed
    row.absorb_obs([50, 51], next_turn=1)
    assert row.tokens == [1, EOS, 50, 51]
    assert row.action_mask == [1, 1, 0, 0]
    assert row.turn_ids == [0, 0, 1, 1]
    assert row.logprobs == [-0.1, -0.2, 0.0, 0.0]
    assert row.turn_rewards == [0.25]
    assert not row.done and row.gen_toks == []  # re-armed for next turn
