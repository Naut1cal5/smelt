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


def _filled_cache(B, H, T, D, layers=2):
    from mlx_lm.models.cache import KVCache

    caches, per_layer = [], []
    for _ in range(layers):
        c = KVCache()
        k = mx.random.normal((B, H, T, D))
        v = mx.random.normal((B, H, T, D))
        c.update_and_fetch(k, v)
        caches.append(c)
        per_layer.append((k, v))
    return caches, per_layer


def test_tile_cache_replicates_rows_and_offset():
    from smelt.rollout import tile_cache

    caches, per_layer = _filled_cache(B=1, H=2, T=5, D=4)
    tiled = tile_cache(caches, group=3)
    for t, (k, v) in zip(tiled, per_layer):
        assert t.offset == 5
        for r in range(3):
            assert mx.allclose(t.keys[r : r + 1, :, :5, :], k).item()
            assert mx.allclose(t.values[r : r + 1, :, :5, :], v).item()


def test_slice_cache_extracts_row_at_true_length():
    from smelt.rollout import slice_cache, tile_cache

    caches, per_layer = _filled_cache(B=1, H=2, T=6, D=4)
    tiled = tile_cache(caches, group=2)
    # rows diverge: write junk into row 1's tail to prove slicing drops it
    for t in tiled:
        t.keys[1:2, :, 4:, :] = mx.zeros_like(t.keys[1:2, :, 4:, :])
    row1 = slice_cache(tiled, row=1, length=4)
    for s, (k, _) in zip(row1, per_layer):
        assert s.offset == 4 and s.keys.shape[0] == 1
        assert mx.allclose(s.keys[..., :4, :], k[..., :4, :]).item()


def test_sample_batch_greedy_picks_argmax_and_logprob():
    from mlx_lm.sample_utils import make_sampler

    from smelt.rollout import sample_batch

    logits = mx.array([[0.0, 2.0, 1.0], [3.0, 0.0, 0.0]])
    toks, lps = sample_batch(logits, make_sampler(temp=0.0))
    assert toks.tolist() == [1, 0]
    expect = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    assert mx.allclose(lps, mx.take_along_axis(expect, toks[:, None], axis=-1).squeeze(-1)).item()


TOK_ID = "mlx-community/Qwen3-0.6B-4bit"


class ScriptEnv:
    """Deterministic two-turn env (no sandbox nondeterminism)."""

    def reset(self, seed: int) -> str:
        self.turn = 0
        return "Say the word apple."

    def step(self, action: str):
        self.turn += 1
        if self.turn == 1:
            return "Now say banana.", 0.25, False
        return "", 1.0, True


@pytest.mark.slow
def test_batched_single_turn_matches_sequential_greedy():
    from mlx_lm import load

    from smelt.rollout import RolloutEngine

    model, tokenizer = load(TOK_ID)
    engine = RolloutEngine(model, tokenizer, max_tokens=24, temperature=0.0)
    seq = engine.rollout_episode_group(ScriptEnv(), seed=5, group_size=3, max_turns=1)
    bat = engine.rollout_episode_group_batched(
        [ScriptEnv() for _ in range(3)], seed=5, max_turns=1
    )
    assert [t.tokens for t in bat.trajectories] == [t.tokens for t in seq.trajectories]
    assert [t.turn_rewards for t in bat.trajectories] == [t.turn_rewards for t in seq.trajectories]
    assert [t.action_mask for t in bat.trajectories] == [t.action_mask for t in seq.trajectories]


@pytest.mark.slow
def test_batched_multi_turn_matches_sequential_greedy():
    from mlx_lm import load

    from smelt.rollout import RolloutEngine

    model, tokenizer = load(TOK_ID)
    engine = RolloutEngine(model, tokenizer, max_tokens=24, temperature=0.0)
    seq = engine.rollout_episode_group(ScriptEnv(), seed=7, group_size=2, max_turns=3)
    bat = engine.rollout_episode_group_batched(
        [ScriptEnv() for _ in range(2)], seed=7, max_turns=3
    )
    for a, b in zip(seq.trajectories, bat.trajectories):
        assert a.tokens == b.tokens
        assert a.action_mask == b.action_mask
        assert a.turn_ids == b.turn_ids
        assert a.turn_rewards == b.turn_rewards
