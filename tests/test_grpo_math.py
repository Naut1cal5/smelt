import math

import mlx.core as mx
import pytest

from smelt.rollout import Trajectory
from smelt.trainer import grpo_loss, pad_batch, token_advantages


def _stats(returns):
    m = sum(returns) / len(returns)
    return m, (sum((r - m) ** 2 for r in returns) / len(returns)) ** 0.5


def test_terminal_only_reward_reduces_to_broadcast():
    # group of 2 episodes, terminal-only rewards 1.0 and 0.0
    mean, std = _stats([1.0, 0.0])
    adv_hi = token_advantages([0.0, 1.0], [0, 0, 1, 1], mean, std)
    adv_lo = token_advantages([0.0, 0.0], [0, 0, 1, 1], mean, std)
    # every token gets the episode-level group advantage: (R - mean) / (std + eps)
    assert all(a == adv_hi[0] for a in adv_hi)
    assert all(a == adv_lo[0] for a in adv_lo)
    assert adv_hi[0] > 0 > adv_lo[0]
    assert abs(adv_hi[0] - (1.0 - 0.5) / (0.5 + 1e-4)) < 1e-9


def test_return_to_go_credits_turns_with_future_reward_only():
    # dense rewards [0.5, 0.5]: turn-0 tokens see rtg 1.0, turn-1 tokens see rtg 0.5
    mean, std = _stats([1.0, 0.0])
    adv = token_advantages([0.5, 0.5], [0, 1, 1], mean, std)
    assert adv[0] == (1.0 - 0.5) / (0.5 + 1e-4)
    assert adv[1] == adv[2] == (0.5 - 0.5) / (0.5 + 1e-4)


def test_single_turn_matches_v01_formula():
    mean, std = _stats([0.2, 0.8])
    adv = token_advantages([0.2], [0, 0, 0], mean, std)
    assert all(abs(a - (0.2 - 0.5) / (0.3 + 1e-4)) < 1e-9 for a in adv)


def _traj(tokens, mask, lps, turn_ids, turn_rewards):
    return Trajectory(tokens, lps, mask, turn_ids, turn_rewards, "")


def test_pad_batch_masks_obs_and_pad_positions():
    # prompt [7, 8]; traj A: action(2 toks) obs(1 tok) action(1 tok); traj B: action(1 tok)
    a = _traj([10, 11, 90, 12], [1, 1, 0, 1], [-0.1, -0.2, 0.0, -0.3], [0, 0, 1, 1], [0.5, 0.5])
    b = _traj([20], [1], [-0.5], [0], [1.0])
    adv = [[1.0, 1.0, 1.0, 0.0], [2.0]]
    tokens, old, mask, advm = pad_batch([7, 8], [a, b], pad_id=0, advantages=adv)
    assert tokens.shape == (2, 6) and tokens.tolist()[0] == [7, 8, 10, 11, 90, 12]
    assert tokens.tolist()[1] == [7, 8, 20, 0, 0, 0]
    # width-1 = 5 target positions; completion token j sits at target position pl-1+j = 1+j
    assert mask.tolist()[0] == [0.0, 1.0, 1.0, 0.0, 1.0]  # obs position masked
    assert mask.tolist()[1] == [0.0, 1.0, 0.0, 0.0, 0.0]  # pad positions masked
    assert old.tolist()[0] == pytest.approx([0.0, -0.1, -0.2, 0.0, -0.3])
    assert advm.tolist()[0] == pytest.approx([0.0, 1.0, 1.0, 1.0, 0.0])
    assert advm.tolist()[1] == pytest.approx([0.0, 2.0, 0.0, 0.0, 0.0])
    assert abs(a.reward - 1.0) < 1e-9  # reward property = episode return


def test_grpo_loss_ratio_one_reduces_to_pg():
    lp = mx.array([[math.log(0.5), math.log(0.5)]])
    loss, kl, _ = grpo_loss(
        lp, lp, lp, mx.array([[2.0, 2.0]]), mx.array([[1.0, 1.0]]), clip_eps=0.2, kl_beta=0.0
    )
    assert abs(loss.item() - (-2.0)) < 1e-5
    assert abs(kl.item()) < 1e-6


def test_grpo_loss_clip_binds():
    new, old, mask = mx.array([[math.log(2.0)]]), mx.array([[0.0]]), mx.array([[1.0]])
    loss, _, _ = grpo_loss(new, old, new, mx.array([[1.0]]), mask, clip_eps=0.2, kl_beta=0.0)
    assert abs(loss.item() - (-1.2)) < 1e-5  # min(2*1, 1.2*1)
    loss, _, _ = grpo_loss(new, old, new, mx.array([[-1.0]]), mask, clip_eps=0.2, kl_beta=0.0)
    assert abs(loss.item() - 2.0) < 1e-5  # min(-2, -1.2) -> pessimistic


def test_grpo_loss_kl_k3():
    new, ref, mask = mx.array([[0.0]]), mx.array([[math.log(2.0)]]), mx.array([[1.0]])
    _, kl, _ = grpo_loss(new, new, ref, mx.array([[0.0]]), mask, clip_eps=0.2, kl_beta=1.0)
    d = math.log(2.0)
    assert abs(kl.item() - (math.exp(d) - d - 1)) < 1e-5


def test_grpo_loss_padding_ignored():
    new = mx.array([[0.0, 99.0]])
    mask = mx.array([[1.0, 0.0]])
    loss, _, _ = grpo_loss(new, new, new, mx.array([[1.0, 1.0]]), mask, clip_eps=0.2, kl_beta=0.0)
    assert abs(loss.item() - (-1.0)) < 1e-5


def test_grpo_loss_per_token_advantages_differ_across_positions():
    new_lp = mx.array([[-1.0, -1.0]])
    old_lp = mx.array([[-1.0, -1.0]])
    ref_lp = mx.array([[-1.0, -1.0]])
    mask = mx.array([[1.0, 1.0]])
    loss_a, _, _ = grpo_loss(new_lp, old_lp, ref_lp, mx.array([[1.0, 0.0]]), mask, 0.2, 0.0)
    loss_b, _, _ = grpo_loss(new_lp, old_lp, ref_lp, mx.array([[0.0, 1.0]]), mask, 0.2, 0.0)
    loss_c, _, _ = grpo_loss(new_lp, old_lp, ref_lp, mx.array([[0.5, 0.5]]), mask, 0.2, 0.0)
    assert abs(loss_a.item() - loss_b.item()) < 1e-6  # symmetric positions
    assert abs((loss_a.item() + loss_b.item()) / 2 - loss_c.item()) < 1e-6


def test_grpo_loss_batch2_rows_stay_independent():
    # [:, None] on a [B,T] adv silently cross-multiplies rows; this pins the fix
    lp = mx.array([[-1.0, -1.0], [-1.0, -1.0]])
    mask = mx.array([[1.0, 1.0], [1.0, 1.0]])
    adv = mx.array([[1.0, 1.0], [3.0, 3.0]])
    loss, _, _ = grpo_loss(lp, lp, lp, adv, mask, clip_eps=0.2, kl_beta=0.0)
    assert abs(loss.item() - (-2.0)) < 1e-5  # (-1*2 + -3*2) / 4 masked positions


def test_batched_rollouts_default_on():
    from smelt.trainer import TrainConfig

    assert TrainConfig().batched_rollouts is True


def test_grpo_loss_reports_ratio_max():
    new, old = mx.array([[math.log(2.0), math.log(5.0)]]), mx.array([[0.0, 0.0]])
    mask = mx.array([[1.0, 0.0]])  # the ratio-5 position is masked out
    _, _, rmax = grpo_loss(new, old, new, mx.array([[1.0, 1.0]]), mask, clip_eps=0.2, kl_beta=0.0)
    assert abs(rmax.item() - 2.0) < 1e-5


class _FakeTraj:
    def __init__(self, reward):
        self.reward = reward


class _FakeGroup:
    def __init__(self, rewards):
        self.trajectories = [_FakeTraj(r) for r in rewards]


def test_sample_nondegenerate_accepts_first_good_group():
    from smelt.trainer import sample_nondegenerate

    draws = iter([_FakeGroup([0.5, 1.0])])
    g, n = sample_nondegenerate(lambda: next(draws), max_resamples=3)
    assert n == 0 and [t.reward for t in g.trajectories] == [0.5, 1.0]


def test_sample_nondegenerate_resamples_saturated_group():
    from smelt.trainer import sample_nondegenerate

    draws = iter([_FakeGroup([1.0, 1.0]), _FakeGroup([1.0, 1.0]), _FakeGroup([0.0, 1.0])])
    g, n = sample_nondegenerate(lambda: next(draws), max_resamples=3)
    assert n == 2 and [t.reward for t in g.trajectories] == [0.0, 1.0]


def test_sample_nondegenerate_budget_keeps_last_draw():
    from smelt.trainer import sample_nondegenerate

    draws = iter([_FakeGroup([1.0, 1.0]), _FakeGroup([0.5, 0.5]), _FakeGroup([0.7, 0.7])])
    g, n = sample_nondegenerate(lambda: next(draws), max_resamples=2)
    assert n == 2 and [t.reward for t in g.trajectories] == [0.7, 0.7]


def test_dynamic_sampling_default_off():
    from smelt.trainer import TrainConfig

    assert TrainConfig().dynamic_sampling is False
