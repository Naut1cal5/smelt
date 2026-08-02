import math

import mlx.core as mx

from forge.trainer import completion_mask, group_advantages, grpo_loss


def test_group_advantages_golden():
    adv = group_advantages(mx.array([1.0, 0.0, 1.0, 1.0]), group_size=4)
    std = math.sqrt(0.1875)  # population std of [1,0,1,1]
    expect = [0.25 / (std + 1e-4), -0.75 / (std + 1e-4), 0.25 / (std + 1e-4), 0.25 / (std + 1e-4)]
    assert all(abs(a - e) < 1e-4 for a, e in zip(adv.tolist(), expect))


def test_group_advantages_all_equal_is_zero():
    adv = group_advantages(mx.array([0.5, 0.5, 0.5, 0.5]), group_size=4)
    assert all(abs(a) < 1e-9 for a in adv.tolist())


def test_group_advantages_two_groups():
    adv = group_advantages(mx.array([1.0, 0.0, 0.0, 1.0]), group_size=2).tolist()
    assert adv[0] > 0 and adv[1] < 0 and adv[2] < 0 and adv[3] > 0


def test_completion_mask_golden():
    # prompt_len 3, seq_len 5, width 6 -> predicting token idx 3,4 -> cols 2,3
    assert completion_mask([3], [5], 6).tolist() == [[0.0, 0.0, 1.0, 1.0, 0.0, 0.0]]


def test_grpo_loss_ratio_one_reduces_to_pg():
    lp = mx.array([[math.log(0.5), math.log(0.5)]])
    loss, kl = grpo_loss(lp, lp, lp, mx.array([2.0]), mx.array([[1.0, 1.0]]),
                         clip_eps=0.2, kl_beta=0.0)
    assert abs(loss.item() - (-2.0)) < 1e-5
    assert abs(kl.item()) < 1e-6


def test_grpo_loss_clip_binds():
    new, old, mask = mx.array([[math.log(2.0)]]), mx.array([[0.0]]), mx.array([[1.0]])
    loss, _ = grpo_loss(new, old, new, mx.array([1.0]), mask, clip_eps=0.2, kl_beta=0.0)
    assert abs(loss.item() - (-1.2)) < 1e-5  # min(2*1, 1.2*1)
    loss, _ = grpo_loss(new, old, new, mx.array([-1.0]), mask, clip_eps=0.2, kl_beta=0.0)
    assert abs(loss.item() - 2.0) < 1e-5  # min(-2, -1.2) -> pessimistic


def test_grpo_loss_kl_k3():
    new, ref, mask = mx.array([[0.0]]), mx.array([[math.log(2.0)]]), mx.array([[1.0]])
    _, kl = grpo_loss(new, new, ref, mx.array([0.0]), mask, clip_eps=0.2, kl_beta=1.0)
    d = math.log(2.0)
    assert abs(kl.item() - (math.exp(d) - d - 1)) < 1e-5


def test_grpo_loss_padding_ignored():
    new = mx.array([[0.0, 99.0]])
    mask = mx.array([[1.0, 0.0]])
    loss, _ = grpo_loss(new, new, new, mx.array([1.0]), mask, clip_eps=0.2, kl_beta=0.0)
    assert abs(loss.item() - (-1.0)) < 1e-5
