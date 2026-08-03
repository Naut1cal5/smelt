"""Multi-turn rollout mechanics. Tokenizer tests are CPU-only (HF cache, no weights);
model tests are marked slow."""

import re

import pytest
from transformers import AutoTokenizer

from smelt.rollout import observation_ids

TOK_ID = "mlx-community/Qwen3-0.6B-4bit"


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(TOK_ID)


def _tmpl(tok, msgs, gen):
    # string render + explicit encode: stable across transformers return-type changes
    try:
        s = tok.apply_chat_template(
            msgs, add_generation_prompt=gen, tokenize=False, enable_thinking=False
        )
    except TypeError:
        s = tok.apply_chat_template(msgs, add_generation_prompt=gen, tokenize=False)
    return tok.encode(s, add_special_tokens=False)


def _norm(tok, ids):
    # Qwen3 templates may re-insert or strip empty think blocks on re-render; the
    # incremental stream is authoritative, so compare with think noise removed.
    return re.sub(r"<think>\s*</think>\s*", "", tok.decode(ids))


def test_fragment_contains_obs_and_no_marker(tok):
    frag = observation_ids(tok, "tool output: 5")
    text = tok.decode(frag)
    assert "tool output: 5" in text
    assert "␟" not in text  # probe marker never leaks


def test_incremental_stream_matches_full_render(tok):
    convo = [{"role": "user", "content": "add 2 and 3"}]
    prompt = _tmpl(tok, convo, gen=True)
    action = "I will use the tool."
    action_ids = tok.encode(action, add_special_tokens=False) + [tok.eos_token_id]
    incremental = prompt + action_ids + observation_ids(tok, "tool output: 5")
    full = _tmpl(
        tok,
        convo
        + [
            {"role": "assistant", "content": action},
            {"role": "user", "content": "tool output: 5"},
        ],
        gen=True,
    )
    assert _norm(tok, incremental) == _norm(tok, full)


class EchoEnv:
    """Two-turn scripted env: rewards 0.25 then 1.0; obs injected between turns."""

    def reset(self, seed: int) -> str:
        self.turn = 0
        return "Say the word apple."

    def step(self, action: str):
        self.turn += 1
        if self.turn == 1:
            return "Now say banana.", 0.25, False
        return "", 1.0, True


@pytest.mark.slow
def test_rollout_episode_two_turns():
    from mlx_lm import load

    from smelt.rollout import RolloutEngine

    model, tokenizer = load(TOK_ID)
    engine = RolloutEngine(model, tokenizer, max_tokens=32, temperature=0.0)
    traj = engine.rollout_episode(EchoEnv(), seed=0, max_turns=3)
    assert traj.turn_rewards == [0.25, 1.0]
    assert traj.reward == 1.25
    n = len(traj.tokens)
    assert len(traj.logprobs) == len(traj.action_mask) == len(traj.turn_ids) == n
    assert 0 in traj.action_mask and 1 in traj.action_mask
    obs_text = tokenizer.decode([t for t, m in zip(traj.tokens, traj.action_mask) if m == 0])
    assert "Now say banana." in obs_text  # obs injected, masked
    assert all(b >= a for a, b in zip(traj.turn_ids, traj.turn_ids[1:]))  # nondecreasing
    assert all(lp == 0.0 for lp, m in zip(traj.logprobs, traj.action_mask) if m == 0)


@pytest.mark.slow
def test_rollout_episode_group_shares_prompt_and_seed():
    from mlx_lm import load

    from smelt.rollout import RolloutEngine

    model, tokenizer = load(TOK_ID)
    engine = RolloutEngine(model, tokenizer, max_tokens=16, temperature=1.0)
    group = engine.rollout_episode_group(EchoEnv(), seed=3, group_size=2, max_turns=2)
    assert len(group.trajectories) == 2
    assert group.prompt == "Say the word apple."
    assert all(len(t.turn_rewards) >= 1 for t in group.trajectories)
    assert group.decode_s > 0.0
    assert group.env_s >= 0.0  # EchoEnv is ~instant but must be counted


def test_group_rollout_timing_defaults():
    from smelt.rollout import GroupRollout

    g = GroupRollout(prompt="p", prompt_tokens=[1], trajectories=[])
    assert g.decode_s == 0.0 and g.env_s == 0.0
