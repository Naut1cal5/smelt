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
