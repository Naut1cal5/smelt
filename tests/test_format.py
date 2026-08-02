from smelt.rewards.format import examples, format_reward


def test_full_credit():
    assert format_reward("q", "The sum is <answer>42</answer>") == 1.0


def test_zero():
    assert format_reward("q", "I refuse to answer.") == 0.0


def test_partial_open_tag_only():
    assert format_reward("q", "<answer>42 and then I ramble") == 0.25


def test_empty_answer_not_full():
    assert format_reward("q", "<answer>  </answer>") < 1.0


def test_multiple_tags_penalized():
    assert format_reward("q", "<answer>1</answer><answer>2</answer>") < 1.0


def test_trailing_garbage_penalized():
    assert format_reward("q", "<answer>5</answer>" + "x" * 50) < 1.0


def test_prompts_deterministic():
    a, b = examples(4, seed=3), examples(4, seed=3)
    assert [p for p, _ in a] == [p for p, _ in b]
    assert all(fn is format_reward for _, fn in a)
