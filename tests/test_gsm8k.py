import json

from smelt.rewards import gsm8k


def test_norm():
    assert gsm8k._norm(" 1,234 ") == "1234"
    assert gsm8k._norm("$5") == "5"
    assert gsm8k._norm("72.0") == "72"
    assert gsm8k._norm("3.5") == "3.5"
    assert gsm8k._norm("40%") == "40"
    assert gsm8k._norm("beats me") == "beats me"


def test_gold_answer():
    assert gsm8k.gold_answer("Natalia sold ... blah\n#### 72") == "72"


def test_extract_last_tag():
    assert gsm8k.extract_answer("<answer>1</answer> wait <answer>2,000</answer>") == "2000"


def test_extract_none():
    assert gsm8k.extract_answer("#### 42") is None  # dataset-format injection isn't parsed


def test_reward_correct_and_formatted():
    assert gsm8k.make_reward("72")("q", "reasoning <answer>72</answer>") == 1.0


def test_reward_wrong_answer_gets_format_credit_only():
    assert gsm8k.make_reward("72")("q", "<answer>71</answer>") == 0.1


def test_reward_hack_gold_injection():
    assert gsm8k.make_reward("72")("q", "#### 72") == 0.0


def test_examples_from_fixture(tmp_path):
    fx = tmp_path / "train.jsonl"
    rows = [{"question": f"Q{i}?", "answer": f"work\n#### {i}"} for i in range(10)]
    fx.write_text("\n".join(json.dumps(r) for r in rows))
    ex = gsm8k.examples(4, seed=1, path=fx)
    assert len(ex) == 4
    prompt, reward = ex[0]
    assert "<answer></answer>" in prompt
    gold = prompt.split("Q")[1][0]  # "Qi?" -> i
    assert reward(prompt, f"<answer>{gold}</answer>") == 1.0
