"""External-bench leg: fetchers, filters, prompt/program assembly, delta report."""

import json

from benchmarks.external_bench import (
    build_gsm8k,
    build_humaneval_fix,
    build_humaneval_plus,
    build_mbpp_plus,
    fetch_rows,
    mbpp_plus_rows,
)

MBPP_ROW = {
    "task_id": 300,
    "prompt": "Write a function f that returns 1.",
    "code": "def f():\n    return 1\n",
    "test_imports": [],
    "test_list": ["assert f() == 1"],
    "test": "assert f() == 1\nassert f() == 1",
}
HE_ROW = {
    "task_id": "HumanEval/0",
    "prompt": 'def f(x):\n    """Return x."""\n',
    "entry_point": "f",
    "test": "def check(candidate):\n    assert candidate(1) == 1\n",
}
FIX_ROW = {
    "task_id": "Python/0",
    "declaration": "def f(x):\n",
    "buggy_solution": "    return x + 1\n",
    "entry_point": "f",
    "test": "def check(f):\n    assert f(1) == 1\n",
    "example_test": "assert f(1) == 1",
}


def test_build_mbpp_plus_prompts_match_code_env_style():
    ex = build_mbpp_plus([MBPP_ROW])
    (prompt, reward) = ex[0]
    assert "```python code block" in prompt and MBPP_ROW["prompt"] in prompt
    assert reward("", "```python\ndef f():\n    return 1\n```") == 1.0
    assert reward("", "```python\ndef f():\n    return 2\n```") == 0.0


def test_build_humaneval_plus_invokes_check():
    ex = build_humaneval_plus([HE_ROW])
    (prompt, reward) = ex[0]
    assert "def f(x):" in prompt
    assert reward("", "```python\ndef f(x):\n    return x\n```") == 1.0
    assert reward("", "```python\ndef f(x):\n    return x + 1\n```") == 0.0


def test_build_humaneval_fix_shows_bug_and_scores_fix():
    ex = build_humaneval_fix([FIX_ROW])
    (prompt, reward) = ex[0]
    assert "return x + 1" in prompt  # buggy code shown
    assert reward("", "```python\ndef f(x):\n    return x\n```") == 1.0
    assert reward("", "```python\ndef f(x):\n    return x + 1\n```") == 0.0


def test_build_gsm8k_exact_match_binary(tmp_path):
    rows = [{"question": "1+1?", "answer": "2\n#### 2"}]
    p = tmp_path / "test.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    ex = build_gsm8k(n=1, path=p)
    (prompt, reward) = ex[0]
    assert "<answer>" in prompt
    assert reward("", "thinking... <answer>2</answer>") == 1.0
    assert reward("", "<answer>3</answer>") == 0.0  # pure exact-match, not shaped


def test_sequential_env_walks_every_example_once():
    from benchmarks.external_bench import SequentialEnv

    def mk(i):
        return (f"p{i}", lambda _p, _c, i=i: float(i))

    env = SequentialEnv([mk(i) for i in range(3)])
    seen = []
    for i in range(3):
        assert env.reset(i) == f"p{i}"
        _obs, r, done = env.step("x")
        assert done and r == float(i)
        seen.append(r)
    assert seen == [0.0, 1.0, 2.0]


def test_delta_table():
    from benchmarks.external_bench import delta_table

    results = [
        {"suite": "mbpp_plus", "adapter": None, "pass1": 0.30},
        {"suite": "mbpp_plus", "adapter": "runs/a1", "pass1": 0.34},
        {"suite": "mbpp_plus", "adapter": "runs/a2", "pass1": 0.28},
    ]
    table = delta_table(results)
    assert table["mbpp_plus"]["deltas"] == {"runs/a1": 0.04, "runs/a2": -0.02}
    assert table["mbpp_plus"]["base"] == 0.30


def test_mbpp_plus_heldout_filter(tmp_path):
    rows = [
        {
            "task_id": 2,
            "prompt": "p",
            "code": "c",
            "test_imports": [],
            "test_list": ["assert f()==1"],
            "test": "assert f()==1",
        },
        {
            "task_id": 300,
            "prompt": "p",
            "code": "c",
            "test_imports": [],
            "test_list": ["assert f()==1"],
            "test": "assert f()==1",
        },
        {
            "task_id": 700,  # train id -> OUT
            "prompt": "p",
            "code": "c",
            "test_imports": [],
            "test_list": ["assert f()==1"],
            "test": "assert f()==1",
        },
    ]
    cache = tmp_path / "mbppplus.jsonl"
    cache.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    kept = mbpp_plus_rows(cache_path=cache)
    assert [r["task_id"] for r in kept] == [300]  # 2 < 11 out, 700 train out


def test_fetch_rows_paginates(monkeypatch, tmp_path):
    pages = {
        0: {"rows": [{"row": {"task_id": i}} for i in range(100)], "num_rows_total": 150},
        100: {
            "rows": [{"row": {"task_id": 100 + i}} for i in range(50)],
            "num_rows_total": 150,
        },
    }

    def fake_urlopen(url, timeout=30):
        import io
        import re as _re

        offset = int(_re.search(r"offset=(\d+)", url).group(1))
        return io.BytesIO(json.dumps(pages[offset]).encode())

    monkeypatch.setattr("benchmarks.external_bench._urlopen", fake_urlopen)
    out = tmp_path / "x.jsonl"
    rows = fetch_rows("org/name", "default", cache_path=out)
    assert len(rows) == 150 and out.exists()
    # second call hits the cache, not the network
    monkeypatch.setattr("benchmarks.external_bench._urlopen", None)
    assert len(fetch_rows("org/name", "default", cache_path=out)) == 150
