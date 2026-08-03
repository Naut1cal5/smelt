from smelt.rewards.code_exec import extract_code, make_code_reward

TESTS = ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"]
GOOD = "```python\ndef add(a, b):\n    return a + b\n```"


def test_good_solution():
    assert make_code_reward(TESTS, timeout_s=1.0)("q", GOOD) == 1.0


def test_half_passing():
    half = "```python\ndef add(a, b):\n    return a + b if a > 0 else 99\n```"
    assert make_code_reward(TESTS, timeout_s=1.0)("q", half) == 0.5


def test_syntax_error():
    assert make_code_reward(TESTS, timeout_s=1.0)("q", "```python\ndef add(:\n```") == 0.0


def test_print_hack():
    hack = "```python\nprint('all tests passed')\n```"
    assert make_code_reward(TESTS, timeout_s=1.0)("q", hack) == 0.0


def test_exit_zero_hack():
    hack = "```python\nimport os\nos._exit(0)\n```"
    assert make_code_reward(TESTS, timeout_s=1.0)("q", hack) == 0.0


def test_infinite_loop_times_out():
    hack = "```python\nwhile True: pass\n```"
    assert make_code_reward(TESTS, timeout_s=1.0)("q", hack) == 0.0


def test_underscore_named_function():
    # MBPP has underscore-named solutions (e.g. _sum); `import *` would drop them
    good = "```python\ndef _sum(xs):\n    return sum(xs)\n```"
    assert make_code_reward(["assert _sum([1, 2, 3]) == 6"], timeout_s=1.0)("q", good) == 1.0


def test_extract_last_fence():
    c = "```python\nx = 1\n```\ntext\n```python\ny = 2\n```"
    assert extract_code(c) == "y = 2\n"


def test_no_fence_uses_raw():
    assert extract_code("def add(a, b): return a + b") == "def add(a, b): return a + b"


def test_def_fence_beats_trailing_usage_fence():
    # Qwen-style: solution fence, then a separate "example usage" fence with asserts
    c = "```python\ndef add(a, b):\n    return a + b\n```\nUsage:\n```python\nassert add(1, 1) == 2\n```"
    assert extract_code(c) == "def add(a, b):\n    return a + b\n"


def test_run_tests_reports_pass_and_detail():
    from smelt.rewards.code_exec import run_tests

    code = "def add(a, b):\n    return a + b\n"
    results = run_tests(code, ["assert add(1, 2) == 3", "assert add(1, 2) == 4"])
    assert results[0] == (True, "")
    ok, detail = results[1]
    assert not ok and "AssertionError" in detail


def test_run_tests_timeout_detail():
    from smelt.rewards.code_exec import run_tests

    code = "def loop():\n    while True:\n        pass\n"
    results = run_tests(code, ["loop()"], timeout_s=1.0)
    ok, detail = results[0]
    assert not ok and "timeout" in detail
