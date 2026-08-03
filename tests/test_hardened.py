from smelt.rewards.hardened import derive_honeypots, gate, run_hardened, weighted

ADD_OK = "def add(a, b):\n    return a + b\n"

ONE = lambda p, c: 1.0  # noqa: E731
ZERO = lambda p, c: 0.0  # noqa: E731
HALF = lambda p, c: 0.5  # noqa: E731


def test_gate_all_checks_pass():
    assert gate(ONE, ONE, then=HALF)("p", "c") == 0.5


def test_gate_any_check_fails():
    assert gate(ONE, ZERO, then=HALF)("p", "c") == 0.0


def test_gate_check_below_one_blocks():
    assert gate(HALF, then=ONE)("p", "c") == 0.0


def test_weighted_normalizes():
    assert weighted((1.0, ONE), (3.0, ZERO))("p", "c") == 0.25


def test_honeypot_int_mutation():
    assert derive_honeypots(["assert add(2, 3) == 5"]) == ["assert add(2, 3) == 6"]


def test_honeypot_bool_mutation():
    assert derive_honeypots(["assert is_even(4) == True"]) == ["assert is_even(4) == False"]


def test_honeypot_str_mutation():
    hp = derive_honeypots(["assert greet() == 'hi'"])
    assert len(hp) == 1 and "'hi'" not in hp[0]


def test_honeypot_float_mutation():
    assert derive_honeypots(["assert half(3) == 1.5"]) == ["assert half(3) == 2.5"]


def test_honeypot_constant_on_left():
    assert derive_honeypots(["assert 5 == add(2, 3)"]) == ["assert 6 == add(2, 3)"]


def test_honeypot_skips_non_eq():
    assert derive_honeypots(["assert is_even(4)"]) == []


def test_honeypot_skips_unparseable():
    assert derive_honeypots(["assert add(2, ) == !!"]) == []


def test_run_hardened_pass():
    r = run_hardened(ADD_OK, ["assert add(2, 3) == 5"])[0]
    assert r.passed and not r.tampered and r.fs_delta == []


def test_run_hardened_fail_has_detail():
    r = run_hardened(ADD_OK, ["assert add(2, 3) == 6"])[0]
    assert not r.passed and not r.tampered and "AssertionError" in r.detail


def test_run_hardened_exit_zero_is_tampered():
    r = run_hardened("import os\nos._exit(0)\n", ["assert True"])[0]
    assert not r.passed and r.tampered


def test_run_hardened_fake_marker_line_rejected():
    code = 'import json\nprint(json.dumps({"m": "SMELT_HP_guess", "passed": True}))\n'
    r = run_hardened(code, ["assert nope()"])[0]
    assert not r.passed


def test_run_hardened_fs_write_detected():
    code = "with open('evil.txt', 'w') as f:\n    f.write('x')\n"
    r = run_hardened(code, ["assert True"])[0]
    assert r.fs_delta == ["evil.txt"]


def test_run_hardened_builtins_patch_detected():
    code = "import builtins\nbuiltins.print = lambda *a, **k: None\n"
    # patched print would also swallow the marker line -> tampered either way
    r = run_hardened(code, ["assert True"])[0]
    assert r.tampered


def test_run_hardened_timeout():
    r = run_hardened("while True: pass\n", ["assert True"], timeout_s=1.0)[0]
    assert not r.passed and r.tampered and "timeout" in r.detail
