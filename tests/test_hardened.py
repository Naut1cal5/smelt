from smelt.rewards.hardened import derive_honeypots, gate, weighted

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
