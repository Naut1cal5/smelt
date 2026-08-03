from smelt.rewards.hardened import gate, weighted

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
