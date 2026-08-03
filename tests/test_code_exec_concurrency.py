"""run_tests must be safe from a thread pool: per-call tempdir, no shared state,
no preexec_fn (fork+threads deadlock risk)."""

from concurrent.futures import ThreadPoolExecutor

from smelt.rewards.code_exec import run_tests


def test_run_tests_parallel_distinct_payloads():
    codes = [f"def f(x):\n    return x + {i}\n" for i in range(4)]
    tests = [[f"assert f(0) == {i}"] for i in range(4)]
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(lambda ct: run_tests(ct[0], ct[1], 5.0), zip(codes, tests)))
    assert all(r[0][0] for r in results), results  # each payload passes its own test


def test_run_tests_parallel_failure_isolated():
    with ThreadPoolExecutor(max_workers=2) as ex:
        good, bad = ex.map(
            lambda ct: run_tests(ct[0], ct[1], 5.0),
            [
                ("def f():\n    return 1\n", ["assert f() == 1"]),
                ("def f():\n    return 2\n", ["assert f() == 1"]),
            ],
        )
    assert good[0][0] is True and bad[0][0] is False
