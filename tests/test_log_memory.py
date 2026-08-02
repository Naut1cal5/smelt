import pytest

from forge import log as flog
from forge import memory


def test_jsonl_roundtrip(tmp_path):
    lg = flog.RunLogger(tmp_path / "run")
    lg.log(0, reward_mean=0.5, peak_gb=1.2)
    lg.log(1, reward_mean=0.75, peak_gb=1.3)
    lg.close()
    rows = flog.read_run(tmp_path / "run")
    assert [r["step"] for r in rows] == [0, 1]
    assert rows[1]["reward_mean"] == 0.75


def test_slope():
    assert flog.slope([0.0, 0.5, 1.0]) > 0
    assert flog.slope([1.0, 0.5, 0.0]) < 0
    assert flog.slope([1.0]) == 0.0


def test_sparkline():
    s = flog.sparkline([0.0, 0.5, 1.0])
    assert len(s) == 3 and s[0] == "▁" and s[-1] == "█"


def test_oom_retry_shrinks_once():
    calls, shrunk = [], []

    def fn():
        calls.append(1)
        if len(calls) < 2:
            raise RuntimeError("[metal::malloc] out of memory")
        return "ok"

    assert memory.with_oom_retry(fn, shrink=lambda: shrunk.append(1), log=lambda *_: None) == "ok"
    assert shrunk == [1]


def test_oom_retry_reraises_non_oom():
    def fn():
        raise ValueError("boom")

    with pytest.raises(ValueError):
        memory.with_oom_retry(fn, shrink=lambda: None, log=lambda *_: None)


def test_oom_retry_gives_sizing_hint():
    def fn():
        raise RuntimeError("[metal::malloc] out of memory")

    with pytest.raises(RuntimeError, match="--polite"):
        memory.with_oom_retry(fn, shrink=lambda: None, log=lambda *_: None)
