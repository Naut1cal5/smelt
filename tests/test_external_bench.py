"""External-bench leg: fetchers, filters, prompt/program assembly, delta report."""

import json

from benchmarks.external_bench import (
    fetch_rows,
    mbpp_plus_rows,
)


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
