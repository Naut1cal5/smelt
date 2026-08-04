"""External-benchmark leg (M5 Phase 2): MBPP+/HumanEval+/HumanEvalFix/GSM8K deltas.

Base-vs-adapter DELTAS only, greedy decode, all seeded adapters. Datasets cached to
~/.cache/smelt/external/ via the HF datasets-server rows API (stdlib only).
Plan: docs/superpowers/plans/2026-08-04-external-bench-leg.md."""

import json
import urllib.request
from pathlib import Path

CACHE_DIR = Path.home() / ".cache" / "smelt" / "external"
HELDOUT_RANGE = (11, 510)  # our MBPP held-out ids; train ids 601-974 excluded
_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset={ds}&config={cfg}&split=test&offset={off}&length=100"
)


def _urlopen(url, timeout=30):
    return urllib.request.urlopen(url, timeout=timeout)


def fetch_rows(dataset: str, config: str, cache_path: Path | None = None) -> list[dict]:
    cache_path = cache_path or CACHE_DIR / f"{dataset.replace('/', '__')}.jsonl"
    if cache_path.exists():
        return [json.loads(ln) for ln in cache_path.read_text().splitlines() if ln.strip()]
    rows, off, total = [], 0, None
    while total is None or off < total:
        url = _ROWS_URL.format(ds=dataset.replace("/", "%2F"), cfg=config, off=off)
        page = json.load(_urlopen(url))
        total = page["num_rows_total"]
        rows += [r["row"] for r in page["rows"]]
        off += 100
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return rows


def mbpp_plus_rows(cache_path: Path | None = None) -> list[dict]:
    """MBPP+ restricted to OUR held-out range (train ids 601-974 excluded)."""
    lo, hi = HELDOUT_RANGE
    rows = fetch_rows("evalplus/mbppplus", "default", cache_path=cache_path)
    return [r for r in rows if lo <= r["task_id"] <= hi]
