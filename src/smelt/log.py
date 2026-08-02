"""Append-only JSONL run logs + terminal reward curve. No cloud dependencies."""

import json
import statistics
import time
from pathlib import Path

BLOCKS = "▁▂▃▄▅▆▇█"


class RunLogger:
    def __init__(self, run_dir: str | Path):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._f = open(self.dir / "log.jsonl", "a")  # noqa: SIM115 — held across log() calls

    def log(self, step: int, **metrics) -> None:
        self._f.write(json.dumps({"step": step, "ts": time.time(), **metrics}) + "\n")
        self._f.flush()
        shown = " ".join(f"{k}={v:.4g}" for k, v in metrics.items() if isinstance(v, (int, float)))
        print(f"step {step:>4} | {shown}")

    def close(self) -> None:
        self._f.close()


def read_run(run_dir: str | Path) -> list[dict]:
    text = (Path(run_dir) / "log.jsonl").read_text()
    return [json.loads(ln) for ln in text.splitlines() if ln.strip()]


def slope(ys: list[float]) -> float:
    if len(ys) < 2:
        return 0.0
    return statistics.linear_regression(range(len(ys)), ys).slope


def sparkline(ys: list[float]) -> str:
    if not ys:
        return ""
    lo, hi = min(ys), max(ys)
    span = (hi - lo) or 1.0
    return "".join(BLOCKS[int((y - lo) / span * (len(BLOCKS) - 1))] for y in ys)
