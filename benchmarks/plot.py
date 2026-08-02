"""Plot a run's reward curve from its JSONL log: uv run --extra plot python benchmarks/plot.py runs/<name>"""

import json
import sys
from pathlib import Path


def main() -> None:
    import matplotlib.pyplot as plt

    run_dir = Path(sys.argv[1])
    rows = [json.loads(ln) for ln in (run_dir / "log.jsonl").read_text().splitlines() if ln.strip()]
    steps = [r["step"] for r in rows]
    means = [r["reward_mean"] for r in rows]
    stds = [r.get("reward_std", 0.0) for r in rows]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(steps, means, lw=2)
    ax.fill_between(steps, [m - s for m, s in zip(means, stds)],
                    [m + s for m, s in zip(means, stds)], alpha=0.2)
    ax.set_xlabel("GRPO step")
    ax.set_ylabel("reward")
    ax.set_title(run_dir.name)
    ax.grid(alpha=0.3)
    out = run_dir / "reward_curve.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
