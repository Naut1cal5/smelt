"""Sequential vs batched rollout engine: same prompt, greedy decode, tokens/s.

Usage: uv run python benchmarks/async_engine_bench.py [qwen3-0.6b qwen3-1.7b ...]
Honest numbers: both engines measured in one process (warm weights), a throwaway
warmup group first, wall includes prefill; ScriptEnv keeps env.step ~0 so this
isolates decode throughput.
"""

import json
import sys
import time

from mlx_lm import load

from smelt.rollout import RolloutEngine
from smelt.trainer import MODELS


class ScriptEnv:
    def reset(self, seed):
        return "Write a Python function that reverses a string, then explain it."

    def step(self, action):
        return "", 1.0, True


def bench(model_key: str, groups: tuple[int, ...] = (2, 4, 8), max_tokens: int = 128):
    model, tok = load(MODELS[model_key])
    engine = RolloutEngine(model, tok, max_tokens=max_tokens, temperature=0.0)
    engine.rollout_episode_group(ScriptEnv(), seed=0, group_size=2, max_turns=1)  # warmup
    rows = []
    for g in groups:
        t0 = time.perf_counter()
        seq = engine.rollout_episode_group(ScriptEnv(), seed=1, group_size=g, max_turns=1)
        t_seq = time.perf_counter() - t0
        n_seq = sum(len(t.tokens) for t in seq.trajectories)
        t0 = time.perf_counter()
        bat = engine.rollout_episode_group_batched(
            [ScriptEnv() for _ in range(g)], seed=1, max_turns=1
        )
        t_bat = time.perf_counter() - t0
        n_bat = sum(len(t.tokens) for t in bat.trajectories)
        rows.append(
            {
                "model": model_key,
                "group": g,
                "seq_tok_s": round(n_seq / t_seq, 1),
                "batched_tok_s": round(n_bat / t_bat, 1),
                "speedup": round((n_bat / t_bat) / (n_seq / t_seq), 2),
            }
        )
    return rows


if __name__ == "__main__":
    out = []
    for key in sys.argv[1:] or ["qwen3-0.6b", "qwen3-1.7b"]:
        out += bench(key)
    print(json.dumps(out, indent=2))
