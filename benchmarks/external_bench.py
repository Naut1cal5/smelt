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


# --- suite builders: each returns list[(prompt, reward_fn)] ----------------

_MBPP_PROMPT = (
    "{text}\n\nWrite the solution as a Python function in a ```python code block. "
    "It must pass tests like:\n{example_test}"
)  # same shape as smelt.envs.code.PROMPT for comparability with training
_HE_PROMPT = (
    "Complete the following Python function. Reply with the FULL function "
    "definition in a ```python code block.\n\n{sig}"
)
_FIX_PROMPT = (
    "This Python function has a bug:\n\n```python\n{code}```\n\nIt must pass tests "
    "like:\n{example_test}\n\nReply with the FULL corrected function definition in a "
    "```python code block."
)
_TIMEOUT_S = 30.0  # extended suites run 35-80x tests in one child


def _exec_reward(program_tests: list[str]):
    from smelt.rewards.code_exec import extract_code, run_tests

    def reward(prompt: str, completion: str) -> float:
        code = extract_code(completion)
        results = run_tests(code, program_tests, timeout_s=_TIMEOUT_S)
        return float(all(ok for ok, _ in results))

    return reward


def build_mbpp_plus(rows: list[dict]) -> list[tuple]:
    out = []
    for r in rows:
        imports = "\n".join(r.get("test_imports") or [])
        big = f"{imports}\n{r['test']}" if imports else r["test"]
        prompt = _MBPP_PROMPT.format(text=r["prompt"], example_test=r["test_list"][0])
        out.append((prompt, _exec_reward([big])))
    return out


def build_humaneval_plus(rows: list[dict]) -> list[tuple]:
    out = []
    for r in rows:
        test = f"{r['test']}\ncheck({r['entry_point']})"
        out.append((_HE_PROMPT.format(sig=r["prompt"]), _exec_reward([test])))
    return out


def build_humaneval_fix(rows: list[dict]) -> list[tuple]:
    out = []
    for r in rows:
        buggy = r["declaration"] + r["buggy_solution"]
        test = f"{r['test']}\ncheck({r['entry_point']})"
        prompt = _FIX_PROMPT.format(code=buggy, example_test=r["example_test"])
        out.append((prompt, _exec_reward([test])))
    return out


def build_gsm8k(n: int = 200, path: Path | None = None) -> list[tuple]:
    """GSM8K *test* split, pure exact-match binary (NOT the shaped training reward —
    pass@1 semantics for the benchmark table)."""
    import random

    from smelt.rewards.gsm8k import PROMPT, _dataset, extract_answer, gold_answer

    rows = _dataset(split="test", path=path)
    rows = random.Random(0).sample(rows, min(n, len(rows)))

    def make_exact(gold: str):
        def reward(prompt: str, completion: str) -> float:
            return float(extract_answer(completion) == gold)

        return reward

    return [(PROMPT.format(q=r["question"]), make_exact(gold_answer(r["answer"]))) for r in rows]


# --- runner + report -------------------------------------------------------


class SequentialEnv:
    """Single-turn env that serves examples[seed] — every example exactly once when
    the caller iterates seed=0..n-1 (unlike FnEnv's random pick)."""

    def __init__(self, examples):
        self.examples = examples

    def reset(self, seed: int) -> str:
        self._prompt, self._reward = self.examples[seed % len(self.examples)]
        return self._prompt

    def step(self, action: str):
        return "", self._reward(self._prompt, action), True


def run_suite(suite: str, model: str, adapter: str | None, max_tokens: int = 512) -> dict:
    """GPU. Greedy pass@1 over every example; JSON result to runs/external/."""
    import mlx.core as mx
    from mlx.utils import tree_unflatten

    from smelt.rollout import RolloutEngine
    from smelt.trainer import TrainConfig, load_model

    builders = {
        "mbpp_plus": lambda: build_mbpp_plus(mbpp_plus_rows()),
        "humaneval_plus": lambda: build_humaneval_plus(
            fetch_rows("evalplus/humanevalplus", "default")
        ),
        "humaneval_fix": lambda: build_humaneval_fix(fetch_rows("bigcode/humanevalpack", "python")),
        "gsm8k": lambda: build_gsm8k(),
    }
    examples = builders[suite]()
    model_obj, tokenizer = load_model(TrainConfig(model=model))
    if adapter:
        weights = mx.load(str(Path(adapter) / "adapter.safetensors"))
        model_obj.update(tree_unflatten(list(weights.items())))
    engine = RolloutEngine(model_obj, tokenizer, max_tokens=max_tokens, temperature=0.0)
    env = SequentialEnv(examples)
    passes, per_task = 0, []
    for i in range(len(examples)):
        traj = engine.rollout_episode(env, seed=i, max_turns=1)
        passes += traj.reward == 1.0
        per_task.append(traj.reward)
        print(f"{suite} {i + 1}/{len(examples)} pass={traj.reward == 1.0}")
    result = {
        "suite": suite,
        "model": model,
        "adapter": adapter,
        "n": len(examples),
        "pass1": passes / len(examples),
        "per_task": per_task,
    }
    out = Path("runs/external")
    out.mkdir(parents=True, exist_ok=True)
    tag = Path(adapter).name if adapter else "base"
    (out / f"{suite}-{tag}.json").write_text(json.dumps(result, indent=2))
    return result


def delta_table(results: list[dict]) -> dict:
    """Deltas vs the adapter=None base per suite. DELTAS ONLY — never compare to
    published absolute numbers (user rule)."""
    by_suite: dict = {}
    for r in results:
        by_suite.setdefault(r["suite"], {"base": None, "deltas": {}})
    for r in results:
        if r["adapter"] is None:
            by_suite[r["suite"]]["base"] = r["pass1"]
    for r in results:
        if r["adapter"] is not None:
            base = by_suite[r["suite"]]["base"]
            by_suite[r["suite"]]["deltas"][r["adapter"]] = round(r["pass1"] - base, 4)
    return by_suite


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("suite", choices=["mbpp_plus", "humaneval_plus", "humaneval_fix", "gsm8k"])
    ap.add_argument("--model", default="qwen3-1.7b")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--max-tokens", type=int, default=512)
    a = ap.parse_args()
    run_suite(a.suite, a.model, a.adapter, a.max_tokens)
