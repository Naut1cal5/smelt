"""Adapter: verifiers-style Environments (Prime Intellect Environments Hub) -> smelt Env.

Duck-typed against `verifiers.Environment` (probed on verifiers 0.2.1): needs `.dataset`
(rows with question/prompt and answer/info) and async `.rubric.score_rollout(state)`,
which reads state["prompt"/"completion"/"answer"/"info"] and writes state["reward"].
Install: `uv pip install 'smelt[hub]'` plus the env package (`prime env install owner/name`).
"""

import asyncio
import random


def _row_prompt(row: dict, system_prompt: str | None) -> str:
    q = row.get("question")
    if q is None:  # chat-format rows carry a message list in "prompt"
        q = "\n".join(m["content"] for m in (row.get("prompt") or []) if m.get("role") == "user")
    return f"{system_prompt}\n\n{q}" if system_prompt else q


class HubEnv:
    """Single-turn adapter; multi-turn verifiers envs (env_response) are not yet supported."""

    def __init__(self, venv):
        self.venv = venv
        self.rows = list(venv.dataset)
        self._row = None

    def reset(self, seed: int) -> str:
        self._row = self.rows[random.Random(seed).randrange(len(self.rows))]
        return _row_prompt(self._row, getattr(self.venv, "system_prompt", None))

    def step(self, action: str) -> tuple[str, float, bool]:
        row = self._row
        completion: str | list = [{"role": "assistant", "content": action}]
        if getattr(self.venv, "message_type", "chat") == "completion":
            completion = action
        state = {  # plain dict satisfies Rubric.score_objects; avoids importing verifiers here
            "prompt": row.get("prompt") or [{"role": "user", "content": row.get("question", "")}],
            "completion": completion,
            "answer": row.get("answer", ""),
            "info": row.get("info", {}),
            "trajectory": [],  # verifiers' weight-0 num_turns metric reads this
        }
        asyncio.run(self.venv.rubric.score_rollout(state))
        return "", float(state["reward"]), True


def load_hub_env(env_id: str, **kwargs):
    import verifiers  # lazy: only needed when a hub env is actually requested

    return HubEnv(verifiers.load_environment(env_id, **kwargs))
