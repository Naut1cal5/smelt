"""Hub adapter tests against a duck-typed fake verifiers environment (no dependency)."""

from smelt.envs.hub import HubEnv


class Score:
    def __init__(self, reward):
        self.reward = reward


class FakeRubric:
    async def score_rollout(self, prompt, completion, answer, state, task, info):
        text = completion if isinstance(completion, str) else completion[-1]["content"]
        return Score(float(answer in text))


class FakeVerifiersEnv:
    system_prompt = "Be terse."
    message_type = "chat"

    def __init__(self, rows=None):
        self.dataset = rows or [
            {"question": "2+2?", "answer": "4"},
            {"question": "3+3?", "answer": "6"},
        ]
        self.rubric = FakeRubric()


def test_reset_builds_prompt():
    obs = HubEnv(FakeVerifiersEnv()).reset(seed=0)
    assert obs.startswith("Be terse.") and ("2+2?" in obs or "3+3?" in obs)


def test_step_scores_via_rubric():
    env = HubEnv(FakeVerifiersEnv(rows=[{"question": "2+2?", "answer": "4"}]))
    env.reset(seed=123)
    obs, r, done = env.step("it is 4")
    assert (obs, r, done) == ("", 1.0, True)
    env.reset(seed=123)
    assert env.step("dunno")[1] == 0.0


def test_completion_format_env_gets_plain_string():
    v = FakeVerifiersEnv(rows=[{"question": "2+2?", "answer": "4"}])
    v.message_type = "completion"
    env = HubEnv(v)
    env.reset(seed=0)
    assert env.step("4")[1] == 1.0  # FakeRubric saw a str, not messages


def test_chat_prompt_rows():
    v = FakeVerifiersEnv(rows=[{"prompt": [{"role": "user", "content": "hi?"}], "answer": "yo"}])
    v.system_prompt = None
    assert HubEnv(v).reset(seed=0) == "hi?"
