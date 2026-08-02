"""Synchronous rollout engine. All G rollouts of a group share the prompt prefix KV cache:
prefill once, then rewind the cache to prompt_len-1 between rollouts and re-feed one token."""

import traceback
from dataclasses import dataclass


@dataclass
class Trajectory:
    tokens: list[int]  # completion-side tokens: sampled actions + injected obs fragments
    logprobs: list[float]  # gen-time logprob per sampled token; 0.0 at obs positions
    action_mask: list[int]  # 1 = model-sampled (trained), 0 = env-injected (masked)
    turn_ids: list[int]  # turn index per token (obs tokens take the following turn's id)
    turn_rewards: list[float]  # one reward per completed turn
    text: str  # decoded action texts, "\n"-joined (specials stripped)

    @property
    def reward(self) -> float:  # episode return; keeps v0.1 call sites (eval, logging)
        return sum(self.turn_rewards)


@dataclass
class GroupRollout:
    prompt: str
    prompt_tokens: list[int]
    trajectories: list[Trajectory]


def observation_ids(tokenizer, obs: str) -> list[int]:
    """Tokens that inject `obs` as a user message after a closed assistant turn and open
    the next assistant turn — derived by diffing two chat-template renders, so history is
    never re-rendered (token-in token-out). The fragment starts right AFTER the eos that
    closed the assistant turn."""
    marker = "␟"  # symbol-for-unit-separator: never appears in real templates
    obs = obs.replace(marker, "")  # keep the anchor unambiguous
    convo = [
        {"role": "user", "content": marker},
        {"role": "assistant", "content": marker},
        {"role": "user", "content": obs},
    ]
    # tokenize=False: string renders are stable across transformers versions
    # (tokenize=True variously returns list[int] or BatchEncoding). One render only:
    # Qwen3-style templates are NOT append-only (the empty think block moves between
    # the last assistant turn and the generation prompt), so we anchor on the probe
    # marker instead of diffing two renders.
    try:
        full = tokenizer.apply_chat_template(
            convo, add_generation_prompt=True, tokenize=False, enable_thinking=False
        )
    except TypeError:  # tokenizer without a thinking switch
        full = tokenizer.apply_chat_template(convo, add_generation_prompt=True, tokenize=False)
    # cut right after the eos that closes the assistant turn (the last marker's turn)
    cut = full.index(tokenizer.eos_token, full.rindex(marker)) + len(tokenizer.eos_token)
    frag = full[cut:]
    if marker in frag or obs not in frag:
        raise ValueError("cannot locate a clean observation fragment in the chat template")
    return tokenizer.encode(frag, add_special_tokens=False)


def _safe_reward(reward_fn, prompt: str, completion: str) -> float:
    """A throwing reward fails the trajectory (0.0, logged), never the run."""
    try:
        return float(reward_fn(prompt, completion))
    except Exception:  # noqa: BLE001 — spec: any reward exception fails the trajectory only
        print(f"reward error on completion {completion[:80]!r}:\n{traceback.format_exc()}")
        return 0.0


class RolloutEngine:
    def __init__(self, model, tokenizer, max_tokens=256, temperature=1.0, top_p=1.0):
        from mlx_lm.sample_utils import make_sampler

        self.model = model
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.sampler = make_sampler(temp=temperature, top_p=top_p)

    def encode(self, prompt: str) -> list[int]:
        messages = [{"role": "user", "content": prompt}]
        try:
            return self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:  # tokenizer without a thinking switch
            return self.tokenizer.apply_chat_template(messages, add_generation_prompt=True)

    def rollout_group(self, prompt: str, reward_fn, group_size: int) -> GroupRollout:
        from mlx_lm.generate import stream_generate
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

        ids = self.encode(prompt)
        cache = make_prompt_cache(self.model)
        trajectories = []
        for i in range(group_size):
            feed = ids if i == 0 else ids[-1:]
            toks, lps, parts = [], [], []
            for r in stream_generate(
                self.model,
                self.tokenizer,
                prompt=feed,
                max_tokens=self.max_tokens,
                sampler=self.sampler,
                prompt_cache=cache,
            ):
                toks.append(r.token)
                lps.append(float(r.logprobs[r.token]))
                parts.append(r.text)
            completion = "".join(parts)
            trajectories.append(
                Trajectory(toks, lps, completion, _safe_reward(reward_fn, prompt, completion))
            )
            trim_prompt_cache(cache, cache[0].offset - (len(ids) - 1))
        return GroupRollout(prompt, ids, trajectories)
