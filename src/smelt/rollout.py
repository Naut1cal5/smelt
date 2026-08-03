"""Synchronous rollout engine. All G rollouts of a group share the prompt prefix KV cache:
prefill once, then rewind the cache to prompt_len-1 between rollouts and re-feed one token."""

import time
import traceback
from dataclasses import dataclass, field

import mlx.core as mx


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
    decode_s: float = 0.0  # wall spent generating tokens (GPU)
    env_s: float = 0.0  # wall spent in env.step (CPU sandboxes)


@dataclass
class _Row:
    """One episode slot in a batched group decode. Tracks the current turn's samples
    and the accumulated Trajectory fields. Positions per the M3 design notes: the
    last sample of a turn is never fed, so true cache len = prompt_len + n - 1."""

    prompt_len: int
    tokens: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    action_mask: list[int] = field(default_factory=list)
    turn_ids: list[int] = field(default_factory=list)
    turn_rewards: list[float] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    gen_toks: list[int] = field(default_factory=list)
    gen_lps: list[float] = field(default_factory=list)
    turn_over: bool = False
    hit_eos: bool = False
    done: bool = False
    last_sample: int = -1  # gen_toks[-1] snapshotted at commit_turn (turn-2 feed head)
    hit_eos_last: bool = False  # hit_eos snapshotted at commit_turn (glue decision)
    pending_obs: str = ""  # obs returned by env.step, consumed if the row continues

    @property
    def true_len(self) -> int:
        return self.prompt_len + max(len(self.gen_toks) - 1, 0)

    def absorb(self, tok: int, lp: float, eos_ids: set[int], max_tokens: int) -> None:
        if self.turn_over:
            return
        self.gen_toks.append(tok)
        self.gen_lps.append(lp)
        if tok in eos_ids:
            self.turn_over = self.hit_eos = True
        elif len(self.gen_toks) >= max_tokens:
            self.turn_over = True

    def commit_turn(self, turn: int, action: str, reward: float, done: bool) -> None:
        n = len(self.gen_toks)
        self.tokens += self.gen_toks
        self.logprobs += self.gen_lps
        self.action_mask += [1] * n
        self.turn_ids += [turn] * n
        self.texts.append(action)
        self.turn_rewards.append(reward)
        self.done = done
        self.last_sample = self.gen_toks[-1] if self.gen_toks else -1
        self.hit_eos_last = self.hit_eos

    def absorb_obs(self, frag: list[int], next_turn: int) -> None:
        self.tokens += frag
        self.logprobs += [0.0] * len(frag)
        self.action_mask += [0] * len(frag)
        self.turn_ids += [next_turn] * len(frag)
        self.gen_toks, self.gen_lps = [], []
        self.turn_over = self.hit_eos = False

    def to_trajectory(self) -> Trajectory:
        return Trajectory(
            self.tokens,
            self.logprobs,
            self.action_mask,
            self.turn_ids,
            self.turn_rewards,
            "\n".join(self.texts),
        )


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


def tile_cache(cache: list, group: int) -> list:
    """Tile a B=1 prefilled per-layer cache to B=group (one shared prompt prefill,
    G divergent continuations). Allocates the G copies; KV for 1.7B at ~700 tokens
    is ~80MB/row, so G=4 costs ~a quarter GB — inside the envelope."""
    from mlx_lm.models.cache import KVCache

    out = []
    for c in cache:
        k, v = c.state  # getter slices to offset
        t = KVCache()
        t.state = (mx.repeat(k, group, axis=0), mx.repeat(v, group, axis=0))
        out.append(t)
    return out


def slice_cache(cache: list, row: int, length: int) -> list:
    """Extract one row's cache truncated to its true length (drops pad garbage
    beyond L_i = prompt_len + n_i - 1; see the M3 plan's design notes)."""
    from mlx_lm.models.cache import KVCache

    out = []
    for c in cache:
        s = KVCache()
        s.state = (c.keys[row : row + 1, :, :length, :], c.values[row : row + 1, :, :length, :])
        out.append(s)
    return out


def sample_batch(logits, sampler):
    """[G, V] logits -> (sampled tokens [G], their logprobs [G]). Same log-softmax
    convention as mlx-lm's generate_step, so gen-time old-logprobs stay comparable."""
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    toks = sampler(logp)
    lps = mx.take_along_axis(logp, toks[:, None], axis=-1).squeeze(-1)
    return toks, lps


def _safe_step(env, action: str):
    """A throwing env/reward fails the turn (reward 0, episode ends, logged), never the
    run — same contract as v0.1 _safe_reward."""
    try:
        return env.step(action)
    except Exception:  # noqa: BLE001 — spec: reward exceptions fail the trajectory only
        print(f"env.step error on action {action[:80]!r}:\n{traceback.format_exc()}")
        return "", 0.0, True


def _parallel_steps(envs, actions):
    """env.step for every row concurrently (CPU sandboxes; GPU is idle here).
    _safe_step preserves the per-trajectory failure contract."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=len(envs)) as ex:
        return list(ex.map(lambda ea: _safe_step(ea[0], ea[1]), zip(envs, actions)))


class RolloutEngine:
    def __init__(self, model, tokenizer, max_tokens=256, temperature=1.0, top_p=1.0):
        from mlx_lm.sample_utils import make_sampler

        self.model = model
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.sampler = make_sampler(temp=temperature, top_p=top_p)
        self._decode_s = self._env_s = 0.0

    def encode(self, prompt: str) -> list[int]:
        messages = [{"role": "user", "content": prompt}]
        try:
            return self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:  # tokenizer without a thinking switch
            return self.tokenizer.apply_chat_template(messages, add_generation_prompt=True)

    def _eos_ids(self) -> set[int]:
        ids = getattr(self.tokenizer, "eos_token_ids", None)
        return set(ids) if ids else {self.tokenizer.eos_token_id}

    def rollout_episode(self, env, seed: int, max_turns: int = 1) -> Trajectory:
        """One full episode, token-in token-out: the model only ever sees tokens it
        generated plus injected obs fragments — history is never re-rendered."""
        from mlx_lm.models.cache import make_prompt_cache

        ids = self.encode(env.reset(seed))
        return self._episode(env, ids, make_prompt_cache(self.model), max_turns)

    def _episode(self, env, feed: list[int], cache, max_turns: int) -> Trajectory:
        from mlx_lm.generate import stream_generate

        eos_ids = self._eos_ids()
        toks: list[int] = []
        lps: list[float] = []
        amask: list[int] = []
        tids: list[int] = []
        rewards: list[float] = []
        texts: list[str] = []
        for turn in range(max_turns):
            gen_toks, gen_lps, parts = [], [], []
            t0 = time.perf_counter()
            for r in stream_generate(
                self.model,
                self.tokenizer,
                prompt=feed,
                max_tokens=self.max_tokens,
                sampler=self.sampler,
                prompt_cache=cache,
            ):
                gen_toks.append(r.token)
                gen_lps.append(float(r.logprobs[r.token]))
                parts.append(r.text)
            self._decode_s += time.perf_counter() - t0
            if not gen_toks:  # degenerate; nothing sampled — end the episode honestly
                break
            action = "".join(parts)
            toks += gen_toks
            lps += gen_lps
            amask += [1] * len(gen_toks)
            tids += [turn] * len(gen_toks)
            texts.append(action)
            t0 = time.perf_counter()
            obs, rew, done = _safe_step(env, action)
            self._env_s += time.perf_counter() - t0
            rewards.append(rew)
            if done or turn == max_turns - 1:
                break
            # stream_generate never fed the last sampled token through the model, so it
            # leads the next prefill; a manual eos closes truncated turns (mask 0).
            glue = [] if gen_toks[-1] in eos_ids else [self.tokenizer.eos_token_id]
            frag = glue + observation_ids(self.tokenizer, obs)
            toks += frag
            lps += [0.0] * len(frag)
            amask += [0] * len(frag)
            tids += [turn + 1] * len(frag)
            feed = gen_toks[-1:] + frag
        return Trajectory(toks, lps, amask, tids, rewards, "\n".join(texts))

    def _decode_turn_batched(self, rows, cache, feed) -> None:
        """Lockstep-decode one turn for all rows from aligned positions. feed: [G, 1].
        Rows whose turn is over keep feeding pad; their tail is garbage beyond
        true_len and is dropped at slice time (M3 plan design notes)."""
        eos_ids = self._eos_ids()
        pad = self.tokenizer.eos_token_id
        for _ in range(self.max_tokens):
            logits = self.model(feed, cache=cache)[:, -1, :]
            toks, lps = sample_batch(logits, self.sampler)
            mx.eval(toks, lps)
            tl, ll = toks.tolist(), lps.tolist()
            nxt = []
            for r, row in enumerate(rows):
                row.absorb(tl[r], ll[r], eos_ids, self.max_tokens)
                # feed the sample next iter only while the turn is still open;
                # the last sample of a finished turn is never fed
                nxt.append(pad if row.turn_over else tl[r])
            if all(r.turn_over for r in rows):
                return
            feed = mx.array(nxt)[:, None]

    def rollout_episode_group_batched(self, envs, seed: int, max_turns: int = 1) -> GroupRollout:
        """G episodes of one seed: turn 1 decodes in lockstep on a tiled cache, the
        turn boundary scores all rows' sandboxes in parallel, and surviving rows
        continue sequentially (M2 path) on their sliced cache row. envs: one
        instance per row (stateful envs); reset(seed) must agree across rows."""
        from mlx_lm.models.cache import make_prompt_cache

        t_dec = t_env = 0.0
        prompts = [e.reset(seed) for e in envs]
        assert all(p == prompts[0] for p in prompts), "Env.reset(seed) must be deterministic"
        ids = self.encode(prompts[0])
        base = make_prompt_cache(self.model)
        t0 = time.perf_counter()
        if len(ids) > 1:
            mx.eval(self.model(mx.array(ids[:-1])[None], cache=base))
        cache = tile_cache(base, len(envs))
        rows = [_Row(prompt_len=len(ids)) for _ in envs]
        self._decode_turn_batched(rows, cache, mx.array([ids[-1]] * len(envs))[:, None])
        t_dec += time.perf_counter() - t0
        # capture lengths BEFORE commit/absorb_obs mutate gen_toks (true_len reads it)
        lengths = [row.true_len for row in rows]
        t0 = time.perf_counter()
        actions = [self.tokenizer.decode(r.gen_toks, skip_special_tokens=True) for r in rows]
        results = _parallel_steps(envs, actions)
        t_env += time.perf_counter() - t0
        for row, action, (obs, rew, done) in zip(rows, actions, results):
            row.commit_turn(0, action, rew, done or not row.gen_toks)
            row.pending_obs = obs
        if max_turns > 1:
            for r_idx, row in enumerate(rows):
                if row.done:
                    continue
                d, e = self._continue_rows(
                    envs[r_idx], row, cache, r_idx, lengths[r_idx], max_turns
                )
                t_dec += d
                t_env += e
        return GroupRollout(prompts[0], ids, [r.to_trajectory() for r in rows], t_dec, t_env)

    def _continue_rows(self, env, row, cache, r_idx, length, max_turns):
        """Turns 2+ for one row: slice its cache at true_len, then run the M2-style
        sequential loop. Turn-2 feed mirrors M2: [last_sample] + glue + obs frag."""
        from mlx_lm.generate import stream_generate

        eos_ids = self._eos_ids()
        dec = env_t = 0.0
        row_cache = slice_cache(cache, r_idx, length)
        obs = row.pending_obs
        feed_head = [row.last_sample]
        for turn in range(1, max_turns):
            glue = [] if row.hit_eos_last else [self.tokenizer.eos_token_id]
            frag = glue + observation_ids(self.tokenizer, obs)
            row.absorb_obs(frag, next_turn=turn)
            feed = feed_head + frag
            gen_toks, gen_lps, parts = [], [], []
            t0 = time.perf_counter()
            for r in stream_generate(
                self.model,
                self.tokenizer,
                prompt=feed,
                max_tokens=self.max_tokens,
                sampler=self.sampler,
                prompt_cache=row_cache,
            ):
                gen_toks.append(r.token)
                gen_lps.append(float(r.logprobs[r.token]))
                parts.append(r.text)
            dec += time.perf_counter() - t0
            if not gen_toks:  # degenerate; end honestly (M2 contract)
                break
            for t, lp in zip(gen_toks, gen_lps):
                row.absorb(t, lp, eos_ids, self.max_tokens)
            action = "".join(parts)
            t0 = time.perf_counter()
            obs, rew, done = _safe_step(env, action)
            env_t += time.perf_counter() - t0
            row.commit_turn(turn, action, rew, done)
            feed_head = [row.last_sample]
            if done or turn == max_turns - 1:
                break
        return dec, env_t

    def rollout_episode_group(
        self, env, seed: int, group_size: int, max_turns: int = 1
    ) -> GroupRollout:
        """G episodes from the same seed (same problem); the shared prompt prefix is
        prefilled once and the KV cache rewound between episodes (v0.1 trick)."""
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

        prompt = env.reset(seed)
        ids = self.encode(prompt)
        cache = make_prompt_cache(self.model)
        trajectories = []
        self._decode_s = self._env_s = 0.0
        for i in range(group_size):
            obs = env.reset(seed)  # re-arm env state for this episode
            assert obs == prompt, "Env.reset(seed) must be deterministic in seed"
            feed = ids if i == 0 else ids[-1:]
            trajectories.append(self._episode(env, feed, cache, max_turns))
            trim_prompt_cache(cache, cache[0].offset - (len(ids) - 1))
        return GroupRollout(prompt, ids, trajectories, self._decode_s, self._env_s)
