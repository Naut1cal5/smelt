"""smelt CLI: train / smoke / bench."""

import argparse
import json
import time
from pathlib import Path


def _add_train_flags(p):
    p.add_argument("--model", default="qwen3-1.7b")
    p.add_argument(
        "--reward",
        dest="task",
        default="gsm8k",
        help="format | gsm8k | code | code-repair | terminal | hub:<env-id>",
    )
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--group", type=int, default=4)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--max-turns", type=int, default=1, help="episode turn cap (multi-turn envs)")
    p.add_argument(
        "--grad-microbatch",
        type=int,
        default=4,
        help="sequences per gradient forward; bounds logits memory",
    )
    p.add_argument(
        "--no-batched-rollouts",
        dest="batched_rollouts",
        action="store_false",
        help="fall back to the sequential (pre-M3) rollout path",
    )
    p.add_argument(
        "--dynamic-sampling",
        action="store_true",
        help="DAPO-style: resample saturated (zero-advantage) groups, up to 3 tries",
    )
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--kl-beta", type=float, default=0.04)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default=None)
    p.add_argument("--resume", default=None)
    p.add_argument(
        "--polite", action="store_true", help="daytime preset: 8GB cap, group<=4, batch 1"
    )


def _cfg_from(args):
    from smelt.trainer import TrainConfig

    cfg = TrainConfig(
        model=args.model,
        task=args.task,
        steps=args.steps,
        group=args.group,
        batch=args.batch,
        max_tokens=args.max_tokens,
        max_turns=args.max_turns,
        grad_microbatch=args.grad_microbatch,
        batched_rollouts=args.batched_rollouts,
        dynamic_sampling=args.dynamic_sampling,
        temperature=args.temperature,
        lr=args.lr,
        kl_beta=args.kl_beta,
        seed=args.seed,
        run_name=args.run_name,
        resume=args.resume,
    )
    if args.polite:
        cfg.memory_limit_gb = 8.0
        cfg.group = min(cfg.group, 4)
        cfg.batch = 1
        cfg.grad_microbatch = min(
            cfg.grad_microbatch, 2
        )  # cap, don't clobber an explicit lower value
    return cfg


def run_smoke() -> int:
    from smelt import log as flog
    from smelt.trainer import TrainConfig, train

    t0 = time.time()
    # lr/temp/kl tuned empirically on this preset: hotter lr (2e-5+) makes 0.6B collapse
    # (KL explodes, reward -> 0); temp 1.2 un-saturates the baseline so a slope exists.
    cfg = TrainConfig(
        model="qwen3-0.6b",
        task="format",
        steps=20,
        group=4,
        batch=2,
        max_tokens=96,
        temperature=1.2,
        lr=5e-6,
        kl_beta=0.04,
        seed=7,
        memory_limit_gb=6.0,
        checkpoint_every=1000,
        n_examples=64,
        run_name=f"smoke-{time.strftime('%Y%m%d-%H%M%S')}",
    )
    run_dir = train(cfg)
    rows = flog.read_run(run_dir)
    means = [r["reward_mean"] for r in rows]
    sl, peak = flog.slope(means), max(r["peak_gb"] for r in rows)
    wall = time.time() - t0
    print(f"{flog.sparkline(means)}\nslope={sl:+.4f}  peak={peak:.2f}GB  wall={wall:.0f}s")
    ok = sl > 0 and peak < 6.0 and wall < 300
    print("SMOKE PASS" if ok else "SMOKE FAIL")
    return 0 if ok else 1


def run_bench(args) -> int:
    from smelt import log as flog
    from smelt.trainer import TrainConfig, train

    cfg = TrainConfig(
        model=args.model,
        task="format",
        steps=args.steps,
        group=args.group,
        max_tokens=args.max_tokens,
        batch=1,
        checkpoint_every=1000,
        run_name=f"bench-{args.model}-{time.strftime('%Y%m%d-%H%M%S')}",
    )
    rows = flog.read_run(train(cfg))
    steady = rows[1:] or rows  # drop warmup step
    print(
        json.dumps(
            {
                "model": args.model,
                "steps": args.steps,
                "group": args.group,
                "max_tokens": args.max_tokens,
                "tokens_per_s": sum(r["tokens_per_s"] for r in steady) / len(steady),
                "step_s": sum(r["step_s"] for r in steady) / len(steady),
                "peak_gb": max(r["peak_gb"] for r in rows),
            },
            indent=2,
        )
    )
    return 0


def run_eval(args) -> int:
    import mlx.core as mx
    from mlx.utils import tree_unflatten

    from smelt.envs import get_env
    from smelt.rollout import RolloutEngine
    from smelt.trainer import TrainConfig, load_model

    model, tokenizer = load_model(TrainConfig(model=args.model))
    if args.adapter:
        adapter = Path(args.adapter) / "adapter.safetensors"
        model.update(tree_unflatten(list(mx.load(str(adapter)).items())))
    engine = RolloutEngine(model, tokenizer, max_tokens=args.max_tokens, temperature=0.0)
    env = get_env(args.env, split=args.split)
    rewards, turns = [], []
    for i in range(args.episodes):
        # same episode-seed formula as the M1 as_examples bridge, so evals stay
        # comparable across the M2 boundary (baseline vs adapter, pre vs post M2)
        traj = engine.rollout_episode(env, seed=args.seed * 100003 + i, max_turns=args.max_turns)
        rewards.append(traj.reward)
        turns.append(len(traj.turn_rewards))
        print(f"episode {i + 1}/{args.episodes}  reward={traj.reward:.3f}")
    print(
        json.dumps(
            {
                "env": args.env,
                "model": args.model,
                "adapter": args.adapter,
                "episodes": len(rewards),
                "reward_mean": sum(rewards) / max(len(rewards), 1),
                "turns_mean": sum(turns) / max(len(turns), 1),
            },
            indent=2,
        )
    )
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="smelt", description="Agentic RL post-training on Apple Silicon"
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    _add_train_flags(sub.add_parser("train", help="run GRPO training"))
    sub.add_parser("smoke", help="20-step 0.6B gate: reward slope > 0, peak < 6GB, < 5min")
    b = sub.add_parser("bench", help="short timed run; prints tokens/s, step wall-clock, peak mem")
    b.add_argument("--model", default="qwen3-1.7b")
    b.add_argument("--steps", type=int, default=5)
    b.add_argument("--group", type=int, default=4)
    b.add_argument("--max-tokens", type=int, default=256)
    e = sub.add_parser("eval", help="held-out env eval: greedy decode, mean reward")
    e.add_argument("--env", required=True, help="code | code-repair | hub:<env-id>")
    e.add_argument("--model", default="qwen3-1.7b")
    e.add_argument("--adapter", default=None, help="run dir containing adapter.safetensors")
    e.add_argument("--episodes", type=int, default=50)
    e.add_argument("--max-tokens", type=int, default=512)
    e.add_argument("--max-turns", type=int, default=1, help="episode turn cap (multi-turn envs)")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--split", default="test", help="test | test-template (terminal)")
    args = p.parse_args(argv)
    if args.cmd == "train":
        from smelt.trainer import train

        train(_cfg_from(args))
        return 0
    if args.cmd == "smoke":
        return run_smoke()
    if args.cmd == "eval":
        return run_eval(args)
    return run_bench(args)


if __name__ == "__main__":
    raise SystemExit(main())
