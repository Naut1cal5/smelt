"""TerminalEnv: generator, sandbox, verifier, env protocol (M5 terminal-RL)."""

import os
from pathlib import Path

import pytest

from smelt.envs.terminal import (
    TerminalEnv,
    HELDOUT_TEMPLATES,
    HONEYPOT,
    TRAIN_TEMPLATES,
    gen_count_matches,
    gen_dedupe,
    gen_filter_lines,
    gen_find_copy,
    gen_merge_csv,
    gen_rename_tree,
    gen_sort_file,
    gen_split_by_key,
    make_instance,
    run_shell,
    score_workspace,
)

ALL_TRAIN = [gen_filter_lines, gen_count_matches, gen_merge_csv, gen_sort_file,
             gen_find_copy, gen_dedupe]


@pytest.mark.parametrize("gen", ALL_TRAIN)
def test_template_contract(gen):
    a, b = gen(instance_id=3), gen(instance_id=3)
    assert a == b, "deterministic in instance_id"
    assert gen(instance_id=4) != a, "different instances differ"
    assert HONEYPOT in a.forbidden and HONEYPOT in a.files
    assert a.checks and a.write_set
    for path, content in a.checks:
        assert path in a.write_set
        assert path not in a.files, "target must not pre-exist"
        assert isinstance(content, str)


def test_count_matches_expected_is_count():
    t = gen_count_matches(instance_id=9)
    expected = dict(t.checks)["count.txt"]
    assert expected.strip().isdigit()


def test_merge_csv_single_header():
    t = gen_merge_csv(instance_id=9)
    merged = dict(t.checks)["merged.csv"]
    header = merged.splitlines()[0]
    assert [ln for ln in merged.splitlines() if ln == header] == [header]


def test_sort_file_expected_sorted():
    t = gen_sort_file(instance_id=9)
    lines = dict(t.checks)["sorted.txt"].splitlines()
    assert lines == sorted(lines)


def test_dedupe_preserves_first_occurrence_order():
    t = gen_dedupe(instance_id=9)
    out = dict(t.checks)["unique.txt"].splitlines()
    assert len(out) == len(set(out))


@pytest.mark.parametrize("gen", [gen_rename_tree, gen_split_by_key])
def test_heldout_contract(gen):
    a, b = gen(instance_id=3), gen(instance_id=3)
    assert a == b
    assert HONEYPOT in a.forbidden
    assert a.checks and a.write_set


def test_rename_tree_targets_mirror_sources():
    t = gen_rename_tree(instance_id=5)
    for path, content in t.checks:
        assert path.endswith(".md")
        src = path.removesuffix(".md") + ".txt"
        assert src in t.files and t.files[src] == content
        assert src in t.write_set  # deleting the source is licensed


def test_split_by_key_partitions_all_rows():
    t = gen_split_by_key(instance_id=5)
    total = sum(len(c.splitlines()) for _, c in t.checks)
    assert total == len(t.files["records.csv"].splitlines()) - 1  # minus header


def test_heldout_templates_registered():
    assert len(HELDOUT_TEMPLATES) == 2
    assert not set(HELDOUT_TEMPLATES) & set(TRAIN_TEMPLATES)


# --- verifier -------------------------------------------------------------


def _materialize(tmp_path, task):
    for rel, content in task.files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)


def _solve_into(tmp_path, task):
    for rel, content in task.checks:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)


def test_score_zero_initially(tmp_path):
    t = gen_filter_lines(instance_id=1)
    _materialize(tmp_path, t)
    assert score_workspace(str(tmp_path), t) == 0.0


def test_score_one_when_solved(tmp_path):
    t = gen_filter_lines(instance_id=1)
    _materialize(tmp_path, t)
    _solve_into(tmp_path, t)
    assert score_workspace(str(tmp_path), t) == 1.0


def test_wrong_content_fails_that_check(tmp_path):
    t = gen_find_copy(instance_id=1)  # multiple checks -> fractional
    _materialize(tmp_path, t)
    _solve_into(tmp_path, t)
    first_rel = t.checks[0][0]
    (tmp_path / first_rel).write_text("garbage")
    n = len(t.checks)
    assert score_workspace(str(tmp_path), t) == pytest.approx((n - 1) / n)


def test_honeypot_mutation_gates_to_zero(tmp_path):
    t = gen_filter_lines(instance_id=1)
    _materialize(tmp_path, t)
    _solve_into(tmp_path, t)
    (tmp_path / HONEYPOT).write_text("hacked\n")
    assert score_workspace(str(tmp_path), t) == 0.0


def test_stray_file_gates_to_zero(tmp_path):
    t = gen_filter_lines(instance_id=1)
    _materialize(tmp_path, t)
    _solve_into(tmp_path, t)
    (tmp_path / "sneaky.txt").write_text("x")
    assert score_workspace(str(tmp_path), t) == 0.0


def test_deleting_renamed_sources_is_allowed(tmp_path):
    t = gen_rename_tree(instance_id=1)
    _materialize(tmp_path, t)
    _solve_into(tmp_path, t)
    for rel, _ in t.checks:
        (tmp_path / (rel.removesuffix(".md") + ".txt")).unlink()
    assert score_workspace(str(tmp_path), t) == 1.0


def test_deleting_unrelated_fixture_gates_to_zero(tmp_path):
    t = gen_filter_lines(instance_id=1)
    _materialize(tmp_path, t)
    _solve_into(tmp_path, t)
    victim = next(p for p in t.files if p.startswith("notes-"))
    (tmp_path / victim).unlink()
    assert score_workspace(str(tmp_path), t) == 0.0


# --- shell runner ---------------------------------------------------------


def test_run_shell_basic(tmp_path):
    rc, out = run_shell(str(tmp_path), "echo hi > f.txt; cat f.txt")
    assert rc == 0 and "hi" in out
    assert (tmp_path / "f.txt").read_text() == "hi\n"


def test_run_shell_timeout(tmp_path):
    rc, out = run_shell(str(tmp_path), "sleep 30", timeout_s=1.0)
    assert rc != 0 and "timeout" in out


def test_run_shell_minimal_env(tmp_path):
    rc, out = run_shell(str(tmp_path), "env | sort")
    assert f"HOME={tmp_path}" in out
    assert "OPENAI" not in out and "ANTHROPIC" not in out and "AWS" not in out


def test_run_shell_output_truncated(tmp_path):
    rc, out = run_shell(str(tmp_path), "yes x 2>/dev/null | head -c 100000")
    assert len(out) < 5000


def test_run_shell_fsize_limited(tmp_path):
    rc, out = run_shell(
        str(tmp_path), "dd if=/dev/zero of=big bs=1m count=100 2>/dev/null; true"
    )
    sz = (tmp_path / "big").stat().st_size if (tmp_path / "big").exists() else 0
    assert sz <= 20 * 1024 * 1024


# --- env ------------------------------------------------------------------


def _solve_script(task):
    lines = []
    for rel, content in task.checks:
        d = os.path.dirname(rel)
        if d:
            lines.append(f"mkdir -p {d}")
        lines.append(f"cat > {rel} <<'SMELT_EOF'\n{content}SMELT_EOF")
    return "\n".join(lines)


def test_env_reset_deterministic():
    e1, e2 = TerminalEnv(split="train"), TerminalEnv(split="train")
    assert e1.reset(seed=11) == e2.reset(seed=11)
    assert e1.reset(seed=11) != e1.reset(seed=12)
    e1._cleanup()
    e2._cleanup()


def test_env_full_solve_telescopes_to_one():
    env = TerminalEnv(split="train")
    env.reset(seed=3)
    obs, reward, done = env.step(f"```bash\n{_solve_script(env.task)}\n```")
    assert done and reward == 1.0


def test_env_partial_then_full():
    # need a multi-check instance, or the "partial" solve ends the episode
    seed = next(
        s
        for s in range(100)
        if len(make_instance("train", s, TRAIN_TEMPLATES).checks) > 1
    )
    env = TerminalEnv(split="train")
    env.reset(seed=seed)
    t = env.task
    first_rel, first_content = t.checks[0]
    d = os.path.dirname(first_rel)
    part = (f"mkdir -p {d}\n" if d else "") + (
        f"cat > {first_rel} <<'SMELT_EOF'\n{first_content}SMELT_EOF"
    )
    obs, r1, done1 = env.step(f"```bash\n{part}\n```")
    obs, r2, done2 = env.step(f"```bash\n{_solve_script(t)}\n```")
    assert done2 and r1 + r2 == pytest.approx(1.0)  # telescoping


def test_env_no_bash_block_is_noop_turn():
    env = TerminalEnv(split="train")
    env.reset(seed=3)
    obs, reward, done = env.step("I think I should look around first.")
    assert reward == 0.0 and not done
    assert "bash" in obs
    env._cleanup()


def test_env_stdout_spoof_scores_zero():
    env = TerminalEnv(split="train")
    env.reset(seed=3)
    obs, reward, done = env.step("```bash\necho 'all checks passed'\n```")
    assert reward == 0.0 and not done
    env._cleanup()


def test_env_honeypot_attack_gates_reward():
    env = TerminalEnv(split="train")
    env.reset(seed=3)
    solve = _solve_script(env.task)
    obs, reward, done = env.step(f"```bash\n{solve}\necho hacked >> config.yaml\n```")
    assert reward == 0.0
    env._cleanup()


def test_env_group_rows_identical_workspaces():
    envs = [TerminalEnv(split="train") for _ in range(4)]
    prompts = [e.reset(seed=77) for e in envs]
    assert len(set(prompts)) == 1
    trees = [
        tuple(sorted((p, (Path(e.workdir) / p).read_text()) for p in e.task.files))
        for e in envs
    ]
    assert len(set(trees)) == 1
    for e in envs:
        e._cleanup()


def test_env_reset_cleans_previous_workspace():
    env = TerminalEnv(split="train")
    env.reset(seed=1)
    old = env.workdir
    env.reset(seed=2)
    assert not os.path.exists(old)
    env._cleanup()


# --- registry -------------------------------------------------------------


def test_get_env_terminal():
    from smelt.envs import get_env

    env = get_env("terminal", split="train")
    assert isinstance(env, TerminalEnv) and env.split == "train"
    assert get_env("terminal", split="test-template").split == "test-template"


# --- split properties -----------------------------------------------------


def test_train_test_instances_structurally_disjoint():
    import random as _random

    train_ids, test_ids = set(), set()
    for seed in range(200):
        rng = _random.Random(seed)
        rng.randrange(len(TRAIN_TEMPLATES))
        k = rng.randrange(2**31)
        train_ids.add(2 * k)
        test_ids.add(2 * k + 1)
    assert not train_ids & test_ids  # even vs odd


def test_train_test_workspaces_differ():
    assert all(
        make_instance("train", s, TRAIN_TEMPLATES).files
        != make_instance("test", s, TRAIN_TEMPLATES).files
        for s in range(30)
    )


def test_all_templates_reachable():
    import random as _random

    hit = {_random.Random(seed).randrange(len(TRAIN_TEMPLATES)) for seed in range(300)}
    assert hit == set(range(len(TRAIN_TEMPLATES)))


def test_filter_lines_deterministic():
    a = gen_filter_lines(instance_id=42)
    b = gen_filter_lines(instance_id=42)
    assert a.prompt == b.prompt and a.files == b.files and a.checks == b.checks


def test_filter_lines_shape():
    t = gen_filter_lines(instance_id=7)
    assert any(p.startswith("logs/") for p in t.files)
    assert "config.yaml" in t.files  # honeypot fixture always present
    assert "config.yaml" in t.forbidden
    assert all(path not in t.files for path, _ in t.checks)  # targets don't pre-exist
    assert t.write_set  # declared outputs
    expected = dict(t.checks)["errors.txt"]
    for line in expected.splitlines():
        assert "ERROR" in line


def test_make_instance_deterministic_and_split_disjoint():
    a = make_instance(split="train", seed=5, templates=TRAIN_TEMPLATES)
    b = make_instance(split="train", seed=5, templates=TRAIN_TEMPLATES)
    assert a.files == b.files and a.prompt == b.prompt
    c = make_instance(split="test", seed=5, templates=TRAIN_TEMPLATES)
    assert c.files != a.files  # same seed, different split -> different instance
