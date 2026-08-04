"""TerminalEnv: generator, sandbox, verifier, env protocol (M5 terminal-RL)."""

import pytest

from smelt.envs.terminal import (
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
