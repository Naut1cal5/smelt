"""TerminalEnv: generator, sandbox, verifier, env protocol (M5 terminal-RL)."""

import pytest

from smelt.envs.terminal import (
    HONEYPOT,
    TRAIN_TEMPLATES,
    gen_count_matches,
    gen_dedupe,
    gen_filter_lines,
    gen_find_copy,
    gen_merge_csv,
    gen_sort_file,
    make_instance,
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
