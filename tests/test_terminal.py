"""TerminalEnv: generator, sandbox, verifier, env protocol (M5 terminal-RL)."""

from smelt.envs.terminal import TRAIN_TEMPLATES, gen_filter_lines, make_instance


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
