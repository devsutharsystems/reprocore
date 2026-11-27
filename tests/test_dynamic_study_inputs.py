"""Task 025 sampling, dataset boundaries and immutable input identity tests."""

import json
import random
import subprocess
from copy import deepcopy
from hashlib import sha256
from itertools import chain

import pytest

from reprocore.data.wikitext import Article, ArticleDataset
from reprocore.optim import dynamic_study_inputs as study
from reprocore.optim.dynamic_candidates import _seed
from reprocore.optim.dynamic_checkpoint import _json_bytes, record_sha256


def document(i, prefix="train", *, same=False):
    content = bytes([0 if same else i]) * 5 + bytes([10 if same else 128 + i]) * 5
    return Article(
        f"{prefix}:{i}", str(i), i, sha256(content).hexdigest(), content, True
    )


def test_key_derivation():
    key = "task022/v1|270|calibration|20"
    assert study.private_seed(key) == int(sha256(key.encode()).hexdigest()[:16], 16)
    assert study.private_seed(key) == _seed(key)
    assert study.private_seed(key) != study.private_seed(key.replace("|20", "|40"))


def test_frozen_calibration_and_schedules_are_reproducible_and_disjoint():
    dataset = ArticleDataset(tuple(document(i) for i in range(40)), 4)
    config = study.load_config()
    config.update(train_windows=80, batch_size=2)
    config["training"]["max_steps"] = 4
    original_rng = random.getstate()
    plan = study.sampling_plan(config, dataset)
    assert plan == study.sampling_plan(config, dataset)
    assert not plan["audit"]["duplicate_text_groups"]
    assert original_rng == random.getstate()
    calib = [
        i
        for event in plan["calibration"]
        for rows in event["batches"].values()
        for i in rows
    ]
    warm, continuation = (
        list(chain.from_iterable(plan[name])) for name in ("warm_start", "continuation")
    )
    assert len(set(calib + warm + continuation)) == 40
    assert plan["audit"]["eligible"] == 56
    for event in plan["calibration"]:
        windows = [
            plan["windows"][i] for i in chain.from_iterable(event["batches"].values())
        ]
        assert len({w["document_id"] for w in windows}) == 6
    assert [e["step"] for e in plan["calibration"]] == [0, 20, 40, 60]


@pytest.mark.parametrize("other_role", ["calibration", "continuation"])
def test_single_training_draw_fails_on_cross_role_duplicate(monkeypatch, other_role):
    dataset = ArticleDataset(tuple(document(i) for i in range(40)), 4)
    config = study.load_config()
    config.update(train_windows=80, batch_size=2)
    config["training"]["max_steps"] = 4
    plan = study.sampling_plan(config, dataset)
    warm_index = plan["warm_start"][0][0]
    other_index = (
        plan["calibration"][0]["batches"]["A"][0]
        if other_role == "calibration"
        else plan["continuation"][0][0]
    )
    record = dataset.example_record
    duplicate_hash = record(other_index)["example_sha256"]
    draws = []
    original_sample = random.Random.sample

    def sample(rng, population, k):
        if k == 16:
            draws.append(k)
        return original_sample(rng, population, k)

    def inject_duplicate(index):
        row = record(index)
        if index == warm_index:
            row["example_sha256"] = duplicate_hash
        return row

    monkeypatch.setattr(dataset, "example_record", inject_duplicate)
    monkeypatch.setattr(random.Random, "sample", sample)
    with pytest.raises(
        ValueError, match=rf"duplicate example content {duplicate_hash}"
    ) as exc:
        study.sampling_plan(config, dataset)
    assert "warm_start" in str(exc.value) and other_role in str(exc.value)
    assert draws == [16]


def test_role_validation_rejects_calibration_text_and_index_reuse():
    records = [
        {"document_id": f"train:{index}", "example_sha256": "same"}
        for index in range(2)
    ]
    with pytest.raises(ValueError, match="duplicate example content .*calibration"):
        study.validate_sampling_roles({"calibration": [0, 1]}, records)
    with pytest.raises(
        ValueError, match="exact-window index overlap .*warm_start.*continuation"
    ):
        study.validate_sampling_roles({"warm_start": [0], "continuation": [0]}, records)
    with pytest.raises(ValueError, match="exact-window index overlap .*warm_start"):
        study.validate_sampling_roles({"warm_start": [0, 0]}, records)
    recorded = study.validate_sampling_roles({"warm_start": [0, 1]}, records)
    assert recorded["duplicate_text_groups"]["same"] == [
        {"index": 0, "role": "warm_start"},
        {"index": 1, "role": "warm_start"},
    ]


def test_collided_draw_is_retried_and_exhaustion_is_explicit():
    dataset = ArticleDataset(tuple(document(i) for i in range(3)), 4)
    records = [dataset.example_record(i) for i in range(len(dataset))]
    events, accepted = study.calibration_plan(dataset, records, [0, 20], 270, 1, 1024)
    assert len(accepted) == 6
    assert events[1]["attempts"] > 1
    assert all(
        row["repeated_indices"] or row["repeated_hashes"]
        for row in events[1]["rejections"]
    )
    identical = ArticleDataset(tuple(document(i, same=True) for i in range(3)), 4)
    records = [identical.example_record(i) for i in range(len(identical))]
    with pytest.raises(ValueError, match="calibration step 0 exhausted 4"):
        study.calibration_plan(identical, records, [0], 270, 1, 4)


def test_planned_grid_and_actual_model_layout():
    config = study.load_config()
    layout = study.model_layout(config)
    rows = study.run_matrix(config, layout, {"validation_targets": "a" * 64})
    assert len(rows) == len({r["id"] for r in rows}) == 36
    assert len(layout["matrices"]) == 12
    assert layout["exact_feasible_rank_vectors"] == 37_994_891
    assert config["initialization_seeds"] == [260, 262, 264, 266]
    assert {r["arm"]["state_bytes"] for r in rows} == {209088, 191072, 176736, 701072}
    streams = []
    for seed in config["initialization_seeds"]:
        block = [r for r in rows if r["seed"] == seed]
        assert len(block) == 9
        assert len({r["warm_start_id"] for r in block}) == 1
        assert sum(r["arm"]["state_bytes"] == 209088 for r in block) == 6
        assert {r["validation_tokens"] for r in block} == {119040}
        assert all(r["warm_model_sha256"] is None for r in block)
        assert {tuple(r["calibration_steps"]) for r in block} == {
            (),
            (0,),
            (0, 20, 40, 60),
        }
        streams.extend(
            event["rank_key"] for r in block for event in r["random_streams"]
        )
    assert len(streams) == len(set(streams)) == 24


def test_dataset_adapter_opens_only_expected_split_paths(tmp_path, monkeypatch):
    from types import SimpleNamespace

    full, subset = (
        tmp_path / entity / "dataset_manifest.json" for entity in ("full", "subset")
    )
    config = study.load_config()
    expected = {"verified_partitions": ["train", "validation"]}
    for path, contents, field in (
        (full, {}, "historical_full_manifest_sha256"),
        (subset, expected, "historical_train_validation_manifest_sha256"),
    ):
        path.parent.mkdir()
        path.write_text(json.dumps(contents))
        config[field] = sha256(path.read_bytes()).hexdigest()
    for name in ("train", "validation"):
        (tmp_path / f"{name}-00000-of-00001.parquet").touch()
    original = type(tmp_path).open

    def opened(path, *args, **kwargs):
        assert path.name != "test-00000-of-00001.parquet"
        return original(path, *args, **kwargs)

    def verified(directory, source, context, reference):
        assert directory == tmp_path
        assert source.revision == config["dataset"]["revision"]
        assert context == 64 and reference == {}
        return SimpleNamespace(
            manifest=expected, datasets={"train": [], "validation": []}
        )

    monkeypatch.setattr(type(tmp_path), "open", opened)
    monkeypatch.setattr(study, "load_wikitext_train_validation", verified)
    assert study.load_corpus(config, tmp_path, full, subset).manifest == expected
    wrong = deepcopy(config)
    wrong["dataset"]["revision"] = "0" * 40
    with pytest.raises(ValueError, match="pinned WikiText"):
        study.load_corpus(wrong, tmp_path, full, subset)
    (tmp_path / "validation-00000-of-00001.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="validation shard unavailable"):
        study.load_corpus(config, tmp_path, full, subset)
    subset.write_text("{}")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        study.load_corpus(config, tmp_path, full, subset)


def test_freeze_rejects_overwrite_tampering_protocol_and_source(tmp_path, monkeypatch):
    source = {"sha256": "b"}
    comparison = {"reference_freeze_sha256": "d"}
    bundle = {
        "schema": study.FREEZE_SCHEMA,
        "protocol_sha256": "a",
        "source": source,
        "v2_comparison": comparison,
        "supersedes_freeze_sha256": "d",
    }
    monkeypatch.setattr(study, "source_identity", lambda: source)
    monkeypatch.setattr(study, "compare_v2", lambda *_: comparison)
    directory = tmp_path / "freeze"
    digest = study.seal_freeze(directory, bundle)
    assert study.read_freeze(directory) == (bundle, record_sha256(bundle))
    with pytest.raises(FileExistsError):
        study.seal_freeze(directory, bundle)
    with pytest.raises(ValueError, match="protocol hash mismatch"):
        study.validate_freeze(directory, {"protocol_sha256": "c"}, None)
    monkeypatch.setattr(study, "source_identity", lambda: {"sha256": "d"})
    with pytest.raises(ValueError, match="source fingerprint"):
        study.validate_freeze(directory, {"protocol_sha256": "a"}, None)
    assert study.read_freeze(directory)[1] == digest
    (directory / "freeze.json").write_text("{}")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        study.read_freeze(directory)


def test_archived_v2_is_comparison_only_and_all_scientific_fields_must_match(
    tmp_path, monkeypatch
):
    scientific = {
        "config": {"seeds": [260, 262, 264, 266]},
        "config_sha256": "config",
        "protocol_sha256": "protocol",
        "corpus": {"train": "a"},
        "layout": {"rank": 4},
        "sampling": {"warm_start": [[2, 7]]},
        "batch_sha256": "batches",
        "validation_batches": 233,
        "validation_order": "ordered",
        "run_matrix": [{"status": "PLANNED"}],
    }
    archived = {"schema": study.REFERENCE_SCHEMA, **scientific}
    archived_digest = record_sha256(archived)
    monkeypatch.setitem(
        study.HISTORICAL_FREEZES, study.REFERENCE_SCHEMA, archived_digest
    )
    (tmp_path / "freeze.json").write_bytes(_json_bytes(archived))
    (tmp_path / "seal.json").write_bytes(
        _json_bytes(
            {"schema": study.REFERENCE_SCHEMA, "freeze_sha256": archived_digest}
        )
    )
    assert study.compare_v2(scientific, tmp_path) == {
        "reference_freeze_sha256": archived_digest,
        "matched_fields_sha256": {
            key: record_sha256(value) for key, value in scientific.items()
        },
    }
    with pytest.raises(ValueError, match="v1/v2 are historical"):
        study.validate_freeze(tmp_path, {}, None)
    for field in scientific:
        with pytest.raises(ValueError, match=f"differs .* {field}$"):
            study.compare_v2({**scientific, field: None}, tmp_path)


@pytest.fixture
def git_source(tmp_path, monkeypatch):
    # A disposable Git history for testing provenance. The ReproCore checkout is untouched.
    repo = tmp_path / "git-fixture"
    repo.mkdir()

    def git(*args, **kwargs):
        return (
            subprocess.check_output(["git", "-C", str(repo), *args], **kwargs)
            .decode()
            .strip()
        )

    git("init", "-q")
    git("config", "user.name", "Fixture")
    git("config", "user.email", "fixture@example.invalid")
    for name in (
        study.CONFIG,
        study.SCRIPT,
        study.PROTOCOL,
        study.DESIGN,
        "pyproject.toml",
        "configs/wikitext2_pilot.yaml",
        "reprocore/__init__.py",
        ".gitignore",
    ):
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("results/\n" if name == ".gitignore" else f"{name}\n")
    git("add", ".")
    tree = git("write-tree")
    commit = git("commit-tree", tree, "-m", "fixture", stderr=subprocess.PIPE)
    git("update-ref", "HEAD", commit)
    monkeypatch.setattr(study, "ROOT", repo)
    return repo, git, commit


def test_commit_source_identity_checks_bytes_and_ignores_generated_results(git_source):
    repo, git, commit = git_source
    results = repo / "results"
    results.mkdir()
    (results / "report.json").write_text("{}")
    identity = study.source_identity()
    assert identity["git_head"] == commit
    assert identity["kind"] == "clean_committed_git_tree"
    assert (
        identity["files"][study.SCRIPT]
        == sha256((repo / study.SCRIPT).read_bytes()).hexdigest()
    )
    git("update-index", "--assume-unchanged", study.SCRIPT)
    (repo / study.SCRIPT).write_text("different working bytes")
    assert not git("status", "--porcelain")
    with pytest.raises(ValueError, match="working source bytes differ from HEAD"):
        study.source_identity()


@pytest.mark.parametrize("change", ["untracked", "unstaged", "staged"])
def test_dirty_source_refuses_seal_before_publication(git_source, tmp_path, change):
    repo, git, _ = git_source
    source = study.source_identity()
    path = repo / ("reprocore/new.py" if change == "untracked" else study.SCRIPT)
    path.write_text("uncommitted source bytes")
    if change == "staged":
        git("add", str(path.relative_to(repo)))
    output = tmp_path / "never-created"
    with pytest.raises(ValueError, match="requires a clean committed checkout"):
        study.seal_freeze(output, {"schema": study.FREEZE_SCHEMA, "source": source})
    assert not output.exists()


def test_clean_commit_seal_and_validation_recheck_source_and_runtime(
    git_source, tmp_path, monkeypatch
):
    _, _, commit = git_source
    runtime_checks = []
    config = {"protocol_sha256": "protocol"}
    scientific = {"config": config, **config}
    comparison = {"reference_freeze_sha256": "archive", "matched_fields_sha256": {}}
    monkeypatch.setattr(study, "build_scientific_inputs", lambda *_: (scientific, None))
    monkeypatch.setattr(study, "compare_v2", lambda *_: comparison)

    def environment(_):
        runtime_checks.append(1)
        return {"cpu": "fixture", "threads": 2}

    monkeypatch.setattr(study, "environment", environment)
    bundle, _ = study.build_freeze(config, None)
    assert bundle["source"]["git_head"] == commit
    directory = tmp_path / "freeze"
    digest = study.seal_freeze(directory, bundle)
    assert runtime_checks == [1]
    assert study.validate_freeze(directory, config, None) == (bundle, digest, None)
    assert runtime_checks == [1, 1]
    monkeypatch.setattr(
        study, "environment", lambda _: {"cpu": "fixture", "threads": 4}
    )
    with pytest.raises(ValueError, match="runtime mismatch"):
        study.validate_freeze(directory, config, None)


def test_macos_hardware_probe_is_bounded_cached_and_fail_closed(monkeypatch):
    calls = []
    result = {
        "SPHardwareDataType": [
            {
                "chip_type": "Apple M2",
                "physical_memory": "8 GB",
                "machine_model": "Mac14,2",
                "serial_number": "excluded",
            }
        ]
    }

    def probe(args, *, timeout):
        calls.append((args, timeout))
        return json.dumps(result).encode()

    monkeypatch.setattr(study.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(study.subprocess, "check_output", probe)
    study._hardware_identity.cache_clear()
    try:
        assert study._hardware_identity() == {
            "cpu": "Apple M2",
            "memory": "8 GB",
            "hardware_model": "Mac14,2",
        }
        study._hardware_identity()
        assert len(calls) == 1
        args, timeout = calls[0]
        assert args[1:5] == ["-detailLevel", "mini", "-timeout", "1"]
        assert timeout == 3
        study._hardware_identity.cache_clear()
        result["SPHardwareDataType"][0].pop("physical_memory")
        with pytest.raises(
            ValueError, match="could not verify local macOS hardware identity"
        ):
            study._hardware_identity()
    finally:
        study._hardware_identity.cache_clear()
