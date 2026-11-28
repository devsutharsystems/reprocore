"""Task 025 sampling, dataset boundaries and immutable input identity tests."""

import ctypes
import errno
import json
import random
import subprocess
from copy import deepcopy
from hashlib import sha256
from itertools import chain
from types import SimpleNamespace

import pytest

from reprocore.data.wikitext import Article, ArticleDataset
from reprocore.optim import _macos_hardware as macos
from reprocore.optim import dynamic_study_inputs as study
from reprocore.optim.dynamic_candidates import _seed
from reprocore.optim.dynamic_checkpoint import _json_bytes, record_sha256
from reprocore.optim.dynamic_study_policy import (
    POLICY_RATIONALE,
    POLICY_SHA256,
    POLICY_SOURCE,
    load_execution_fields,
)

ROOT = study.ROOT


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
    config = study.load_config()
    bundle = {
        "schema": study.FREEZE_SCHEMA,
        "protocol_sha256": "a",
        "source": source,
        "runtime": {},
        "v2_comparison": comparison,
        "supersedes_freeze_sha256": "d",
        "config": config,
        **load_execution_fields(ROOT, config),
    }
    monkeypatch.setattr(study, "source_identity", lambda: source)
    monkeypatch.setattr(
        study,
        "_freeze_lineage",
        lambda *_: {"supersedes_freeze_sha256": "d", "v2_comparison": comparison},
    )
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
    with pytest.raises(ValueError, match="v1/v2/v3/v4/v5 are historical"):
        study.validate_freeze(tmp_path, {}, None)
    for field in scientific:
        with pytest.raises(ValueError, match=f"differs .* {field}$"):
            study.compare_v2({**scientific, field: None}, tmp_path)

    v4, v5 = (tmp_path / version for version in ("v4", "v5"))
    runtime = {"cpu": "Apple M2", "memory": "8 GB", "hardware_model": "Mac14,2"}
    monkeypatch.setattr(study, "REFERENCE_V4", v4)
    monkeypatch.setattr(study, "REFERENCE_V5", v5)

    def write_archive(path, schema, science):
        bundle = {"schema": schema, "runtime": runtime, **science}
        digest = record_sha256(bundle)
        (path / "freeze.json").write_bytes(_json_bytes(bundle))
        (path / "seal.json").write_bytes(
            _json_bytes({"schema": schema, "freeze_sha256": digest})
        )
        return bundle, digest

    for path, schema in ((v4, study.V4_SCHEMA), (v5, study.V5_SCHEMA)):
        path.mkdir()
        bundle, digest = write_archive(path, schema, scientific)
        monkeypatch.setitem(study.HISTORICAL_FREEZES, schema, digest)
        assert study.read_freeze(path, historical=True) == (bundle, digest)
        with pytest.raises(ValueError, match="v1/v2/v3/v4/v5 are historical"):
            study.validate_freeze(path, {}, None)

    lineage = study._freeze_lineage(scientific, runtime, tmp_path)
    assert lineage["supersedes_freeze_sha256"] == digest
    assert lineage["v2_comparison"] == study.compare_v2(scientific, tmp_path)
    assert lineage["v5_comparison"] == {
        "reference_freeze_sha256": digest,
        "matched_fields_sha256": lineage["v2_comparison"]["matched_fields_sha256"],
    }
    assert (
        lineage["v4_comparison"]["reference_freeze_sha256"]
        == study.HISTORICAL_FREEZES[study.V4_SCHEMA]
    )
    assert lineage["resource_preflight"]["estimator"] == study.ESTIMATOR
    assert lineage["resource_preflight"]["samples"] == list(study.SAMPLES)
    assert lineage["resource_preflight"]["archives_sha256"] == study.ARCHIVES
    assert lineage["resource_preflight"]["timing_bound"] == study.TIMING_BOUND
    for field in runtime:
        with pytest.raises(ValueError, match="v6 runtime differs"):
            study._freeze_lineage(scientific, {**runtime, field: "changed"}, tmp_path)
    for field in scientific:
        _, changed_digest = write_archive(
            v5, study.V5_SCHEMA, {**scientific, field: None}
        )
        with pytest.raises(ValueError, match="v1/v2/v3/v4/v5 are historical"):
            study.read_freeze(v5, historical=True)
        monkeypatch.setitem(study.HISTORICAL_FREEZES, study.V5_SCHEMA, changed_digest)
        with pytest.raises(ValueError, match=f"scientific field differs .* {field}$"):
            study._freeze_lineage(scientific, runtime, tmp_path)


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
        POLICY_SOURCE,
        POLICY_RATIONALE,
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
        if name == POLICY_SOURCE:
            path.write_bytes((ROOT / name).read_bytes())
        else:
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
    assert identity["files"][POLICY_SOURCE] == POLICY_SHA256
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
    config = json.loads((ROOT / study.CONFIG).read_bytes())
    scientific = {"config": config, "protocol_sha256": config["protocol_sha256"]}
    monkeypatch.setattr(study, "build_scientific_inputs", lambda *_: (scientific, None))
    monkeypatch.setattr(
        study, "_freeze_lineage", lambda *_: {"supersedes_freeze_sha256": "archive"}
    )

    def environment(_, **_kwargs):
        runtime_checks.append(1)
        return {**MAC_HARDWARE, "threads": 2}

    monkeypatch.setattr(study, "environment", environment)
    bundle, _ = study.build_freeze(config, None)
    assert bundle["source"]["git_head"] == commit
    directory = tmp_path / "freeze"
    digest = study.seal_freeze(directory, bundle)
    assert runtime_checks == [1]
    assert study.validate_freeze(directory, config, None) == (bundle, digest, None)
    assert runtime_checks == [1, 1]
    monkeypatch.setattr(
        study, "environment", lambda _, **_kwargs: {**MAC_HARDWARE, "threads": 4}
    )
    with pytest.raises(ValueError, match="runtime mismatch"):
        study.validate_freeze(directory, config, None)


MAC_HARDWARE = {"cpu": "Apple M2", "memory": "8 GB", "hardware_model": "Mac14,2"}
NATIVE_VALUES = {
    b"hw.model": b"Mac14,2\0",
    b"machdep.cpu.brand_string": b"Apple M2\0",
    b"hw.memsize": bytes(ctypes.c_uint64(8 * 2**30)),
}


@pytest.fixture
def native_probe(monkeypatch):
    monkeypatch.setattr(study.platform, "system", lambda: "Darwin")

    def make_probe(**changes):
        calls = []
        values = dict(NATIVE_VALUES)

        def sysctl(name, buffer, size, new_value, new_size):
            assert new_value is None and new_size == 0
            calls.append(name)
            result, error, raw, reported = changes.get(
                name.decode(), (0, 0, values[name], None)
            )
            assert ctypes.get_errno() == 0
            ctypes.set_errno(error)
            length = ctypes.cast(size, ctypes.POINTER(ctypes.c_size_t)).contents
            assert len(raw) <= length.value
            ctypes.memmove(buffer, raw, len(raw))
            length.value = len(raw) if reported is None else reported
            return result

        def load_library(path, *, use_errno):
            assert path == "/usr/lib/libSystem.B.dylib" and use_errno
            return SimpleNamespace(sysctlbyname=sysctl)

        monkeypatch.setattr(macos.ctypes, "CDLL", load_library)
        return calls

    def live_runtime(_, *, hardware_receipt=None):
        return {
            **study._hardware_identity(
                hardware_receipt if hardware_receipt is not None else {}
            ),
            "threads": 2,
        }

    monkeypatch.setattr(study, "environment", live_runtime)
    return make_probe


def test_mac_identity_is_live_timed_and_records_only_allowed_fields(
    native_probe, monkeypatch
):
    calls = native_probe()

    def forbidden_subprocess(*_args, **_kw):
        pytest.fail("hardware verification launched a subprocess")

    monkeypatch.setattr(study.subprocess, "check_output", forbidden_subprocess)
    expected = {**MAC_HARDWARE, "threads": 2}
    receipt = {}
    for _ in range(2):
        assert (
            study.verify_frozen_runtime({}, expected, hardware_receipt=receipt)
            == expected
        )
        assert receipt["status"] == "COMPLETE"
        assert receipt["identity"] == MAC_HARDWARE
        assert set(receipt["native_seconds"]) == {
            "library_load",
            *(key.decode() for key in NATIVE_VALUES),
        }
        assert receipt["query_seconds"] >= 0 and receipt["comparison_seconds"] >= 0
    assert calls == [b"hw.memsize", b"machdep.cpu.brand_string", b"hw.model"] * 2
    assert not {"serial_number", "hardware_uuid"}.intersection(receipt)


@pytest.mark.parametrize(
    "key, response, status, fragment",
    [
        (
            "machdep.cpu.brand_string",
            (-1, errno.ENOENT, b"", 256),
            "INCOMPLETE",
            "errno",
        ),
        ("hw.model", (-1, errno.ENOTSUP, b"", 256), "INCOMPLETE", "errno"),
        ("hw.memsize", (0, 0, b"", None), "INCOMPLETE", "missing bytes"),
        ("hw.memsize", (0, 0, bytes(8), 8), "INCOMPLETE", "zero physical memory"),
        (
            "machdep.cpu.brand_string",
            (0, 0, b"\0", None),
            "INCOMPLETE",
            "empty identity",
        ),
        ("hw.model", (-1, errno.EACCES, b"", 256), "FAILED", "errno"),
        ("hw.model", (-1, 0, b"", 256), "FAILED", "errno missing"),
        ("hw.model", (1, 0, b"", 256), "FAILED", "invalid return code"),
        ("hw.model", (0, 0, b"Mac14,2", None), "FAILED", "termination"),
        ("hw.model", (0, 0, b"Mac14\0,2\0", None), "FAILED", "termination"),
        ("hw.model", (0, 0, b"\xff\0", None), "FAILED", "non-ASCII"),
        ("hw.model", (0, 0, b" Mac14,2\0", None), "FAILED", "malformed identity"),
        ("hw.model", (0, 0, b"Mac14,2\0", 257), "FAILED", "byte count"),
        ("hw.memsize", (0, 0, b"\x00", None), "FAILED", "byte count"),
        (
            "hw.memsize",
            (0, 0, bytes(ctypes.c_uint64(8 * 2**30 + 1)), 8),
            "FAILED",
            "positive whole MiB",
        ),
    ],
)
def test_native_errors_keep_partial_timing_and_fail_closed(
    native_probe, key, response, status, fragment
):
    native_probe(**{key: response})
    receipt = {}
    with pytest.raises(macos.HardwareIdentityError, match=fragment):
        study.verify_frozen_runtime(
            {}, {**MAC_HARDWARE, "threads": 2}, hardware_receipt=receipt
        )
    assert receipt["status"] == status
    assert key in receipt["native_seconds"]
    assert "identity" not in receipt


@pytest.mark.parametrize(
    "field, key, raw",
    [
        ("cpu", "machdep.cpu.brand_string", b"Apple M1\0"),
        ("hardware_model", "hw.model", b"Mac14,3\0"),
        ("memory", "hw.memsize", bytes(ctypes.c_uint64(16 * 2**30))),
        ("threads", None, None),
    ],
)
def test_freeze_validation_rejects_contradictory_runtime(
    tmp_path, native_probe, monkeypatch, field, key, raw
):
    source = {"sha256": "fixture"}
    config = study.load_config()
    runtime = {**MAC_HARDWARE, "threads": 2 if key else 1}
    monkeypatch.setattr(study, "source_identity", lambda: source)
    monkeypatch.setattr(study, "_freeze_lineage", lambda *_: {})
    study.seal_freeze(
        tmp_path / "freeze",
        {
            "schema": study.FREEZE_SCHEMA,
            "source": source,
            "runtime": runtime,
            "protocol_sha256": config["protocol_sha256"],
            "config": config,
            **load_execution_fields(ROOT, config),
        },
    )
    native_probe(**({key: (0, 0, raw, None)} if key else {}))
    receipt = {}
    with pytest.raises(ValueError, match=f"freeze runtime mismatch: {field}$"):
        study.validate_freeze(
            tmp_path / "freeze", config, None, hardware_receipt=receipt
        )
    assert receipt["status"] == "CONTRADICTORY"
    assert receipt["mismatched_fields"] == [field]
    assert "identity" not in receipt


def test_kernel_unavailable_is_failed_with_library_timing(native_probe, monkeypatch):
    native_probe()

    def missing_library(*_args, **_kwargs):
        raise OSError("failure to load")

    monkeypatch.setattr(macos.ctypes, "CDLL", missing_library)
    receipt = {}
    with pytest.raises(macos.HardwareIdentityError, match="cannot load"):
        study.verify_frozen_runtime({}, MAC_HARDWARE, hardware_receipt=receipt)
    assert receipt["status"] == "FAILED"
    assert set(receipt["native_seconds"]) == {"library_load"}
