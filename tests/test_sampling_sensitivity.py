import csv
import json
import random
import sys
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from reprocore.analysis import sensitivity
from reprocore.analysis.document_sampling import make_triplet_plan
from reprocore.analysis.heldout_sampling import make_heldout_plan
from reprocore.analysis.reproducibility import write_report
from reprocore.analysis.sensitivity_report import MATCHED, summarize, write_results
from reprocore.analysis.sensitivity_sampling import (
    SELECTIONS,
    load_selection_plan,
    make_validation_c_plan,
)
from reprocore.data import wikitext
from reprocore.data.wikitext import sha256_file
from reprocore.training.checkpoint import Checkpoint, load_checkpoint, save_checkpoint
from scripts import run_sampling_sensitivity

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
PROTOCOL = CONFIGS / "wikitext2_sampling_sensitivity_v1.json"
MATRICES = {
    "blocks.0.attn.q_proj.weight": {
        "family": "attention",
        "layer": 0,
        "projection": "q_proj",
    },
    "blocks.0.mlp.up_proj.weight": {
        "family": "mlp",
        "layer": 0,
        "projection": "up_proj",
    },
}
REPRO, POOLED = sensitivity.METHODS


def _json(path):
    return json.loads(path.read_bytes())


@pytest.fixture
def local_inputs(tmp_path, monkeypatch):
    arrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    corpus_dir, task008, task009, output = (
        tmp_path / name for name in ("corpus", "task008", "task009", "output")
    )
    corpus_dir.mkdir()
    source = wikitext.WikitextSource(
        wikitext.WIKITEXT_VARIANT, wikitext.WIKITEXT_REVISION, 30, 95
    )
    rng = random.Random(92)
    shards = {}
    for split in wikitext.SPLITS:
        rows = [
            row
            for i in range(30)
            for row in (
                "",
                f" = {split} {i} = ",
                "",
                "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=100)),
            )
        ]
        path = corpus_dir / f"{split}-00000-of-00001.parquet"
        parquet.write_table(arrow.table({"text": rows}), path)
        shards[split] = len(rows), sha256_file(path)
    monkeypatch.setattr(wikitext, "_SHARDS", shards)
    full = wikitext.load_wikitext(corpus_dir, source, 8)
    subset = wikitext.load_wikitext_train_validation(
        corpus_dir, full.source, 8, full.manifest
    )
    # Only synthetic test text was used when creating the historical fixtures.
    # A later attempt to open the test shard fails immediately.
    (corpus_dir / "test-00000-of-00001.parquet").unlink()

    prior8 = _json(CONFIGS / "wikitext2_multiseed_v1.json")
    prior9 = _json(CONFIGS / "wikitext2_heldout_test_v1.json")
    protocol = _json(PROTOCOL)
    write_report(task008 / "dataset_manifest.json", subset.manifest)
    write_report(task009 / "dataset_manifest.json", full.manifest)
    reference_hash = sha256_file(task009 / "dataset_manifest.json")
    prior8["historical"]["dataset_manifest_sha256"] = reference_hash
    experiment = prior8["experiment"]
    experiment["dataset"] = asdict(full.source)
    experiment["model"].update(context_length=8, n_layers=1, d_model=8, n_heads=2)
    experiment["data"]["context_length"] = 8
    prior8["training_target_tokens_per_seed"] = 80 * 8 * 8
    prior9["training_provenance"] = {
        key: experiment[key] for key in ("dataset", "model", "tokenizer")
    }
    for item in (prior8, prior9, protocol):
        item["sampling"]["overlap_bytes"] = 7
    write_report(task008 / "analysis_protocol.json", prior8)
    plan8 = make_triplet_plan(
        full,
        split="validation",
        batch_size=2,
        triplet_count=12,
        seed=186,
        overlap_bytes=7,
    )
    plan9 = make_heldout_plan(
        full,
        batch_size=2,
        triplet_count=12,
        seed=190,
        overlap_bytes=7,
        max_attempts=1024,
    )
    write_report(task008 / "sampling_plan.json", plan8)
    write_report(task009 / "sampling_plan.json", plan9)
    protocol["historical"]["S8"].update(
        {
            key: sha256_file(task008 / name)
            for key, name in (
                ("protocol_sha256", "analysis_protocol.json"),
                ("sampling_plan_sha256", "sampling_plan.json"),
                ("dataset_manifest_sha256", "dataset_manifest.json"),
            )
        }
    )
    prior9["task008"].update(
        **protocol["historical"]["S8"], full_corpus_manifest_sha256=reference_hash
    )
    write_report(task009 / "evaluation_protocol.json", prior9)
    protocol["historical"]["S9"].update(
        protocol_sha256=sha256_file(task009 / "evaluation_protocol.json"),
        sampling_plan_sha256=sha256_file(task009 / "sampling_plan.json"),
        dataset_manifest_sha256=reference_hash,
    )
    protocol_path = tmp_path / "protocol.json"
    write_report(protocol_path, protocol)

    def verify_checkpoints(*args, mmap):
        assert mmap is True
        return {(180, 80): object()}, [{"fixture": True}], MATRICES

    monkeypatch.setattr(sensitivity, "_verify_checkpoints", verify_checkpoints)
    return SimpleNamespace(
        args=(protocol_path, corpus_dir, task008, task009, output),
        output=output,
        dataset=subset.datasets["validation"],
        fingerprint=full.source.corpus_fingerprint,
        plans={"S8": plan8, "S9": plan9},
    )


def _load_plan(path, label, local, expected_hash=None):
    return load_selection_plan(
        path,
        expected_hash or sha256_file(path),
        label,
        local.dataset,
        corpus_fingerprint=local.fingerprint,
        seed={"S8": 186, "S9": 190}[label],
        batch_size=2,
        triplet_count=12,
        overlap_bytes=7,
    )


@pytest.mark.parametrize(("label", "directory"), [("S8", 2), ("S9", 3)])
def test_historical_plans_are_loaded_verbatim_and_hash_locked(
    local_inputs, label, directory
):
    local = local_inputs
    path = local.args[directory] / "sampling_plan.json"
    file_hash = sha256_file(path)
    assert _load_plan(path, label, local, file_hash) == local.plans[label]
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _load_plan(path, label, local, file_hash)


@pytest.mark.parametrize(
    ("label", "field", "replacement"),
    [
        ("S8", "document_id", "validation:unknown"),
        ("S8", "token_start", -1),
        ("S8", "index", 70_000),
        ("S8", "context_sha256", "wrong"),
        ("S9", "example_sha256", "wrong"),
        ("S9", "source_sha256", "wrong"),
        ("S9", "document_window_index", -1),
        ("S9", "split", "test"),
    ],
)
def test_rehashed_historical_windows_still_require_corpus_provenance(
    local_inputs, tmp_path, label, field, replacement
):
    local = local_inputs
    plan = deepcopy(local.plans[label])
    plan["triplets"][0]["batch_a"][0][field] = replacement
    path = tmp_path / "changed.json"
    write_report(path, plan)
    with pytest.raises(
        ValueError, match="window (differs from|index is outside) validation"
    ):
        _load_plan(path, label, local)


def test_c_plan_is_deterministic_disjoint_and_screened(local_inputs):
    local = local_inputs
    args = {
        "corpus_fingerprint": local.fingerprint,
        "seed": 193,
        "batch_size": 2,
        "triplet_count": 12,
        "overlap_bytes": 7,
        "max_attempts": 1024,
    }
    plan = make_validation_c_plan(local.dataset, local.plans, **args)
    assert plan == make_validation_c_plan(local.dataset, local.plans, **args)
    articles = {item.document_id: item for item in local.dataset.articles}

    def source(entry):
        article = articles[entry["document_id"]]
        return article.content[entry["token_start"] : entry["token_end_exclusive"]]

    def fragments(text):
        return {text[i : i + 7] for i in range(len(text) - 6)}

    used_fragments = set().union(
        *[
            fragments(source(entry))
            for label, roles in (("S8", "abc"), ("S9", "ab"))
            for triplet in local.plans[label]["triplets"]
            for role in roles
            for entry in triplet[f"batch_{role}"]
        ]
    )
    assert plan["split"] == "validation"
    assert plan["sampling_counts"]["drawn_windows"] == 24
    for c, s8, s9 in zip(
        plan["triplets"],
        *(local.plans[label]["triplets"] for label in SELECTIONS),
        strict=True,
    ):
        ab = {
            entry["document_id"]
            for triplet in (s8, s9)
            for role in ("a", "b")
            for entry in triplet[f"batch_{role}"]
        }
        assert c["excluded_ab_documents"] == sorted(ab)
        assert len({entry["document_id"] for entry in c["batch_c"]}) == 2
        for entry in c["batch_c"]:
            assert entry["document_id"] not in ab
            assert entry["source_sha256"] == sha256(source(entry)).hexdigest()
            assert local.dataset.example_record(entry["index"]).items() <= entry.items()
            assert not fragments(source(entry)) & used_fragments
            used_fragments.update(fragments(source(entry)))


def test_c_disjointness_failure_is_explicit(local_inputs):
    local = local_inputs
    entries = [
        local.dataset.example_record(local.dataset.document_indices(i).start)
        for i in range(len(local.dataset.articles))
    ]
    plans = {
        "S8": {
            "triplets": [
                {
                    "triplet": 1,
                    "batch_a": entries[:8],
                    "batch_b": entries[8:16],
                    "batch_c": [],
                }
            ]
        },
        "S9": {
            "triplets": [
                {
                    "triplet": 1,
                    "batch_a": entries[16:24],
                    "batch_b": entries[24:],
                    "batch_c": [],
                }
            ]
        },
    }
    with pytest.raises(
        ValueError, match="outside both A/B selections; only 0 eligible"
    ):
        make_validation_c_plan(
            local.dataset,
            plans,
            corpus_fingerprint=local.fingerprint,
            seed=193,
            batch_size=8,
            triplet_count=1,
            overlap_bytes=7,
            max_attempts=1,
        )


def test_cli_prepare_and_profile_have_no_new_test_access(local_inputs, monkeypatch):
    local = local_inputs
    protocol, corpus, task008, task009, output = map(str, local.args)
    options = [
        "--corpus-dir",
        corpus,
        "--task008-dir",
        task008,
        "--task009-dir",
        task009,
        "--output-dir",
        output,
    ]
    monkeypatch.setattr(
        sys, "argv", ["runner", "prepare", "--protocol", protocol, *options]
    )
    run_sampling_sensitivity.main()
    assert _json(local.output / sensitivity.CORPUS_FILE)["test_shard_opened"] is False
    assert _json(local.output / sensitivity.CHECKPOINT_FILE)["checkpoints_by_seed"] == [
        {"fixture": True}
    ]
    frozen = _json(local.output / sensitivity.FROZEN_FILE)
    for name, digest in frozen["sha256"].items():
        assert sha256_file(local.output / name) == digest
    expected = _json(local.output / sensitivity.PLAN_FILE)["triplets"][:2]

    def profile_measure(model, validation, plans, triplets, settings):
        assert validation.articles == local.dataset.articles
        assert plans == local.plans
        assert triplets == expected
        return [{"fixture": True}]

    monkeypatch.setattr(sensitivity, "measure", profile_measure)
    monkeypatch.setattr(torch, "set_num_threads", lambda threads: None)
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda threads: None)
    monkeypatch.setenv("MPLCONFIGDIR", output)
    monkeypatch.setattr(sys, "argv", ["runner", "profile", *options])
    run_sampling_sensitivity.main()
    runtime = _json(local.output / "profile" / "runtime.json")
    assert runtime["triplets_per_seed_step"] == 2
    assert runtime["rows"] == 1
    assert runtime["process_peak_rss_bytes"] > 0
    assert not (local.output / "experiment").exists()


def test_rehashed_frozen_c_plan_cannot_change_the_draw(local_inputs):
    local = local_inputs
    sensitivity.prepare_study(*local.args)
    _, corpus_dir, task008, task009, output = local.args
    path = output / sensitivity.PLAN_FILE
    plan = _json(path)
    plan["triplets"][0]["batch_c"].reverse()
    path.write_text(json.dumps(plan), encoding="utf-8")
    frozen_path = output / sensitivity.FROZEN_FILE
    frozen = _json(frozen_path)
    frozen["sha256"][path.name] = sha256_file(path)
    frozen_path.write_text(json.dumps(frozen), encoding="utf-8")
    with pytest.raises(ValueError, match="disagree with frozen validation_c_plan"):
        sensitivity._load_frozen(output, corpus_dir, task008, task009)


def test_shared_c_is_extracted_once_after_all_bases_and_used_for_both(monkeypatch):
    settings = SimpleNamespace(ranks=(2, 4), candidate_rank=8)
    validation, model = object(), object()
    events, bases = [], []
    plans = {
        label: {
            "triplets": [
                {
                    "triplet": 1,
                    "batch_a": [{"index": i}, {"index": i - 1}],
                    "batch_b": [{"index": i + 1}, {"index": i + 2}],
                    "batch_c": [{"index": -100}],
                }
            ]
        }
        for label, i in (("S8", 2), ("S9", 6))
    }
    c_plan = [{"triplet": 1, "batch_c": [{"index": 9}, {"index": 10}]}]
    names = tuple(MATRICES)
    rng = torch.Generator().manual_seed(178)
    gradients = [
        {name: torch.randn((20, 20), generator=rng) for name in names} for _ in range(6)
    ]
    c = gradients[4]
    original_select, original_evaluate = (
        sensitivity.select_bases,
        sensitivity.evaluate_bases,
    )

    def extract(given_model, dataset, indices):
        assert given_model is model and dataset is validation
        order = [[2, 1], [3, 4], [6, 5], [7, 8], [9, 10]]
        index = order.index(indices)
        assert index != 4 or events == [
            0,
            1,
            "select",
            "select",
            2,
            3,
            "select",
            "select",
        ]
        events.append(index)
        return (c if index == 4 else gradients[index]), None

    def select(a, b, ranks, candidate_rank, *, include_a_only):
        assert all(a is not item and b is not item for item in c.values())
        events.append("select")
        result = original_select(
            a, b, ranks, candidate_rank, include_a_only=include_a_only
        )
        bases.append(result[0])
        return result

    def evaluate(items, selections):
        assert 4 in events
        assert any(items["c"] is value for value in c.values())
        assert all(
            set(methods) == set(sensitivity.METHODS) for methods in selections.values()
        )
        events.append("evaluate")
        return original_evaluate(items, selections)

    monkeypatch.setattr(sensitivity, "_projections", lambda *_: gradients[0])
    monkeypatch.setattr(sensitivity, "_extract", extract)
    monkeypatch.setattr(sensitivity, "select_bases", select)
    monkeypatch.setattr(sensitivity, "evaluate_bases", evaluate)
    first = sensitivity.measure(model, validation, plans, c_plan, settings)
    assert events.count(4) == 1 and events.count("evaluate") == 4
    assert all(row["c_indices"] == [9, 10] for row in first)
    events.clear()
    c = gradients[5]
    second = sensitivity.measure(model, validation, plans, c_plan, settings)
    for before, after in zip(bases[:4], bases[4:], strict=True):
        for rank in settings.ranks:
            for method in sensitivity.METHODS:
                prior, new = before[rank][method], after[rank][method]
                assert prior.status == new.status
                assert (
                    new.basis is None
                    if prior.basis is None
                    else torch.equal(prior.basis, new.basis)
                )
    assert (
        first[0]["protocols"]["S8"]["methods"][REPRO]["energy"]["c"]
        != second[0]["protocols"]["S8"]["methods"][REPRO]["energy"]["c"]
    )


def _aggregation_fixture():
    protocol = _json(PROTOCOL)
    gradient = {"frobenius_norm": 2.0, "status": "ok", "numerical_rank": 10}
    candidate = {**gradient, "near_tied_cutoff": False}
    rows = []
    for seed, triplet, s8, s9 in (
        (180, 1, 0.20, 0.10),
        (180, 2, 0.50, 0.25),
        (182, 1, -0.10, 0.20),
        (182, 2, -0.20, 0.20),
    ):
        for matrix, metadata in MATRICES.items():
            invalid = seed == 180 and triplet == 2 and metadata["family"] == "mlp"
            row = {
                "matrix": matrix,
                "initialization_seed": seed,
                "shuffle_seed": seed + 1,
                "step": 80,
                "rank": 2,
                "triplet": triplet,
                "gradient_c": gradient,
                "protocols": {},
            }
            for label, advantage in (("S8", s8), ("S9", s9)):
                fails = invalid and label == "S9"
                row["protocols"][label] = {
                    "gradients": {"a": gradient, "b": gradient},
                    "selection": {
                        "a": candidate,
                        "b": candidate,
                        "alignment_status": "ok",
                        "alignment": {"normalized_overlap": 0.5},
                    },
                    "methods": {
                        REPRO: {
                            "selection_status": "principal_cutoff_tie"
                            if fails
                            else "ok",
                            "energy": {"c": None if fails else 0.4 + advantage},
                        },
                        POOLED: {"selection_status": "ok", "energy": {"c": 0.4}},
                    },
                }
            rows.append(row)
    return {
        "study": sensitivity.STUDY,
        "split": "validation",
        "primary": protocol["primary"],
        "frozen_sha256": {},
        "measurements": rows,
        "design": {
            "training_seeds": protocol["training_seeds"],
            "steps": [80],
            "ranks": [2],
            "triplet_ids": [1, 2],
            "matrices": MATRICES,
            "candidate_rank": 8,
        },
    }


def test_paired_comparisons_use_complete_triplets_and_equal_seed_weight():
    raw = _aggregation_fixture()
    summary, matrices, triplets = summarize(raw, {})
    primary = next(item for item in summary["conditions"] if item["group"] == "all")
    first, second, unavailable = primary["by_seed"]
    assert first["metrics"][MATCHED]["mean"] == pytest.approx(0.10)
    assert first["metrics"]["S8_own_cohort_advantage"]["mean"] == pytest.approx(0.35)
    assert first["valid_common_triplets"] == 1
    assert first["invalid_matrix_pairs"]["common"] == 1
    assert (
        first["failures"]["S9"]["method_selection"][REPRO]["cutoff_ambiguity"]["rate"]
        == 0.25
    )
    assert second["metrics"][MATCHED]["mean"] == pytest.approx(-0.35)
    assert second["metrics"][MATCHED]["negative"] == 2
    assert unavailable["missing_matrix_rows"] == 4
    assert unavailable["metrics"][MATCHED]["mean"] is None
    assert primary["across_seeds"][MATCHED]["mean"] == pytest.approx(-0.125)
    assert primary["across_seeds"][MATCHED]["unavailable_seeds"] == 1
    failed_matrix = next(
        row
        for row in matrices
        if row["S9_reproducibility_status"] == "principal_cutoff_tie"
    )
    assert failed_matrix[MATCHED] is None
    incomplete = next(
        row
        for row in triplets
        if row["group"] == "all"
        and row["initialization_seed"] == 180
        and row["triplet"] == 2
    )
    assert incomplete[MATCHED] is None
    assert incomplete["S8_advantage"] is None
    assert incomplete["S8_own_cohort_advantage"] == pytest.approx(0.50)


def test_report_serializes_signed_outcomes_and_writes_actual_plot_files(
    tmp_path, monkeypatch
):
    pytest.importorskip("matplotlib")
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    write_results(tmp_path, _aggregation_fixture(), {})
    summary = _json(tmp_path / "summary.json")
    assert summary["split"] == "validation"
    assert _json(tmp_path / "raw_measurements.json")["measurements"]
    with (tmp_path / "summary.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    matched = next(
        row for row in rows if row["metric"] == MATCHED and row["group"] == "all"
    )
    assert float(matched["mean"]) == pytest.approx(-0.125)
    assert len(list((tmp_path / "plots").glob("*.png"))) == 5
    assert all(
        path.read_bytes().startswith(b"\x89PNG")
        for path in (tmp_path / "plots").glob("*.png")
    )


def test_memory_mapped_checkpoint_preserves_model_and_training_metadata(tmp_path):
    path = tmp_path / "step.pt"
    model = {"weight": torch.arange(6, dtype=torch.float32).reshape(2, 3)}
    save_checkpoint(
        path,
        Checkpoint(
            1,
            {},
            "cpu",
            model,
            {"saved_moments": torch.ones(6)},
            {},
            {},
            torch.empty(0),
            0.1,
            "metadata",
            "metrics",
        ),
    )
    checkpoint = load_checkpoint(path, mmap=True)
    assert checkpoint.metrics_sha256 == "metrics"
    assert torch.equal(checkpoint.model_state["weight"], model["weight"])
