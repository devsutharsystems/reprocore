import json
import random
import sys
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from statistics import stdev

import pytest
import torch

from reprocore.analysis import heldout_test, multiseed, predictive_pilot
from reprocore.analysis.document_sampling import make_triplet_plan
from reprocore.analysis.heldout_report import METHODS, summarize_test
from reprocore.analysis.heldout_sampling import ROLE_SPLITS, _screen, make_heldout_plan
from reprocore.analysis.multiseed_report import REPRO, summarize
from reprocore.analysis.reproducibility import _load_model, write_report
from reprocore.data import wikitext
from reprocore.data.wikitext import (
    SPLITS,
    WIKITEXT_REVISION,
    WIKITEXT_VARIANT,
    sha256_file,
)
from reprocore.training.checkpoint import Checkpoint, save_checkpoint
from reprocore.training.config import ExperimentConfig
from scripts import run_heldout_test

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
PROTOCOL = CONFIGS / "wikitext2_heldout_test_v1.json"


def _read(path):
    return json.loads(path.read_bytes())


def _rows(documents):
    rng = random.Random(920)
    return {
        split: [
            row
            for i in range(documents)
            for row in (
                "",
                f" = {split} {i} = ",
                "",
                "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=100)),
            )
        ]
        for split in SPLITS
    }


def _source(documents):
    return wikitext.WikitextSource(WIKITEXT_VARIANT, WIKITEXT_REVISION, documents, 96)


def _plan(corpus, *, triplets=3):
    return make_heldout_plan(
        corpus,
        batch_size=2,
        triplet_count=triplets,
        seed=303,
        overlap_bytes=7,
        max_attempts=128,
    )


def test_canonical_protocol_fixes_study_settings():
    protocol, settings = heldout_test.load_protocol(PROTOCOL)
    assert protocol["sampling"]["role_splits"] == ROLE_SPLITS
    assert (settings.checkpoint_steps, settings.ranks, settings.candidate_rank) == (
        (40, 80),
        (2, 4),
        8,
    )
    assert (settings.batch_size, settings.triplet_count) == (2, 12)
    assert (settings.sampling_seed, settings.random_seed, settings.random_draws) == (
        190,
        191,
        32,
    )
    assert [
        (p["initialization"], p["shuffle"]) for p in protocol["training_seeds"]
    ] == [(180, 181), (182, 183), (184, 185)]
    assert (
        protocol["training_provenance"]["model"]["n_layers"] * len(settings.projections)
        == 12
    )


def test_plan_has_document_local_nonoverlapping_validation_and_test_windows():
    corpus = wikitext.prepare_corpus(_rows(12), _source(12), 8)
    plan = _plan(corpus)
    seen_fragments, seen_contexts = set(), set()
    by_article = defaultdict(list)
    for triplet in plan["triplets"]:
        documents = set()
        for role, split in ROLE_SPLITS.items():
            dataset = corpus.datasets[split]
            assert len(triplet[f"batch_{role}"]) == 2
            for example in triplet[f"batch_{role}"]:
                assert example["split"] == split
                assert example["document_id"].startswith(f"{split}:")
                assert example["document_id"] not in documents
                documents.add(example["document_id"])
                assert (
                    dataset.example_record(example["index"]).items() <= example.items()
                )
                article = next(
                    a
                    for a in dataset.articles
                    if a.document_id == example["document_id"]
                )
                start, end = example["token_start"], example["token_end_exclusive"]
                assert (end - start, start) == (9, 9 * example["document_window_index"])
                assert end <= article.token_count
                by_article[article.document_id].append((start, end))
                for key, source in (
                    ("context_sha256", article.content[start : end - 1]),
                    ("source_sha256", article.content[start:end]),
                ):
                    assert example[key] == sha256(source).hexdigest()
                assert example["context_sha256"] not in seen_contexts
                seen_contexts.add(example["context_sha256"])
                text = article.content[start:end]
                fragments = {
                    text[offset : offset + 7] for offset in range(len(text) - 6)
                }
                assert not seen_fragments & fragments
                seen_fragments.update(fragments)
        assert len(documents) == 6
    for ranges in by_article.values():
        ordered = sorted(ranges)
        assert all(first[1] <= second[0] for first, second in pairwise(ordered))
    assert plan["sampling_counts"]["distinct_articles"] == {"validation": 12, "test": 6}


def test_plan_is_deterministic_records_reuse_and_serializes_identically(tmp_path):
    corpus = wikitext.prepare_corpus(_rows(5), _source(5), 8)
    first, second = _plan(corpus), _plan(corpus)
    assert first == second
    assert len(first["triplets"]) == 3
    assert first["sampling_counts"]["repeated_article_draws"] > 0
    assert first["article_reuse"]
    for triplet in first["triplets"]:
        for role in ROLE_SPLITS:
            for example in triplet[f"batch_{role}"]:
                assert all(
                    prior["triplet"] < triplet["triplet"]
                    for prior in example["prior_document_uses"]
                )
    for path, plan in zip(
        (tmp_path / "a.json", tmp_path / "b.json"), (first, second), strict=True
    ):
        write_report(path, plan)
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()


def test_sampler_logs_retries_for_reused_windows_and_shared_content():
    examples = [
        ({"split": "validation", "index": 3, "context_sha256": "a"}, b"efghijkl"),
        ({"split": "test", "index": 3, "context_sha256": "b"}, b"gijklmno"),
    ]
    reasons, *_ = _screen(examples, 3, {("validation", 3)}, {"a"}, {b"lmn"})
    assert reasons == ["duplicate_context", "reused_window", "shared_source_fragment"]
    corpus = wikitext.prepare_corpus(_rows(5), _source(5), 8)
    plan = _plan(corpus, triplets=6)
    assert plan["retries"]
    for triplet in plan["triplets"]:
        retries = [
            row for row in plan["retries"] if row["triplet"] == triplet["triplet"]
        ]
        assert [row["attempt"] for row in retries] == list(
            range(1, triplet["accepted_attempt"])
        )
        assert all(row["reasons"] for row in retries)


def test_sampler_requires_official_test_and_enough_validation_articles():
    corpus = wikitext.prepare_corpus(_rows(3), _source(3), 8)
    with pytest.raises(ValueError, match="validation split requires 4"):
        _plan(corpus)
    corpus = wikitext.prepare_corpus(_rows(4), _source(4), 8)
    corpus.datasets.pop("test")
    with pytest.raises(ValueError, match="official test split"):
        _plan(corpus)


def test_every_basis_is_final_before_the_shared_c_gradient(monkeypatch):
    _, settings = heldout_test.load_protocol(PROTOCOL)
    names = ("blocks.0.attn.q_proj.weight", "blocks.0.attn.k_proj.weight")
    model, validation, test = object(), object(), object()
    triplet = {
        "triplet": 1,
        "batch_a": [{"index": 8}],
        "batch_b": [{"index": 9}],
        "batch_c": [{"index": 8}],
    }
    rng = torch.Generator().manual_seed(21)
    a, b, first_c, second_c = [
        {name: torch.randn((18, 20), generator=rng) for name in names} for _ in range(4)
    ]
    current_c = first_c
    events, bases = [], []
    original_prepare = predictive_pilot._prepare_methods
    original_score = predictive_pilot.evaluate_bases

    def extract(observed_model, dataset, indices):
        assert observed_model is model
        if dataset is test:
            assert events == ["a", "b", "select", "select"]
            assert indices == [8]
            events.append("c")
            return current_c, None
        assert dataset is validation
        which = "a" if indices == [8] else "b"
        assert indices in ([8], [9])
        events.append(which)
        return (a if which == "a" else b), None

    def select(name, triplet_id, shape, ga, gb, settings):
        assert "c" not in events
        assert ga is a[name] and gb is b[name]
        events.append("select")
        selection, diagnostics, seeds = original_prepare(
            name, triplet_id, shape, ga, gb, settings
        )
        bases.append((selection, seeds))
        return selection, diagnostics, seeds

    def score(gradients, selection):
        assert "c" in events
        assert any(gradients["c"] is matrix for matrix in current_c.values())
        assert all(set(methods) == set(METHODS) for methods in selection.values())
        events.append("score")
        return original_score(gradients, selection)

    monkeypatch.setattr(predictive_pilot, "_extract", extract)
    monkeypatch.setattr(predictive_pilot, "_projections", lambda *_: a)
    monkeypatch.setattr(predictive_pilot, "_prepare_methods", select)
    monkeypatch.setattr(predictive_pilot, "evaluate_bases", score)

    def measure():
        rows = predictive_pilot._measure(
            model, validation, [triplet], settings, 80, evaluation_dataset=test
        )
        assert events == ["a", "b", "select", "select", "c", "score", "score"]
        events.clear()
        return rows

    first = measure()
    current_c = second_c
    second = measure()
    for (old, old_seeds), (new, new_seeds) in zip(bases[:2], bases[2:], strict=True):
        assert old_seeds == new_seeds
        for rank, methods in old.items():
            for method, prior in methods.items():
                selected = new[rank][method]
                assert prior.status == selected.status
                assert (
                    selected.basis is None
                    if prior.basis is None
                    else torch.equal(prior.basis, selected.basis)
                )
    assert [row["methods"][REPRO]["energy"]["c"] for row in first] != [
        row["methods"][REPRO]["energy"]["c"] for row in second
    ]


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    arrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    corpus_dir, reference_dir, task008 = [
        tmp_path / name for name in ("corpus", "reference", "task008")
    ]
    corpus_dir.mkdir()
    shards = {}
    for split, rows in _rows(12).items():
        path = corpus_dir / f"{split}-00000-of-00001.parquet"
        parquet.write_table(arrow.table({"text": rows}), path)
        shards[split] = len(rows), sha256_file(path)
    monkeypatch.setattr(wikitext, "_SHARDS", shards)

    full = wikitext.load_wikitext(corpus_dir, _source(12), 8)
    write_report(reference_dir / "dataset_manifest.json", full.manifest)
    subset = wikitext.load_wikitext_train_validation(
        corpus_dir, full.source, 8, full.manifest
    )
    write_report(task008 / "dataset_manifest.json", subset.manifest)
    previous = _read(CONFIGS / "wikitext2_multiseed_v1.json")
    experiment = previous["experiment"]
    experiment["dataset"] = asdict(full.source)
    experiment["model"].update(context_length=8, d_model=8, n_heads=2, n_layers=1)
    experiment["data"].update(context_length=8, batch_size=2)
    experiment["training"].update(max_steps=4, checkpoint_interval=2, eval_interval=2)
    previous["analysis"].update(
        checkpoint_steps=[2, 4], ranks=[1, 2], candidate_rank=3, random_draws=3
    )
    previous["primary"].update(step=4, rank=1)
    previous["secondary"]["checkpoint_rank_pairs"] = [[2, 1], [2, 2], [4, 2]]
    previous["runtime"]["profile_steps"] = [1, 2]
    previous["training_target_tokens_per_seed"] = 64
    previous["historical"]["dataset_manifest_sha256"] = sha256_file(
        reference_dir / "dataset_manifest.json"
    )
    write_report(task008 / "analysis_protocol.json", previous)
    write_report(
        task008 / "sampling_plan.json",
        make_triplet_plan(
            full, split="validation", batch_size=2, triplet_count=2, seed=186
        ),
    )
    training_hashes = {
        key: sha256_file(task008 / filename)
        for key, filename in (
            ("protocol_sha256", "analysis_protocol.json"),
            ("sampling_plan_sha256", "sampling_plan.json"),
            ("dataset_manifest_sha256", "dataset_manifest.json"),
        )
    }
    write_report(
        task008 / "experiment" / "summary.json",
        {
            "study": "ReproCore Task 008",
            "phase": "experiment",
            "dataset_split": "validation",
            "corpus_fingerprint": full.source.corpus_fingerprint,
            **training_hashes,
            "primary": previous["primary"],
            "primary_across_seeds": {"mean": 0.125, "sd": 0.0},
            "primary_by_seed": [
                {
                    "initialization_seed": pair["initialization"],
                    "shuffle_seed": pair["shuffle"],
                    "difference": {"mean": 0.125},
                    "valid_triplets": 2,
                }
                for pair in previous["training_seeds"]
            ],
        },
    )

    protocol = _read(PROTOCOL)
    protocol["training_provenance"] = {
        key: experiment[key] for key in ("model", "dataset", "tokenizer")
    }
    protocol["analysis"].update(
        checkpoint_steps=[2, 4],
        ranks=[1, 2],
        candidate_rank=3,
        random_draws=3,
        triplet_count=3,
    )
    protocol["primary"].update(step=4, rank=1)
    protocol["secondary"]["checkpoint_rank_pairs"] = [[2, 1], [2, 2], [4, 2]]
    protocol["sampling"]["overlap_bytes"] = 7
    protocol["task008"].update(
        **training_hashes,
        summary_sha256=sha256_file(task008 / "experiment" / "summary.json"),
        full_corpus_manifest_sha256=previous["historical"]["dataset_manifest_sha256"],
    )

    for pair in protocol["training_seeds"]:
        config = multiseed._seed_config(ExperimentConfig.from_mapping(experiment), pair)
        directory = task008 / "experiment" / f"seed-{pair['initialization']}"
        model, _ = _load_model(config, None)
        write_report(
            directory / "metadata.json",
            {
                "config": asdict(config),
                "device": "cpu",
                "optimizer": "AdamW",
                "runtime": {"torch_default_dtype": "torch.float32"},
            },
        )
        history = [
            (json.dumps({"step": step, "elapsed_seconds": step * 0.25}) + "\n").encode()
            for step in range(1, 5)
        ]
        (directory / "metrics.jsonl").write_bytes(b"".join(history))
        metadata_hash = sha256_file(directory / "metadata.json")
        for step in (2, 4):
            save_checkpoint(
                directory / "checkpoints" / f"step-{step:08d}.pt",
                Checkpoint(
                    step,
                    asdict(config),
                    "cpu",
                    model.state_dict(),
                    {},
                    {},
                    {},
                    torch.empty(0),
                    step * 0.25,
                    metadata_hash,
                    sha256(b"".join(history[:step])).hexdigest(),
                ),
            )
        manifest_path = directory / "training_manifest.json"
        write_report(
            manifest_path,
            {
                "schema_version": 1,
                **training_hashes,
                "initialization_seed": pair["initialization"],
                "shuffle_seed": pair["shuffle"],
                "optimizer": "AdamW",
                "config": asdict(config),
                "training_metadata_sha256": metadata_hash,
                "metrics_sha256": sha256_file(directory / "metrics.jsonl"),
                "checkpoints": multiseed._checkpoint_records(directory, (2, 4)),
            },
        )
        pair["training_manifest_sha256"] = sha256_file(manifest_path)
    protocol_path = tmp_path / "protocol.json"
    write_report(protocol_path, protocol)
    return protocol_path, corpus_dir, task008, reference_dir, tmp_path / "heldout"


@pytest.mark.parametrize("name", [heldout_test.PROTOCOL_FILE, heldout_test.PLAN_FILE])
def test_frozen_protocol_and_plan_hashes_are_enforced(inputs, name):
    _, corpus_dir, task008, reference, output = inputs
    heldout_test.prepare_study(*inputs)
    path = output / name
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match=f"SHA-256 mismatch .*{name}"):
        heldout_test._load_frozen_inputs(output, corpus_dir, task008, reference)


def test_a_rehashed_plan_must_still_match_the_verified_sampler(inputs):
    _, corpus_dir, task008, reference, output = inputs
    heldout_test.prepare_study(*inputs)
    plan_path = output / heldout_test.PLAN_FILE
    plan = _read(plan_path)
    plan["triplets"][0]["batch_c"] = plan["triplets"][1]["batch_c"]
    plan_path.write_text(json.dumps(plan))
    frozen_path = output / heldout_test.FROZEN_FILE
    frozen = _read(frozen_path)
    frozen["sampling_plan_sha256"] = sha256_file(plan_path)
    frozen_path.write_text(json.dumps(frozen))
    with pytest.raises(ValueError, match="differ from frozen inputs"):
        heldout_test._load_frozen_inputs(output, corpus_dir, task008, reference)


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        ("missing_checkpoint", "missing Task 008 inputs"),
        ("checkpoint", "checkpoint SHA-256 mismatch"),
        ("metrics", "training metrics SHA-256 mismatch"),
        ("manifest_seed", "training manifest provenance mismatch"),
        ("test_shard", "pinned WikiText-2 shard SHA-256 mismatch"),
    ],
)
def test_provenance_failure_prevents_any_run(inputs, kind, message):
    protocol_path, corpus_dir, task008, _, output = inputs
    seed_dir = task008 / "experiment" / "seed-180"
    path = seed_dir / "checkpoints" / "step-00000004.pt"
    if kind == "missing_checkpoint":
        path.unlink()
    elif kind == "checkpoint":
        content = path.read_bytes()
        path.write_bytes(bytes([content[0] ^ 1]) + content[1:])
    elif kind == "metrics":
        path = seed_dir / "metrics.jsonl"
        path.write_bytes(path.read_bytes() + b"\n")
    elif kind == "manifest_seed":
        path = seed_dir / "training_manifest.json"
        record = _read(path)
        record["shuffle_seed"] += 1
        path.write_text(json.dumps(record))
        protocol = _read(protocol_path)
        protocol["training_seeds"][0]["training_manifest_sha256"] = sha256_file(path)
        protocol_path.write_text(json.dumps(protocol))
    else:
        path = corpus_dir / "test-00000-of-00001.parquet"
        path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises((ValueError, FileNotFoundError), match=message):
        heldout_test.prepare_study(*inputs)
    assert not output.exists()


def _raw_aggregation_fixture():
    matrices = {
        f"block-{layer}-{projection}": {
            "layer": layer,
            "family": "attention" if index < 4 else "mlp",
            "projection": projection,
        }
        for layer in range(2)
        for index, projection in enumerate(predictive_pilot.PROJECTIONS)
    }
    pairs = [{"initialization": seed, "shuffle": seed + 1} for seed in (180, 182, 184)]
    triplets = [
        {"triplet": triplet, "indices": {"c": [triplet]}} for triplet in (1, 2, 3)
    ]
    rows = []
    for pair, differences in zip(
        pairs,
        ((0.25, 0.375, 0.5), (-0.125, -0.25, -0.375), (-0.375, 0.125, -0.25)),
        strict=True,
    ):
        seed = pair["initialization"]
        for triplet, difference in zip(triplets, differences, strict=True):
            for index, matrix in enumerate(matrices):
                row = {
                    **triplet,
                    "step": 80,
                    "rank": 2,
                    "matrix": matrix,
                    "initialization_seed": seed,
                    "shuffle_seed": pair["shuffle"],
                    "methods": {
                        method: {"selection_status": "ok", "energy": {"c": 0.5}}
                        for method in METHODS
                    },
                }
                row["methods"][REPRO]["energy"]["c"] += difference
                if seed == 182 and triplet["triplet"] == 2 and index == 0:
                    row["methods"][REPRO].update(
                        selection_status="principal_cutoff_tie", energy={"c": None}
                    )
                if seed == 182 and triplet["triplet"] == 3 and index == 0:
                    row["methods"]["energy_pooled"].update(
                        selection_status="insufficient_energy_rank", energy={"c": None}
                    )
                if seed == 184 and triplet["triplet"] == 3 and index == 0:
                    continue
                rows.append(row)
    return {
        "study": "ReproCore Task 009",
        "phase": "experiment",
        "dataset_split": "test",
        "interpretation": "synthetic fixture",
        "role_splits": ROLE_SPLITS,
        "corpus_fingerprint": "fixture",
        "protocol_sha256": "protocol",
        "sampling_plan_sha256": "plan",
        "design": {
            "checkpoint_steps": [40, 80],
            "ranks": [2, 4],
            "matrices": matrices,
            "training_seeds": pairs,
            "triplet_indices": triplets,
            "primary": _read(PROTOCOL)["primary"],
        },
        "measurements": rows,
    }


def test_primary_uses_complete_12_matrix_triplets_and_equal_seed_weighting():
    raw = _raw_aggregation_fixture()
    # One favorable matrix changes the first triplet by exactly 0.125 / 12.
    raw["measurements"][0]["methods"][REPRO]["energy"]["c"] += 0.125
    summary = summarize_test(raw, {})
    first, second, third = summary["primary_by_seed"]
    assert [row["attempted_triplets"] for row in (first, second, third)] == [3, 3, 3]
    assert [row["complete_triplets"] for row in (first, second, third)] == [3, 1, 2]
    assert [row["invalid_matrix_pairs"] for row in (first, second, third)] == [0, 2, 1]
    assert [row["incomplete_triplets"] for row in (first, second, third)] == [0, 2, 1]
    assert first["triplets"][0]["difference"] == pytest.approx(0.25 + 0.125 / 12)
    expected = [0.375 + 0.125 / 36, -0.125, -0.125]
    assert [
        row["difference"]["mean"] for row in (first, second, third)
    ] == pytest.approx(expected)
    overall = summary["primary_across_seeds"]
    assert overall["mean"] == pytest.approx(sum(expected) / 3)
    assert overall["sd"] == pytest.approx(stdev(expected))
    assert (overall["positive"], overall["negative"], overall["zero"]) == (1, 2, 0)
    assert first["difference"]["median"] == 0.375
    assert first["difference"]["q90"] == pytest.approx(0.475)
    assert second["triplets"][1]["difference"] is None
    assert second["matrix_difference_signs"]["negative"] == 34
    assert second["methods"][REPRO]["cutoff_failure_count"] == 1
    assert second["methods"]["energy_pooled"]["numerical_rank_failure_count"] == 1
    assert third["missing_matrix_observations"] == 1
    assert any(row["matrix_group"] == "q_proj" for row in summary["seed_summaries"])


def test_unavailable_seed_does_not_change_primary_denominator():
    raw = _raw_aggregation_fixture()
    raw["measurements"] = [
        row for row in raw["measurements"] if row["initialization_seed"] != 180
    ]
    summary = summarize_test(raw, {})
    assert summary["primary_by_seed"][0]["difference"]["mean"] is None
    assert summary["primary_across_seeds"]["unavailable_seeds"] == 1
    assert summary["primary_across_seeds"]["mean"] is None
    assert summary["primary_across_seeds"]["sd"] is None
    assert summary["primary_across_seeds"]["negative"] == 2


def test_task008_reporting_shape_and_values_are_preserved():
    raw = _raw_aggregation_fixture()
    before = summarize(deepcopy(raw))
    after = summarize_test(raw, {"study": "Task 008"})
    assert before == summarize(raw)
    assert "q_proj" not in {row["matrix_group"] for row in before["seed_summaries"]}
    assert (
        after["primary_across_seeds"]["mean"] == before["primary_across_seeds"]["mean"]
    )
    assert after["task008_historical"] == {"study": "Task 008"}


def test_cli_frozen_run_uses_one_plan_for_all_checkpoints_and_profiles_only_validation(
    inputs, monkeypatch
):
    pytest.importorskip("matplotlib")
    protocol_path, corpus, task008, reference, output = inputs
    previous_threads = torch.get_num_threads()
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    monkeypatch.setenv("MPLCONFIGDIR", str(output.parent / "mpl"))
    cli_args = [
        "--corpus-dir",
        str(corpus),
        "--task008-dir",
        str(task008),
        "--reference-dir",
        str(reference),
        "--output-dir",
        str(output),
    ]
    events = []
    original_measure = heldout_test._measure

    def measure(model, dataset, triplets, settings, step, *, evaluation_dataset=None):
        assert all(
            article.document_id.startswith("validation:")
            for article in dataset.articles
        )
        if evaluation_dataset is not None:
            assert all(
                article.document_id.startswith("test:")
                for article in evaluation_dataset.articles
            )
        events.append((step, deepcopy(triplets), evaluation_dataset is not None))
        return original_measure(
            model,
            dataset,
            triplets,
            settings,
            step,
            evaluation_dataset=evaluation_dataset,
        )

    def cli(phase, *extra):
        monkeypatch.setattr(sys, "argv", ["run_heldout_test", phase, *cli_args, *extra])
        run_heldout_test.main()

    monkeypatch.setattr(heldout_test, "_measure", measure)
    try:
        cli("prepare", "--protocol", str(protocol_path))
        assert not events
        with pytest.raises(SystemExit) as stopped:
            cli("run")
        assert stopped.value.code == 1
        assert not (output / "experiment").exists()
        cli("profile")
        cli("run")
        with pytest.raises(SystemExit) as stopped:
            cli("run")
        assert stopped.value.code == 1
    finally:
        torch.set_num_threads(previous_threads)

    plan = _read(output / "sampling_plan.json")
    assert events[0] == (2, _read(task008 / "sampling_plan.json")["triplets"], False)
    assert events[1:] == [(step, plan["triplets"], True) for step in (2, 4) * 3]
    assert _read(output / "profile" / "runtime.json")["process_peak_rss_bytes"] > 0
    experiment = output / "experiment"
    index = _read(experiment / "raw_measurements.json")
    assert index["measurement_count"] == 6 * 3 * 6 * 2
    assert len(index["measurement_shards"]) == 6
    assert [entry["sha256"] for entry in index["measurement_shards"]] == [
        sha256_file(experiment / entry["file"]) for entry in index["measurement_shards"]
    ]
    assert [
        row["step"]
        for row in _read(output / "checkpoint_verification.json")[
            "checkpoints_by_seed"
        ][0]["checkpoints"]
    ] == [2, 4]
    assert len(list((experiment / "plots").glob("*.png"))) == 5
    assert (experiment / "primary_triplets.csv").is_file()
