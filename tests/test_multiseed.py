import csv
import json
import random
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from reprocore.analysis import multiseed, predictive_pilot
from reprocore.analysis.document_sampling import make_triplet_plan
from reprocore.analysis.multiseed_plots import PLOT_FILES
from reprocore.analysis.multiseed_report import BASELINES, REPRO, summarize
from reprocore.analysis.reproducibility import write_report
from reprocore.data import wikitext
from reprocore.data.wikitext import (
    SPLITS,
    WIKITEXT_REVISION,
    WIKITEXT_VARIANT,
    WikitextSource,
    sha256_file,
)
from reprocore.training.checkpoint import load_checkpoint, save_checkpoint
from reprocore.training.experiment import _build_training_objects

STUDY_PROTOCOL = (
    Path(__file__).resolve().parents[1] / "configs/wikitext2_multiseed_v1.json"
)


@pytest.fixture
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    arrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    generator = random.Random(404)
    directory = tmp_path / "corpus"
    directory.mkdir()
    shards = {}
    for split in SPLITS:
        rows = []
        for index in range(8):
            body = "".join(generator.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=100))
            rows.extend(["", f" = {split} {index} = ", "", body])
        path = directory / f"{split}-00000-of-00001.parquet"
        parquet.write_table(arrow.table({"text": rows}), path)
        shards[split] = len(rows), sha256_file(path)
    monkeypatch.setattr(wikitext, "_SHARDS", shards)
    source = WikitextSource(WIKITEXT_VARIANT, WIKITEXT_REVISION, 8, 96)
    reference = wikitext.load_wikitext(directory, source, 8)
    history = tmp_path / "history"
    write_report(history / "dataset_manifest.json", reference.manifest)
    reference_plan = make_triplet_plan(
        reference, split="validation", batch_size=1, triplet_count=2, seed=102
    )
    write_report(history / "sampling_plan.json", reference_plan)
    write_report(history / "summary.json", {"historical": True})
    protocol = json.loads(STUDY_PROTOCOL.read_bytes())
    protocol["experiment"]["dataset"].update(
        max_documents_per_split=8,
        max_bytes_per_document=96,
        corpus_fingerprint=reference.source.corpus_fingerprint,
    )
    protocol["experiment"]["model"].update(
        context_length=8, d_model=8, n_layers=1, n_heads=2
    )
    protocol["experiment"]["data"].update(context_length=8, batch_size=2)
    protocol["experiment"]["training"].update(
        max_steps=4, checkpoint_interval=2, eval_interval=2
    )
    protocol["analysis"].update(
        checkpoint_steps=[2, 4],
        ranks=[1, 2],
        candidate_rank=3,
        batch_size=1,
        triplet_count=4,
        random_draws=3,
    )
    protocol["training_target_tokens_per_seed"] = 64
    protocol["primary"].update(step=4, rank=1)
    protocol["secondary"]["checkpoint_rank_pairs"] = [[2, 1], [2, 2], [4, 2]]
    protocol["sampling"]["overlap_bytes"] = 6
    protocol["historical"].update(
        {
            key: sha256_file(history / name)
            for key, name in (
                ("dataset_manifest_sha256", "dataset_manifest.json"),
                ("sampling_plan_sha256", "sampling_plan.json"),
                ("summary_sha256", "summary.json"),
            )
        }
    )
    protocol_path = tmp_path / "protocol.json"
    write_report(protocol_path, protocol)
    return protocol_path, directory, history, tmp_path / "study"


def _read(path):
    return json.loads(path.read_bytes())


def _prepared(inputs):
    protocol_path, directory, history, _ = inputs
    return multiseed._prepare_inputs(protocol_path, directory, history)


def test_production_protocol_preserves_budget_and_has_independent_new_seed_pairs():
    protocol, experiment, settings = multiseed.load_protocol(STUDY_PROTOCOL)
    assert protocol["training_target_tokens_per_seed"] == 40960
    assert settings.checkpoint_steps == (40, 80)
    assert protocol["primary"]["rank"] == 2
    assert len(protocol["training_seeds"]) == 3
    assert (
        experiment.model.n_layers,
        experiment.model.d_model,
        experiment.model.n_heads,
    ) == (2, 64, 4)


def test_independent_initialization_and_shuffle(inputs, single_thread):
    protocol, experiment, _, corpus, _ = _prepared(inputs)
    first, second, *_ = protocol["training_seeds"]

    def initial(pair):
        config = multiseed._seed_config(experiment, pair)
        model, _, batches, _ = _build_training_objects(
            config, torch.device("cpu"), None, corpus
        )
        return next(model.parameters()).detach().clone(), next(iter(batches))[0]

    weights, examples = initial(first)
    other_weights, same_examples = initial(second | {"shuffle": first["shuffle"]})
    same_weights, other_examples = initial(
        second | {"initialization": first["initialization"]}
    )
    assert not torch.equal(weights, other_weights)
    assert torch.equal(weights, same_weights)
    assert not torch.equal(examples, other_examples)
    assert torch.equal(examples, same_examples)


def test_single_seed_training_repeats_deterministically(
    inputs, tmp_path, single_thread
):
    protocol, experiment, settings, corpus, _ = _prepared(inputs)
    config = multiseed._seed_config(experiment, protocol["training_seeds"][1])
    paths = [tmp_path / "repeat-a", tmp_path / "repeat-b"]
    for path in paths:
        manifest = multiseed._train_seed(
            config, corpus, path, settings.checkpoint_steps, {}, lambda _: None
        )
        assert manifest["training_target_tokens"] == 64
    for step in settings.checkpoint_steps:
        first, second = [
            load_checkpoint(path / "checkpoints" / f"step-{step:08d}.pt")
            for path in paths
        ]
        assert first.config == second.config
        assert all(
            torch.equal(value, second.model_state[name])
            for name, value in first.model_state.items()
        )
        assert torch.equal(
            first.sampler_state["sampler_rng"], second.sampler_state["sampler_rng"]
        )
    metrics = [
        [
            {k: v for k, v in row.items() if "elapsed" not in k}
            for row in map(json.loads, (p / "metrics.jsonl").read_text().splitlines())
        ]
        for p in paths
    ]
    assert metrics[0] == metrics[1]


def test_frozen_plan_prioritizes_unused_articles_and_screens_overlap(inputs):
    _, _, history, _ = inputs
    protocol, _, _, corpus, plan = _prepared(inputs)
    assert plan == _prepared(inputs)[-1]
    dataset = corpus.datasets["validation"]
    contents = {doc.document_id: doc.content for doc in dataset.articles}
    overlap = protocol["sampling"]["overlap_bytes"]

    def windows(triplet):
        return [entry for role in "abc" for entry in triplet[f"batch_{role}"]]

    def fragments(entry):
        text = contents[entry["document_id"]][
            entry["token_start"] : entry["token_end_exclusive"]
        ]
        return {text[i : i + overlap] for i in range(len(text) - overlap + 1)}

    reference = _read(history / "sampling_plan.json")
    historical = [
        entry for triplet in reference["triplets"] for entry in windows(triplet)
    ]
    seen = set().union(*(fragments(entry) for entry in historical))
    seen_documents = set()
    historical_documents = {entry["document_id"] for entry in historical}
    unused = set(contents) - historical_documents
    assert len(unused) < 3 * len(plan["triplets"])
    for triplet in plan["triplets"]:
        entries = windows(triplet)
        assert len({e["document_id"] for e in entries}) == 3
        assert sum(e["document_id"] in unused - seen_documents for e in entries) == min(
            3, len(unused - seen_documents)
        )
        for entry in entries:
            document = entry["document_id"]
            assert not seen.intersection(fragments(entry))
            assert not entry["index_seen_earlier_in_plan"]
            assert entry["document_seen_in_reference"] == (
                document in historical_documents
            )
            seen.update(fragments(entry))
            seen_documents.add(document)
    assert plan["sampling_counts"]["historically_unused_documents_sampled"] == len(
        unused
    )
    assert plan["sampling_counts"]["repeat_article_draws_within_plan"] > 0


def test_study_uses_frozen_plan_without_opening_test_and_reports_outputs(
    inputs, single_thread, monkeypatch
):
    pytest.importorskip("matplotlib")
    protocol_path, directory, history, output = inputs
    open_bytes = Path.read_bytes

    def guard_test(path):
        assert path.name != "test-00000-of-00001.parquet"
        return open_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", guard_test)
    monkeypatch.setenv("MPLCONFIGDIR", str(directory.parent / "mpl"))
    multiseed.prepare_study(protocol_path, directory, history, output)
    assert open_bytes(output / multiseed.PROTOCOL_FILE) == open_bytes(protocol_path)
    manifest = _read(output / "dataset_manifest.json")
    assert set(manifest["splits"]) == set(manifest["shards"]) == {"train", "validation"}
    assert manifest["test_shard_opened"] is False
    with pytest.raises(FileNotFoundError, match="profile/runtime.json"):
        multiseed.run_study(output, directory, history, profile=False)

    plan = _read(output / multiseed.PLAN_FILE)
    roles = {
        tuple(entry["index"] for entry in triplet[f"batch_{role}"]): role
        for triplet in plan["triplets"]
        for role in "abc"
    }
    events = []
    extract, select = predictive_pilot._extract, predictive_pilot._prepare_methods

    def trace_extract(model, dataset, indices):
        events.append(roles[tuple(indices)])
        return extract(model, dataset, indices)

    def trace_select(*args):
        events.append("select")
        return select(*args)

    monkeypatch.setattr(predictive_pilot, "_extract", trace_extract)
    monkeypatch.setattr(predictive_pilot, "_prepare_methods", trace_select)
    tiny = multiseed.run_study(
        output, directory, history, profile=True, progress=lambda _: None
    )
    assert tiny["measured_seeds"] == 1
    write_report(output / "profile" / "runtime.json", tiny)
    runtime = multiseed.run_study(
        output, directory, history, profile=False, progress=lambda _: None
    )
    assert runtime["measured_seeds"] == 3
    assert runtime["measured_steps"] == [2, 4]
    assert runtime["matrix_measurements"] == 3 * 2 * 4 * 6 * 2
    measured_triplet = ["a", "b", *(["select"] * 6), "c"]
    assert events == measured_triplet * (2 * 2 + 3 * 2 * 4)

    experiment = output / "experiment"
    raw = _read(experiment / "raw_measurements.json")
    summary = _read(experiment / "summary.json")
    assert summary == summarize(raw)
    assert summary["primary_across_seeds"]["n"] <= 3
    assert summary["independent_unit"] == "training_seed"
    assert len(summary["primary_by_seed"]) == 3
    assert (
        summary["sampling_plan_sha256"]
        == tiny["sampling_plan_sha256"]
        == sha256_file(output / multiseed.PLAN_FILE)
    )
    assert len(raw["design"]["triplet_indices"]) == 4
    assert set(raw["measurements"][0]["matched_differences"]) == set(BASELINES)
    assert all(
        row["indices"]
        == raw["design"]["triplet_indices"][row["triplet"] - 1]["indices"]
        for row in raw["measurements"]
    )
    assert len(list(experiment.glob("seed-*/checkpoints/*.pt"))) == 6
    with (experiment / "primary_by_seed.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 3
    with (experiment / "primary_triplets.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 12
    for name in PLOT_FILES:
        image = experiment / "plots" / name
        assert image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert image.stat().st_size > 3000

    (output / multiseed.PLAN_FILE).write_text("{}")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        multiseed.run_study(output, directory, history, profile=False)


@pytest.mark.parametrize(
    "tamper", ["checkpoint_hash", "wrong_step", "wrong_seed", "wrong_model", "missing"]
)
def test_validates_checkpoint_provenance(inputs, tmp_path, single_thread, tamper):
    _, config, settings, corpus, _ = _prepared(inputs)
    directory = tmp_path / "training"
    manifest = multiseed._train_seed(
        config, corpus, directory, settings.checkpoint_steps, {}, lambda _: None
    )
    original, later = manifest["checkpoints"]
    path = directory / original["file"]
    expected = "checkpoint provenance"
    if tamper == "checkpoint_hash":
        path.write_bytes(b"wrong checkpoint")
        expected = "checkpoint SHA-256 mismatch"
    elif tamper == "missing":
        path.rename(path.with_suffix(".missing"))
        with pytest.raises(FileNotFoundError, match=path.name):
            list(multiseed._validated_checkpoints(directory, config, manifest))
        return
    else:
        checkpoint = load_checkpoint(path)
        path.rename(path.with_suffix(".original"))
        if tamper == "wrong_step":
            checkpoint = load_checkpoint(directory / later["file"])
        elif tamper == "wrong_seed":
            checkpoint.config["training"]["seed"] += 10
        elif tamper == "wrong_model":
            checkpoint.config["model"]["n_layers"] += 1
        save_checkpoint(path, checkpoint)
        original.update(sha256=sha256_file(path), size_bytes=path.stat().st_size)
    with pytest.raises(ValueError, match=expected):
        list(multiseed._validated_checkpoints(directory, config, manifest))


def test_protocol_rejects_test_and_repeated_seeds(inputs, tmp_path):
    protocol = _read(inputs[0])
    path = tmp_path / "broken.json"
    copy = deepcopy(protocol)
    copy["analysis"]["split"] = "test"
    path.write_text(json.dumps(copy))
    with pytest.raises(ValueError, match="validation-only"):
        multiseed.load_protocol(path)
    copy = deepcopy(protocol)
    copy["training_seeds"][2]["initialization"] = copy["training_seeds"][0][
        "initialization"
    ]
    path.write_text(json.dumps(copy))
    with pytest.raises(ValueError, match="three distinct"):
        multiseed.load_protocol(path)


def test_subset_loader_rejects_corpus_fingerprint_mismatch(inputs):
    _, directory, history, _ = inputs
    _, config, _, _, _ = _prepared(inputs)
    reference = _read(history / "dataset_manifest.json")
    reference["splits"]["validation"]["document_count"] += 1
    with pytest.raises(ValueError, match="pinned corpus fingerprint"):
        wikitext.load_wikitext_train_validation(directory, config.dataset, 8, reference)


@pytest.fixture
def matched_raw():
    plan = [
        {"triplet": n, "indices": {"a": [n], "b": [n + 10], "c": [n + 20]}}
        for n in range(1, 4)
    ]
    matrices = {
        "a": {"family": "attention", "layer": 0},
        "b": {"family": "mlp", "layer": 0},
    }
    raw = {
        "study": "synthetic",
        "interpretation": "synthetic",
        "phase": "experiment",
        "dataset_split": "validation",
        "corpus_fingerprint": "synthetic",
        "protocol_sha256": "synthetic",
        "sampling_plan_sha256": "synthetic",
        "design": {
            "triplet_indices": plan,
            "matrices": matrices,
            "checkpoint_steps": [40, 80],
            "ranks": [2],
            "training_seeds": [
                {"initialization": i, "shuffle": i + 100} for i in (1, 2, 3)
            ],
            "primary": {"step": 80, "rank": 2, "methods": [REPRO, "energy_pooled"]},
        },
        "measurements": [],
    }
    for step in (40, 80):
        for seed, triplet, differences in (
            (1, 1, (0.25, 0.5)),
            (1, 2, (-0.25, 0.0)),
            (2, 1, (-0.5, 0.0)),
            (2, 2, (None, float("nan"))),
        ):
            for matrix, difference in zip(matrices, differences, strict=True):
                if difference is None:
                    continue
                raw["measurements"].append(
                    {
                        **plan[triplet - 1],
                        "initialization_seed": seed,
                        "shuffle_seed": seed + 100,
                        "step": step,
                        "rank": 2,
                        "matrix": matrix,
                        "methods": {
                            REPRO: {
                                "selection_status": "ok",
                                "energy": {"c": 0.5 + difference},
                            },
                            "energy_pooled": {
                                "selection_status": "ok",
                                "energy": {"c": 0.5},
                            },
                        },
                    }
                )
    raw["measurements"][-1]["methods"][REPRO]["selection_status"] = (
        "principal_cutoff_tie"
    )
    return raw


def test_summary_averages_matrices_then_triplets_then_independent_seeds(matched_raw):
    summary = summarize(matched_raw)
    first, second, third = summary["primary_by_seed"]
    assert [t["difference"] for t in first["triplets"]] == [0.375, -0.125, None]
    assert first["difference"]["mean"] == 0.125
    assert second["difference"]["mean"] == -0.25
    assert third["difference"]["mean"] is None
    aggregate = summary["primary_across_seeds"]
    assert aggregate["mean"] == -0.0625
    assert aggregate["n"] == 2
    assert aggregate["positive"] == aggregate["negative"] == 1
    assert aggregate["sd"] == pytest.approx(0.265165)
    assert summary["independent_training_seeds_planned"] == 3
    assert second["ambiguity"][REPRO]["rate"] == pytest.approx(1 / 3)
    assert second["matrix_observations"] == 6
    assert second["missing_matrix_observations"] == 3
    assert second["valid_matrix_pairs"] == 2
    assert second["invalid_matrix_pairs"] == 4
    assert second["invalid_triplets"] == 2
    change = summary["checkpoint_changes"][0]
    assert change["difference_change"]["mean"] == 0
    assert change["valid_matched_triplets"] == 2


def test_summary_is_deterministic_and_rejects_plan_mismatches(matched_raw):
    first = summarize(matched_raw)
    matched_raw["measurements"].reverse()
    assert json.dumps(summarize(matched_raw), allow_nan=False) == json.dumps(
        first, allow_nan=False
    )
    matched_raw["measurements"].append(matched_raw["measurements"][0])
    with pytest.raises(ValueError, match="duplicate matrix measurement"):
        summarize(matched_raw)
    matched_raw["measurements"].pop()
    matched_raw["measurements"][0]["indices"] = {"a": [99], "b": [1], "c": [1]}
    with pytest.raises(ValueError, match="frozen experimental design"):
        summarize(matched_raw)
