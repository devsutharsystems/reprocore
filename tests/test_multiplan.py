"""Synthetic checks for Task 011, without any dataset downloads."""

import csv
import json
import random
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import pairwise, product
from pathlib import Path

import pytest
import torch

from reprocore.analysis import multiplan, multiseed
from reprocore.analysis.multiplan_plots import PLOT_FILES
from reprocore.analysis.multiplan_report import (
    BALANCED,
    CELL_COMPLETE,
    PAIRWISE,
    summarize,
    write_results,
)
from reprocore.analysis.multiplan_sampling import (
    AB_PLANS,
    C_PLANS,
    PLAN_ROLES,
    SamplingExhausted,
    make_crossed_plans,
)
from reprocore.analysis.reproducibility import _load_model, write_report
from reprocore.data import wikitext
from reprocore.data.wikitext import sha256_file
from reprocore.training.checkpoint import Checkpoint, save_checkpoint
from reprocore.training.config import ExperimentConfig

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
PROTOCOL = CONFIGS / "wikitext2_multiplan_v1.json"
REPRO, POOLED = multiplan.METHODS


def _read(path):
    return json.loads(path.read_bytes())


def _corpus_rows(documents):
    rng = random.Random(588)
    return {
        split: [
            row
            for i in range(documents)
            for row in (
                "",
                f" = {split} article {i} = ",
                "",
                "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=250)),
            )
        ]
        for split in wikitext.SPLITS
    }


def _source(documents):
    return wikitext.WikitextSource(
        wikitext.WIKITEXT_VARIANT, wikitext.WIKITEXT_REVISION, documents, 240
    )


@pytest.fixture
def sampled():
    corpus = wikitext.prepare_corpus(_corpus_rows(24), _source(24), 8)
    sampling = _read(PROTOCOL)["sampling"]
    sampling.update(overlap_bytes=7, triplet_count=6)
    return corpus.datasets["validation"], corpus.source.corpus_fingerprint, sampling


def test_frozen_protocol_is_exact():
    protocol = multiplan.load_protocol(PROTOCOL)
    primary = protocol["primary"]
    assert (primary["step"], primary["rank"], primary["candidate_rank"]) == (80, 2, 8)
    assert primary["projection_count"] == 12
    assert protocol["sampling"]["ab_seeds"] == [200, 201, 202]
    assert protocol["sampling"]["c_seeds"] == [210, 211, 212]
    assert protocol["sampling"]["overlap_bytes"] == 32


def test_deterministic_plans_and_hashes(sampled, tmp_path):
    plans, audit = make_crossed_plans(*sampled)
    repeated, repeated_audit = make_crossed_plans(*sampled)
    assert plans == repeated
    assert audit == repeated_audit
    for label in PLAN_ROLES:
        first, second = tmp_path / f"{label}.json", tmp_path / f"{label}-again.json"
        write_report(first, plans[label])
        write_report(second, repeated[label])
        assert first.read_bytes() == second.read_bytes()
        assert sha256_file(first) == sha256_file(second)
    assert len({sha256_file(tmp_path / f"{label}.json") for label in plans}) == 6
    assert audit["repeated_article_draws"] == 6 * 18 - audit["distinct_articles"]
    assert sum(audit["rejected_attempts"].values()) > 0
    for plan in plans.values():
        retries = defaultdict(list)
        for rejected in plan["rejected_attempts"]:
            retries[rejected["triplet"]].append(rejected["attempt"])
            assert rejected["reasons"]
            assert rejected["windows"]
        for triplet in plan["triplets"]:
            assert retries[triplet["triplet"]] == list(
                range(1, triplet["accepted_attempt"])
            )


def test_all_nine_cells_and_global_content_disjointness(sampled):
    dataset, _, sampling = sampled
    plans, audit = make_crossed_plans(*sampled)
    articles = {article.document_id: article for article in dataset.articles}
    spans = defaultdict(list)
    windows, contexts, fragments = set(), set(), set()
    for index in range(sampling["triplet_count"]):
        documents = defaultdict(set)
        for label, roles in PLAN_ROLES.items():
            for role in roles:
                batch = plans[label]["triplets"][index][f"batch_{role}"]
                assert len(batch) == 2
                for window in batch:
                    document = window["document_id"]
                    assert window["split"] == "validation"
                    assert (
                        dataset.example_record(window["index"]).items()
                        <= window.items()
                    )
                    assert window["index"] not in windows
                    assert window["context_sha256"] not in contexts
                    windows.add(window["index"])
                    contexts.add(window["context_sha256"])
                    start, end = window["token_start"], window["token_end_exclusive"]
                    spans[document].append((start, end))
                    text = articles[document].content[start:end]
                    width = sampling["overlap_bytes"]
                    current = {
                        text[i : i + width] for i in range(len(text) - width + 1)
                    }
                    assert not fragments & current
                    fragments.update(current)
                    assert document not in documents[label]
                    documents[label].add(document)
        assert len(set().union(*documents.values())) == 18
        for ab, c in product(AB_PLANS, C_PLANS):
            assert not documents[ab] & documents[c]
    for values in spans.values():
        assert all(left[1] <= right[0] for left, right in pairwise(sorted(values)))
    assert {document for document, values in spans.items() if len(values) > 1} == set(
        audit["article_reuse"]
    )
    assert all(
        len(check["crossed_cells"]) == 9
        and all(not cell["shared_documents"] for cell in check["crossed_cells"])
        for check in audit["matched_index_checks"]
    )


def test_sampling_fails_with_too_few_articles_or_exhausted_attempts(
    sampled, monkeypatch
):
    dataset, identity, sampling = sampled
    short = wikitext.ArticleDataset(dataset.articles[:17], 8)
    with pytest.raises(ValueError, match="requires 18.*only 17"):
        make_crossed_plans(short, identity, sampling)
    monkeypatch.setattr(
        "reprocore.analysis.multiplan_sampling._screen",
        lambda *args: (["duplicate_context"], set(), set(), set()),
    )
    with pytest.raises(SamplingExhausted, match="AB1 triplet 1 exhausted 2") as error:
        make_crossed_plans(
            dataset, identity, {**sampling, "max_attempts_per_plan_index": 2}
        )
    assert len(error.value.plans["AB1"]["rejected_attempts"]) == 2


def test_checkpoint_selection_precedes_all_c_and_uses_shared_fp32_gradients(
    sampled, monkeypatch
):
    dataset, _, _ = sampled
    plans, _ = make_crossed_plans(*sampled)
    _, _, settings = multiseed.load_protocol(CONFIGS / "wikitext2_multiseed_v1.json")
    settings = replace(settings, ranks=(2,), candidate_rank=3)
    weights = {"matrix": torch.empty(10, 10)}
    monkeypatch.setattr(multiplan, "_projections", lambda *_: weights)
    inputs = {}
    for label, roles in PLAN_ROLES.items():
        for triplet in plans[label]["triplets"][:2]:
            for role in roles:
                indices = tuple(entry["index"] for entry in triplet[f"batch_{role}"])
                inputs[indices] = (label, triplet["triplet"], role)
    generated, events, fits = {}, [], []
    generator = torch.Generator().manual_seed(116)

    def extract(model, value, indices):
        assert value is dataset
        key = inputs[tuple(indices)]
        assert key not in generated
        _, _, role = key
        if role == "c":
            assert len(fits) == 6
        values = torch.randn(10, 10, generator=generator)
        generated[key] = values
        events.append(key)
        return {"matrix": values}, None

    select = multiplan.select_bases
    evaluate = multiplan.evaluate_bases

    def select_spy(a, b, ranks, candidate_rank, **kwargs):
        label, triplet, _ = events[-1]
        assert a is generated[label, triplet, "a"]
        assert b is generated[label, triplet, "b"]
        result, diagnostics = select(a, b, ranks, candidate_rank, **kwargs)
        # Two production methods share one selection call and only the A/B inputs.
        assert result[2][REPRO].basis.shape == result[2][POOLED].basis.shape == (10, 2)
        fits.append((result[2][REPRO], result[2][POOLED]))
        return result, diagnostics

    evaluations = []

    def evaluate_spy(gradients, selections):
        _, triplet, _ = events[-1]
        c = next(key for key, value in generated.items() if value is gradients["c"])
        ab = next(key for key, value in generated.items() if value is gradients["a"])
        assert c[1] == ab[1] == triplet
        assert gradients["b"] is generated[ab[0], triplet, "b"]
        assert any(
            selections[2][REPRO] is repro and selections[2][POOLED] is pooled
            for repro, pooled in fits
        )
        evaluations.append((ab[0], c[0], triplet, id(gradients["c"])))
        return evaluate(gradients, selections)

    monkeypatch.setattr(multiplan, "_extract", extract)
    monkeypatch.setattr(multiplan, "select_bases", select_spy)
    monkeypatch.setattr(multiplan, "evaluate_bases", evaluate_spy)
    rows = list(
        multiplan.measure(object(), dataset, plans, 2, settings, (2,), controls=False)
    )
    assert len(generated) == len(rows) == 18
    assert {(row["ab_plan"], row["c_plan"], row["triplet"]) for row in rows} == set(
        product(AB_PLANS, C_PLANS, (1, 2))
    )
    for c, triplet in product(C_PLANS, (1, 2)):
        assert (
            len(
                {
                    pointer
                    for _, plan, i, pointer in evaluations
                    if (plan, i) == (c, triplet)
                }
            )
            == 1
        )
    assert all(not row["invalid_reasons"] for row in rows)
    assert any(row["advantage"] < 0 for row in rows)
    plans["C1"]["split"] = "test"
    with pytest.raises(ValueError, match="requires validation only"):
        list(
            multiplan.measure(
                object(), dataset, plans, 2, settings, (2,), controls=False
            )
        )
    assert len(generated) == 18


def _matrix_row(seed, ab, c, triplet, matrix, difference, *, failure=False):
    row = {
        "initialization_seed": seed,
        "shuffle_seed": seed + 1,
        "step": 80,
        "rank": 2,
        "ab_plan": ab,
        "c_plan": c,
        "triplet": triplet,
        "matrix": matrix,
        "gradients": {role: {"status": "ok"} for role in ("a", "b", "c")},
        "selection": {"alignment": None},
        "methods": {
            REPRO: {
                "selection_status": "candidate_cutoff_tie" if failure else "ok",
                "energy": {"c": None if failure else (1 + difference) / 2},
                "selected_rank": 0 if failure else 2,
            },
            POOLED: {
                "selection_status": "ok",
                "energy": {"c": (1 - difference) / 2},
                "selected_rank": 2,
            },
        },
    }
    _, value, reasons = multiplan.paired_scores(row, POOLED)
    return {**row, "advantage": value, "invalid_reasons": reasons}


def _raw():
    seeds = (180, 182, 184)
    rows = []
    for seed, ab, c, triplet, matrix in product(
        seeds, AB_PLANS, C_PLANS, (1, 2), ("attn", "mlp")
    ):
        if seed == 180:
            value = (-0.4 if matrix == "attn" else 0.2) if triplet == 1 else 0.8
        elif seed == 182:
            value = (0.3, 0.5)[triplet - 1]
        else:
            value = (-0.5, -0.3)[triplet - 1]
        fail = (seed, ab, c, triplet, matrix) == (180, "AB1", "C1", 2, "mlp")
        rows.append(_matrix_row(seed, ab, c, triplet, matrix, value, failure=fail))
    return {
        "study": multiplan.STUDY,
        "split": "validation",
        "primary": _read(PROTOCOL)["primary"],
        "phase": "primary",
        "frozen_sha256": {"plan-AB1.json": "synthetic"},
        "design": {
            "training_seeds": [
                {"initialization": seed, "shuffle": seed + 1} for seed in seeds
            ],
            "ab_plans": list(AB_PLANS),
            "c_plans": list(C_PLANS),
            "triplet_ids": [1, 2],
            "checkpoint_rank_pairs": [[80, 2]],
            "matrices": {
                "attn": {"family": "attention", "layer": 0},
                "mlp": {"family": "mlp", "layer": 0},
            },
        },
        "measurements": rows,
    }


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (("a", "zero_gradient"), "gradient_a:zero_gradient"),
        (("b", "nonfinite_gradient"), "gradient_b:nonfinite_gradient"),
        (("c", "unavailable"), "gradient_c:unavailable"),
        (
            (REPRO, "insufficient_candidate_rank"),
            f"{REPRO}:insufficient_candidate_rank",
        ),
        ((POOLED, "energy_cutoff_tie"), f"{POOLED}:energy_cutoff_tie"),
        ((POOLED, 1), f"{POOLED}:selected_rank_mismatch"),
    ],
)
def test_invalid_pairs_are_not_wins_and_status_is_preserved(change, reason):
    row = _matrix_row(180, "AB1", "C1", 1, "attn", 0.7)
    role, status = change
    if role in ("a", "b", "c"):
        row["gradients"][role]["status"] = status
    else:
        field = "selected_rank" if type(status) is int else "selection_status"
        row["methods"][role][field] = status
    _, advantage, reasons = multiplan.paired_scores(row, POOLED)
    assert advantage is None and reason in reasons


def test_balanced_and_pairwise_cohorts_follow_nested_aggregation():
    summary, rows, matched = summarize(_raw(), minimum=2)
    comparison = summary["comparisons"][0]
    cohorts = comparison["cohorts"]
    balanced = cohorts[BALANCED]
    assert len(balanced["cells"]) == 27
    assert len(matched) == 3 * 2 * 3
    first, second, third = balanced["seeds"]
    assert [seed["advantage"] for seed in (first, second, third)] == pytest.approx(
        [-0.1, 0.4, -0.4]
    )
    assert balanced["across_seeds"]["advantage"] == pytest.approx(-0.1 / 3)
    assert balanced["across_seeds"]["cell_wins"]["positive"] == 9
    assert balanced["across_seeds"]["cell_triplet_wins"]["attempted"] == 54
    assert balanced["across_seeds"]["cell_triplet_wins"]["n"] == 45
    assert first["balanced_triplet_ids"] == [1] and first["limited_complete_cohort"]
    cell = balanced["cells"][0]
    assert cell["invalid_matrices"] == cell["cell_incomplete_triplets"] == 1
    assert cohorts[PAIRWISE]["cells"][0]["included_triplet_ids"] == [1, 2]
    assert cohorts[PAIRWISE]["cells"][0]["advantage"] == pytest.approx(0.35)
    assert cohorts[CELL_COMPLETE]["cells"][0]["included_triplet_ids"] == [1]
    assert cohorts[CELL_COMPLETE]["cells"][1]["included_triplet_ids"] == [1, 2]
    assert any(
        row["failure_reasons"] == {f"{REPRO}:candidate_cutoff_tie": 1} for row in rows
    )
    assert any(row["cohort"] == PAIRWISE and "included" in row for row in rows)
    assert (
        comparison["plan_sensitivity"][0]["selection"]["fixed_plan_comparisons"][0][
            "range"
        ]
        == 0
    )
    assert balanced["across_seeds"]["worst_cell"]["advantage"] == pytest.approx(-0.4)


def test_incomplete_grid_is_an_error():
    raw = _raw()
    raw["measurements"].pop()
    with pytest.raises(ValueError, match="incomplete.*crossed"):
        summarize(raw, minimum=2)


def test_empty_balanced_seed_preserves_three_seed_denominator():
    raw = _raw()
    raw["measurements"] = [
        _matrix_row(180, "AB1", "C1", 1, "attn", 0.7, failure=True)
        if (
            row["initialization_seed"],
            row["ab_plan"],
            row["c_plan"],
            row["triplet"],
            row["matrix"],
        )
        == (180, "AB1", "C1", 1, "attn")
        else row
        for row in raw["measurements"]
    ]
    summary, _, _ = summarize(raw, minimum=2)
    balanced = summary["comparisons"][0]["cohorts"][BALANCED]
    assert balanced["seeds"][0]["advantage"] is None
    assert balanced["across_seeds"]["advantage"] is None


def test_reports_and_plots_preserve_negative_values(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    write_results(tmp_path, _raw(), _read(PROTOCOL))
    json_result = _read(tmp_path / "summary.json")["comparisons"][0]["cohorts"][
        BALANCED
    ]
    assert json_result["cells"][0]["advantage"] == pytest.approx(-0.1)
    assert _read(tmp_path / "triplets.json")["cell_triplets"]
    with (tmp_path / "raw_measurements.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert min(float(row["advantage"]) for row in rows if row["advantage"]) < 0
    assert any(
        row["invalid_reasons"] == '["reproducibility:candidate_cutoff_tie"]'
        for row in rows
    )
    assert {path.name for path in (tmp_path / "plots").glob("*.png")} == set(PLOT_FILES)
    for name in PLOT_FILES:
        assert (tmp_path / "plots" / name).read_bytes().startswith(b"\x89PNG")


@pytest.fixture
def local_study(tmp_path, monkeypatch):
    arrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    corpus_dir, task008, reference, output = (
        tmp_path / label for label in ("corpus", "task008", "reference", "output")
    )
    corpus_dir.mkdir()
    shards = {}
    for split, rows in _corpus_rows(24).items():
        path = corpus_dir / f"{split}-00000-of-00001.parquet"
        parquet.write_table(arrow.table({"text": rows}), path)
        shards[split] = len(rows), sha256_file(path)
    monkeypatch.setattr(wikitext, "_SHARDS", shards)
    full = wikitext.load_wikitext(corpus_dir, _source(24), 8)
    subset = wikitext.load_wikitext_train_validation(
        corpus_dir, full.source, 8, full.manifest
    )
    write_report(reference / "dataset_manifest.json", full.manifest)
    write_report(task008 / "dataset_manifest.json", subset.manifest)
    (corpus_dir / "test-00000-of-00001.parquet").unlink()

    calls = []
    read_shards = wikitext._read_shards

    def read_only_train_validation(directory, source, splits):
        calls.append(splits)
        assert splits == ("train", "validation")
        return read_shards(directory, source, splits)

    monkeypatch.setattr(wikitext, "_read_shards", read_only_train_validation)
    prior = _read(CONFIGS / "wikitext2_multiseed_v1.json")
    protocol = _read(PROTOCOL)
    protocol["git_head"] = multiplan._source_revision()["git_head"]
    experiment = prior["experiment"]
    experiment["model"].update(context_length=8, d_model=8, n_heads=2)
    experiment["data"]["context_length"] = 8
    experiment["dataset"] = asdict(full.source)
    prior["training_target_tokens_per_seed"] = 80 * 8 * 8
    full_hash = sha256_file(reference / "dataset_manifest.json")
    prior["historical"]["dataset_manifest_sha256"] = full_hash
    write_report(task008 / "analysis_protocol.json", prior)

    hashes = {
        "protocol_sha256": sha256_file(task008 / "analysis_protocol.json"),
        "sampling_plan_sha256": sha256(
            b"synthetic historical plan identity"
        ).hexdigest(),
        "dataset_manifest_sha256": sha256_file(task008 / "dataset_manifest.json"),
    }
    protocol["provenance"].update(
        **{f"task008_{key}": value for key, value in hashes.items()},
        audited_full_manifest_sha256=full_hash,
        dataset=experiment["dataset"],
        architecture=experiment["model"],
        train_validation_fingerprint=subset.manifest["train_validation_fingerprint"],
        validation_content_sha256=subset.manifest["splits"]["validation"][
            "content_sha256"
        ],
        validation_shard_sha256=subset.manifest["shards"]["validation"]["sha256"],
    )
    protocol["sampling"]["overlap_bytes"] = 7
    history = [
        (json.dumps({"step": step, "elapsed_seconds": step * 0.25}) + "\n").encode()
        for step in range(1, 81)
    ]
    for pair in protocol["training_seeds"]:
        config = multiseed._seed_config(ExperimentConfig.from_mapping(experiment), pair)
        directory = task008 / "experiment" / f"seed-{pair['initialization']}"
        model, _ = _load_model(config, None)
        metadata = directory / "metadata.json"
        write_report(
            metadata,
            {
                "config": asdict(config),
                "device": "cpu",
                "optimizer": "AdamW",
                "runtime": {"torch_default_dtype": "torch.float32"},
            },
        )
        metrics = directory / "metrics.jsonl"
        metrics.write_bytes(b"".join(history))
        pair["training_metadata_sha256"] = sha256_file(metadata)
        pair["metrics_sha256"] = sha256_file(metrics)
        for checkpoint in pair["checkpoints"]:
            step = checkpoint["step"]
            path = directory / "checkpoints" / f"step-{step:08d}.pt"
            prefix_hash = sha256(b"".join(history[:step])).hexdigest()
            save_checkpoint(
                path,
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
                    pair["training_metadata_sha256"],
                    prefix_hash,
                ),
            )
            checkpoint.update(
                sha256=sha256_file(path), metrics_prefix_sha256=prefix_hash
            )
        manifest = directory / "training_manifest.json"
        write_report(
            manifest,
            {
                "schema_version": 1,
                **hashes,
                "initialization_seed": pair["initialization"],
                "shuffle_seed": pair["shuffle"],
                "optimizer": "AdamW",
                "config": asdict(config),
                "training_metadata_sha256": pair["training_metadata_sha256"],
                "metrics_sha256": pair["metrics_sha256"],
                "checkpoints": multiseed._checkpoint_records(directory, (40, 80)),
            },
        )
        pair["training_manifest_sha256"] = sha256_file(manifest)
    protocol_path = tmp_path / "task011.json"
    write_report(protocol_path, protocol)
    return protocol_path, (corpus_dir, task008, reference), output, calls


def test_freeze_and_reload_use_verified_models_and_never_read_test(
    local_study, monkeypatch
):
    protocol, paths, output, calls = local_study

    def unexpected_extraction(*args):
        pytest.fail("freezing input artifacts extracted gradients")

    monkeypatch.setattr(multiplan, "_extract", unexpected_extraction)
    multiplan.prepare_study(protocol, *paths, output)
    frozen, inputs, plans = multiplan._load_frozen(output, *paths)
    assert calls == [("train", "validation")] * 2
    assert inputs.corpus_manifest["test_shard_opened"] is False
    assert len(inputs.matrices) == 12
    assert set(inputs.models) == set(product((180, 182, 184), (40, 80)))
    assert len(plans) == 6
    assert len(frozen["sha256"]) == 11
    assert all(
        sha256_file(output / name) == digest
        for name, digest in frozen["sha256"].items()
    )
    checked = _read(output / multiplan.CHECKPOINT_FILE)
    assert checked["tokenizer"] == "byte"
    assert checked["checkpoints_by_seed"][0]["checkpoints"][1]["completed_step"] == 80
    plan_path = output / "plan-C1.json"
    plan = deepcopy(plans["C1"])
    plan["triplets"][0]["batch_c"].reverse()
    plan_path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        multiplan._load_frozen(output, *paths)
    frozen["sha256"]["plan-C1.json"] = sha256_file(plan_path)
    (output / multiplan.FROZEN_FILE).write_text(json.dumps(frozen))
    with pytest.raises(
        ValueError, match="verified inputs disagree with frozen plan-C1"
    ):
        multiplan._load_frozen(output, *paths)


@pytest.mark.parametrize(
    ("artifact", "reason"),
    [
        ("corpus/validation-00000-of-00001.parquet", "shard SHA-256 mismatch"),
        (
            "task008/experiment/seed-180/metrics.jsonl",
            "training metrics SHA-256 mismatch",
        ),
        (
            "task008/experiment/seed-180/checkpoints/step-00000080.pt",
            "checkpoint SHA-256 mismatch",
        ),
    ],
)
def test_bad_corpus_checkpoint_or_metrics_prevents_freezing(
    local_study, artifact, reason
):
    protocol, paths, output, _ = local_study
    with (protocol.parent / artifact).open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match=reason):
        multiplan.prepare_study(protocol, *paths, output)
    assert not output.exists()
