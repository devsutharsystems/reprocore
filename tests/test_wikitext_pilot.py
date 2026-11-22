import csv
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest
import torch

from reprocore.analysis import pilot
from reprocore.analysis.document_sampling import make_pair_plan
from reprocore.analysis.pilot_report import aggregate, distribution
from reprocore.analysis.reproducibility import AnalysisSettings
from reprocore.data import wikitext
from reprocore.data.wikitext import (
    SPLITS,
    WIKITEXT_REVISION,
    WIKITEXT_VARIANT,
    WikitextSource,
    load_wikitext,
    prepare_corpus,
    sha256_file,
)
from reprocore.training.checkpoint import capture_rng, load_checkpoint, restore_rng
from reprocore.training.config import ExperimentConfig
from reprocore.training.experiment import run_experiment


def article(title, *body):
    return ["", f" = {title} = \n", "", *body, ""]


@pytest.fixture
def source():
    return WikitextSource(WIKITEXT_VARIANT, WIKITEXT_REVISION, 8, 256)


@pytest.fixture
def rows():
    return {
        split: article(f"{split} A", "a" * 32)
        + article(f"{split} B", "a" * 32 + " unique!")
        + article(f"{split} C", "an additional article")
        for split in SPLITS
    }


@pytest.fixture
def corpus(rows, source):
    return prepare_corpus(rows, source, 4)


def test_reconstructs_articles_and_preserves_official_splits(rows, source):
    rows["train"] = article(
        "Overview",
        "α\r\n",
        " = still in the body = \n",
        "text\n",
        "",
        " = = Nested = = \n",
        "",
        "body\n",
    )
    corpus = prepare_corpus(rows, source, 4)
    dataset = corpus.datasets["train"]
    doc = dataset.articles[0]
    assert doc.document_id == "train:1"
    assert doc.title == "Overview"
    assert (
        doc.content.decode()
        == "= Overview = \n\nα\n = still in the body = \ntext\n\n = = Nested = = \n\nbody"
    )
    assert len(dataset) == doc.token_count // 5
    assert all(
        d.document_id.startswith("validation:")
        for d in corpus.datasets["validation"].articles
    )
    assert all(
        d.document_id.startswith("test:") for d in corpus.datasets["test"].articles
    )
    x, y = dataset[0]
    assert torch.equal(x[1:], y[:-1])
    assert (
        dataset.example_record(0)["token_end_exclusive"]
        == dataset.example_record(1)["token_start"]
    )


def test_deterministic_fingerprint_binds_order_contents_and_limits(rows, source):
    baseline = prepare_corpus(rows, source, 4)
    normalized = {
        split: [row.replace("\n", "\r\n") for row in rows[split]]
        for split in reversed(SPLITS)
    }
    actual = prepare_corpus(normalized, baseline.source, 4)
    assert actual.manifest == baseline.manifest
    changed = rows | {"train": rows["train"] + article("Late", "another document")}
    assert prepare_corpus(changed, source, 4).source != baseline.source
    with pytest.raises(ValueError, match="fingerprint"):
        prepare_corpus(changed, baseline.source, 4)
    limited = prepare_corpus(rows, replace(source, max_documents_per_split=1), 4)
    assert limited.source != baseline.source
    assert (
        limited.datasets["train"].articles[0] == baseline.datasets["train"].articles[0]
    )
    assert limited.manifest["splits"]["train"]["limited_articles"] == 2


def test_removes_duplicates_and_empty_articles_before_applying_limits(rows, source):
    shared = article("Shared", "body text")
    emptied = article("Empty", "  \r\n")
    rows["test"] += shared
    rows["validation"] += shared + emptied
    rows["train"] += shared + rows["train"] + emptied
    corpus = prepare_corpus(rows, replace(source, max_documents_per_split=2), 4)
    results = corpus.manifest["splits"]
    assert results["test"]["duplicate_articles"] == 0
    assert results["validation"]["duplicate_articles"] == 1
    assert results["train"]["duplicate_articles"] == 4
    assert (
        results["train"]["empty_articles"]
        == results["validation"]["empty_articles"]
        == 1
    )
    assert all(v["document_count"] == 2 for v in results.values())


def test_crops_at_utf8_boundary_and_deduplicates_retained_prefixes(rows, source):
    rows["train"] += article("Same", "é after")
    rows["validation"] += article("Same", "é different suffix")
    corpus = prepare_corpus(rows, replace(source, max_bytes_per_document=12), 4)
    train_docs = corpus.manifest["splits"]["train"]
    assert train_docs["duplicate_articles"] == 1
    document = corpus.datasets["validation"].articles[-1]
    assert document.content == b"= Same = \n\n"
    assert document.truncated and document.token_count == 11


@pytest.mark.parametrize(
    "bad_split", [[], ["", "   "], article("Empty"), article("Tiny", ".")]
)
def test_rejects_empty_or_insufficient_partitions(rows, source, bad_split):
    with pytest.raises(ValueError, match="official train split has no usable"):
        prepare_corpus(rows | {"train": bad_split}, source, 24)


def test_rejects_missing_official_split_and_unframed_text(rows, source):
    with pytest.raises(ValueError, match="exactly the official"):
        prepare_corpus(
            {"train": rows["train"], "validation": rows["validation"]}, source, 4
        )
    with pytest.raises(ValueError, match="before first article"):
        prepare_corpus(rows | {"test": ["paragraph without title"]}, source, 4)


def test_loads_verified_local_parquet_and_rejects_changed_bytes(
    tmp_path, monkeypatch, rows, source
):
    pa = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    shards = {}
    for split, texts in rows.items():
        path = tmp_path / f"{split}-00000-of-00001.parquet"
        parquet.write_table(pa.table({"text": texts}), path)
        shards[split] = (len(texts), sha256_file(path))
    monkeypatch.setattr(wikitext, "_SHARDS", shards)
    corpus = load_wikitext(tmp_path, source, 4)
    assert corpus.manifest["shards"]["train"]["sha256"] == shards["train"][1]
    assert all(len(corpus.datasets[split].articles) == 3 for split in SPLITS)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_wikitext(tmp_path, source, 4)


@pytest.mark.parametrize("mode", ["distinct_documents", "disjoint_windows"])
def test_document_sampling_records_ranges_content_and_reuse(corpus, mode):
    settings = AnalysisSettings(batch_size=1, pair_count=40, sampling_seed=35)
    plan = make_pair_plan(corpus, settings, split="validation", mode=mode)
    assert plan == make_pair_plan(corpus, settings, split="validation", mode=mode)
    assert plan == json.loads(json.dumps(plan))
    dataset = corpus.datasets["validation"]
    for pair in plan["pairs"]:
        a, b = pair["batch_a"][0], pair["batch_b"][0]
        assert a["index"] != b["index"]
        assert (
            a["example_sha256"] == dataset.example_record(a["index"])["example_sha256"]
        )
        assert pair["shared_token_positions"] == 0
        if mode == "distinct_documents":
            assert a["document_id"] != b["document_id"]
        if a["document_id"] == b["document_id"]:
            assert (
                a["token_end_exclusive"] <= b["token_start"]
                or b["token_end_exclusive"] <= a["token_start"]
            )
    counts = plan["sampling_counts"]
    assert (
        counts["unique_example_hashes"]
        < counts["unique_indices"]
        < counts["drawn_examples"]
    )
    assert any(p["batch_b"][0]["index_seen_earlier_in_plan"] for p in plan["pairs"])
    with pytest.raises(ValueError, match="requires at least 4"):
        make_pair_plan(
            corpus,
            replace(settings, batch_size=2),
            split="validation",
            mode="distinct_documents",
        )


@pytest.fixture
def config(source):
    experiment = ExperimentConfig.from_mapping(
        {
            "model": {
                "vocab_size": 257,
                "context_length": 4,
                "n_layers": 1,
                "d_model": 8,
                "n_heads": 2,
                "mlp_ratio": 2,
            },
            "data": {"context_length": 4, "batch_size": 2, "seed": 20},
            "training": {
                "device": "cpu",
                "seed": 21,
                "max_steps": 2,
                "checkpoint_interval": 1,
                "eval_interval": 1,
            },
            "dataset": vars(source),
            "tokenizer": "byte",
        }
    )
    return pilot.PilotConfig(
        experiment,
        AnalysisSettings(
            batch_size=1,
            pair_count=3,
            ranks=(1, 2),
            null_draws=8,
            sampling_seed=22,
            null_seed=23,
        ),
        "validation",
        "distinct_documents",
    )


@pytest.fixture
def output(tmp_path, monkeypatch, config, corpus):
    path = tmp_path / "pilot"
    monkeypatch.setattr(pilot, "load_wikitext", lambda *_: corpus)
    original = capture_rng(torch.device("cpu"))
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        pilot.run_pilot(config, tmp_path, path, profile=True)
    finally:
        restore_rng(original, torch.device("cpu"))
        torch.set_num_threads(threads)
    return path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_machine_readable_reports_and_exact_plan_reuse(output, config, corpus):
    saved_config = read_json(output / "analysis_config.json")
    config = config.profile()
    expected = make_pair_plan(
        corpus, config.analysis, split="validation", mode="distinct_documents"
    )
    assert saved_config["pair_plan"] == expected
    manifest = read_json(output / "training_manifest.json")
    raw = read_json(output / "raw_pairs.json")
    summary = read_json(output / "summary.json")
    assert manifest["parameter_count"] > 0
    assert manifest["checkpoints"][0]["optimizer_parameter_groups"][0]["lr"] == (
        config.experiment.training.learning_rate
    )
    assert raw["analysis_config_sha256"] == sha256_file(output / "analysis_config.json")
    for document in (
        saved_config,
        manifest,
        raw,
        summary,
        read_json(output / "dataset_manifest.json"),
    ):
        assert document["schema_version"] == 1
    for step, stage, record in zip(
        saved_config["checkpoint_steps"],
        raw["checkpoints"],
        manifest["checkpoints"],
        strict=True,
    ):
        assert stage["completed_step"] == step
        assert (
            stage["checkpoint_sha256"]
            == record["sha256"]
            == sha256_file(Path(record["path"]))
        )
        assert (
            record["training_target_tokens"]
            == step * config.experiment.data.batch_size * corpus.context_length
        )
        assert record["validation_loss"] > 0
        for measurements, pair in zip(stage["pairs"], expected["pairs"], strict=True):
            assert measurements["indices_a"] == [e["index"] for e in pair["batch_a"]]
            assert measurements["indices_b"] == [e["index"] for e in pair["batch_b"]]
            for projection in measurements["parameters"].values():
                value = projection["by_rank"]["2"]
                assert value["status"] == "compared"
                comp = value["comparison"]
                assert len(comp["cosines"]) == value["batch_a"]["effective_rank"] == 2
                assert comp["null_key"] in raw["null_distributions"]
    assert aggregate(raw) == summary
    item = next(row for row in summary["matrix_diagnostics"] if row["rank"] == 2)
    assert item["effective_rank_a"]["median"] == 2
    assert len(item["principal_angle_cosines"]) == 2
    assert item["principal_angle_cosines"][0]["n"] == config.analysis.pair_count
    for key in ("by_checkpoint", "checkpoint_differences", "family_differences"):
        with (output / f"{key}.csv").open(newline="") as stream:
            assert len(list(csv.DictReader(stream))) == len(summary[key])


def test_rejects_checkpoint_corpus_mismatch_on_analysis_and_resume(
    output, config, corpus, rows, source
):
    paths = tuple(
        Path(c["path"])
        for c in read_json(output / "training_manifest.json")["checkpoints"]
    )
    saved = load_checkpoint(paths[0])
    assert (
        saved.config["dataset"]["corpus_fingerprint"]
        == corpus.source.corpus_fingerprint
    )
    config = config.profile()
    changed_corpus = prepare_corpus(
        rows | {"train": rows["train"] + article("Changed", "random words")}, source, 4
    )
    plan = make_pair_plan(
        changed_corpus, config.analysis, split="validation", mode="distinct_documents"
    )
    with pytest.raises(ValueError, match="checkpoint dataset.corpus_fingerprint"):
        pilot.analyze_checkpoints(config, changed_corpus, plan, paths)
    resumed = replace(
        config.experiment,
        training=replace(config.experiment.training, resume_checkpoint=paths[0]),
    )
    with pytest.raises(ValueError, match="checkpoint dataset configuration"):
        run_experiment(resumed, output / "training", corpus=changed_corpus)


def test_analysis_leaves_model_modes_gradients_state_and_rng_unchanged(
    output, config, corpus, monkeypatch
):
    paths = tuple(
        Path(c["path"])
        for c in read_json(output / "training_manifest.json")["checkpoints"]
    )
    config = config.profile()
    plan = read_json(output / "analysis_config.json")["pair_plan"]
    original_load = pilot._load_model
    models = []
    forwards = []

    def inspect_model(*args):
        model, provenance = original_load(*args)
        model.train()
        list(model.modules())[-1].eval()
        next(model.parameters()).grad = torch.ones_like(next(model.parameters()))
        states = {key: val.clone() for key, val in model.state_dict().items()}
        modes = [module.training for module in model.modules()]
        gradients = [
            p.grad.clone() if p.grad is not None else None for p in model.parameters()
        ]
        model.register_forward_pre_hook(
            lambda current, _: forwards.append([m.training for m in current.modules()])
        )
        models.append((model, states, modes, gradients))
        return model, provenance

    monkeypatch.setattr(pilot, "_load_model", inspect_model)
    original_rng = capture_rng(torch.device("cpu"))
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        pilot.analyze_checkpoints(config, corpus, plan, paths)
    finally:
        torch.set_num_threads(threads)
    current_rng = capture_rng(torch.device("cpu"))
    assert torch.equal(original_rng.pop("torch_cpu"), current_rng.pop("torch_cpu"))
    assert original_rng == current_rng
    assert len(forwards) == 8 and not any(any(modes) for modes in forwards)
    for model, states, modes, gradients in models:
        assert all(
            torch.equal(value, states[key]) for key, value in model.state_dict().items()
        )
        assert modes == [module.training for module in model.modules()]
        for param, before in zip(model.parameters(), gradients, strict=True):
            if before is None:
                assert param.grad is None
            else:
                assert torch.equal(before, param.grad)
    plan["pairs"][0]["batch_a"][0]["index"] += 1
    with pytest.raises(ValueError, match="saved pair plan"):
        pilot.analyze_checkpoints(config, corpus, plan, paths)


def test_descriptive_statistics_and_pairwise_delta_before_aggregation(output):
    assert distribution([1, 3]) == pytest.approx(
        {"n": 2, "mean": 2, "sd": 2**0.5, "median": 2, "q10": 1.2, "q90": 2.8}
    )
    assert distribution([])["mean"] is None
    assert distribution([4])["sd"] is None
    raw = read_json(output / "raw_pairs.json")
    early, late = raw["checkpoints"]
    matrix = next(iter(raw["matrix_shapes"]))
    left, right = (stage["pairs"] for stage in (early, late))
    expected = [
        b["parameters"][matrix]["by_rank"]["1"]["comparison"]["normalized_overlap"]
        - a["parameters"][matrix]["by_rank"]["1"]["comparison"]["normalized_overlap"]
        for a, b in zip(left, right, strict=True)
    ]
    delta = next(
        r
        for r in aggregate(raw)["checkpoint_differences"]
        if r["projection"] == matrix and r["rank"] == 1
    )
    assert delta["normalized_overlap"] == distribution(expected)
    right[0]["indices_a"] = [-1]
    with pytest.raises(ValueError, match="identical nonempty pair plans"):
        aggregate(raw)


def test_example_fingerprint_includes_eod_and_final_target(source):
    rows = {split: article(f"A{i}", "bbbb") for i, split in enumerate(SPLITS)}
    dataset = prepare_corpus(rows, source, 1).datasets["train"]
    index = len(dataset) - 1
    x, y = dataset[index]
    assert y[-1] == 256
    tokens = [*x.tolist(), y[-1].item()]
    assert (
        dataset.example_record(index)["example_sha256"]
        == sha256(b"".join(token.to_bytes(2, "big") for token in tokens)).hexdigest()
    )


def test_captured_energy_uses_zero_baseline_across_ranks(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    from reprocore.analysis import pilot_plots

    matrix = {"group": "matrix", "projection": "blocks.0.attn.q_proj.weight"}
    overlap = {"n": 2, "mean": 0.4, "q10": 0.3, "q90": 0.5}
    energy = {"n": 2, "mean": 0.98, "q10": 0.97, "q90": 0.99}
    summary = {
        "dataset_split": "validation",
        "by_checkpoint": [
            {
                **matrix,
                "step": step,
                "rank": rank,
                "pair_count": 2,
                "captured_energy": energy,
                "normalized_overlap": overlap,
                "expected_null_overlap": {"mean": 0.05},
            }
            for rank in (2, 8)
            for step in (40, 80)
        ],
        "checkpoint_differences": [
            {**matrix, "rank": rank, "normalized_overlap": overlap} for rank in (2, 8)
        ],
    }
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(summary), encoding="utf-8")
    limits = []

    def capture_limits(fig, _output_dir, filename):
        if filename == "captured_energy.png":
            limits.extend(axis.get_ylim() for axis in fig.axes)
        pilot_plots.plt.close(fig)

    monkeypatch.setattr(pilot_plots, "_finish", capture_limits)
    pilot_plots.plot_summary(path, tmp_path / "plots")

    assert len(limits) == 2
    assert limits[0] == limits[1]
    lower, upper = limits[0]
    assert lower == 0
    assert upper >= 1
