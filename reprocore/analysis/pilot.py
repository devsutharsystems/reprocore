"""Measure an auditable WikiText-2 pair plan at two AdamW checkpoints."""

import json
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch
import yaml

from reprocore.data.wikitext import (
    PreparedCorpus,
    WikitextSource,
    load_wikitext,
    sha256_file,
)
from reprocore.training.checkpoint import load_checkpoint
from reprocore.training.config import ExperimentConfig
from reprocore.training.experiment import run_experiment
from reprocore.training.metrics import StepMetrics

from .document_sampling import SamplingMode, make_pair_plan
from .null_model import RandomSubspaceNull
from .pilot_report import aggregate, write_tables
from .reproducibility import (
    AnalysisSettings,
    _load_model,
    analysis_runtime,
    measure_pairs,
    write_report,
)

LABEL = "Exploratory WikiText-2 reproducibility pilot"


@dataclass(frozen=True)
class PilotConfig:
    experiment: ExperimentConfig
    analysis: AnalysisSettings
    split: str
    sampling_mode: SamplingMode

    @classmethod
    def from_yaml(cls, path: Path) -> "PilotConfig":
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or set(raw) != {"experiment", "analysis"}:
            raise ValueError("pilot YAML requires experiment and analysis mappings")
        if not isinstance(raw["analysis"], dict):
            raise TypeError("pilot analysis must be a mapping")
        analysis = raw["analysis"].copy()
        split = analysis.pop("split", "validation")
        mode = analysis.pop("sampling_mode", "distinct_documents")
        if "ranks" in analysis:
            analysis["ranks"] = tuple(analysis["ranks"])
        return cls(
            ExperimentConfig.from_mapping(raw["experiment"]),
            AnalysisSettings(**analysis),
            split,
            mode,
        )

    def profile(self) -> "PilotConfig":
        """Use the same workload shape with a short training and analysis budget."""
        training = replace(
            self.experiment.training,
            max_steps=4,
            checkpoint_interval=2,
            eval_interval=2,
            log_interval=2,
        )
        return replace(
            self,
            experiment=replace(self.experiment, training=training),
            analysis=replace(self.analysis, pair_count=2),
        )


def analyze_checkpoints(
    config: PilotConfig, corpus: PreparedCorpus, plan: dict, paths: tuple[Path, Path]
) -> dict:
    """Validate the saved plan and use those exact indices at both checkpoints."""
    experiment = config.experiment.bind_corpus(corpus)
    settings = config.analysis
    expected = make_pair_plan(
        corpus, settings, split=config.split, mode=config.sampling_mode
    )
    if plan != expected:
        raise ValueError(
            "saved pair plan does not match the corpus and analysis settings"
        )
    sampled = [
        (
            [example["index"] for example in pair["batch_a"]],
            [example["index"] for example in pair["batch_b"]],
        )
        for pair in plan["pairs"]
    ]
    dataset = corpus.datasets[config.split]
    generator = torch.Generator(device="cpu").manual_seed(settings.null_seed)
    nulls: dict[str, RandomSubspaceNull] = {}
    checkpoints = []
    for path in paths:
        model, source = _load_model(experiment, path)
        pairs, shapes = measure_pairs(
            model, dataset, sampled, settings, generator, nulls
        )
        checkpoints.append(
            {
                **source,
                "checkpoint_sha256": sha256_file(path),
                "pairs": pairs,
            }
        )
    if checkpoints[0]["completed_step"] >= checkpoints[1]["completed_step"]:
        raise ValueError(
            "pilot requires two checkpoints in increasing completed-step order"
        )
    return {
        "schema_version": 1,
        "label": LABEL,
        "corpus_fingerprint": corpus.source.corpus_fingerprint,
        "dataset_split": config.split,
        "model_config": asdict(experiment.model),
        "protocol": {
            "gradients": "Fixed FP32 CPU weights in evaluation mode; separate autograd graphs; "
            "batch-mean next-token cross-entropy; no clipping or optimizer steps.",
            "projection_matrices": "All attention Q, K, V, output and MLP up/down weights in all layers.",
            "subspace": "Leading left singular vectors, ambient dimension is the matrix row count.",
            "numerical_rank": "Singular values above max(shape) × FP32 epsilon × the largest singular value.",
            "candidate_ranks": list(settings.ranks),
            "null": "Independent Gaussian QR subspaces. One simulated null per ambient dimension "
            "and sorted effective ranks, shared across pairs and checkpoints. Exact expected "
            "normalized overlap is larger effective rank / ambient dimension.",
            "upper_tail_probability": "(1 + count(simulated squared overlap >= observed)) / (draws + 1). "
            "The values are descriptive and unadjusted; shared draws and comparisons induce dependence.",
        },
        "runtime": analysis_runtime(),
        "matrix_shapes": shapes,
        "checkpoints": checkpoints,
        "null_distributions": {
            key: _null_record(key, null) for key, null in nulls.items()
        },
    }


def _null_record(key: str, null: RandomSubspaceNull) -> dict:
    ambient, smaller, larger = map(int, key.split(":"))
    draws = len(null.sorted_overlaps)
    return {
        "ambient_dimension": ambient,
        "effective_ranks": [smaller, larger],
        "draws": draws,
        "minimum_empirical_probability": 1 / (draws + 1),
        "expected_normalized_overlap": null.expected_squared_overlap / smaller,
        "sample_mean_normalized_overlap": null.mean / smaller,
        "sample_sd_normalized_overlap": null.standard_deviation / smaller,
        "monte_carlo_se_of_normalized_mean": null.standard_deviation
        / (smaller * draws**0.5),
        "normalized_overlap_quantiles": {
            p: v / smaller for p, v in null.quantiles.items()
        },
        "sorted_squared_overlaps": null.sorted_overlaps,
    }


def _checkpoint_records(
    training_dir: Path,
    config: ExperimentConfig,
    corpus: PreparedCorpus,
    history: list[StepMetrics],
    steps: tuple[int, int],
) -> list[dict]:
    windows = len(corpus.datasets["train"])
    size = config.data.batch_size
    batches_per_epoch = (windows + size - 1) // size
    metadata_hash = sha256_file(training_dir / "metadata.json")
    metric_lines = (
        (training_dir / "metrics.jsonl").read_bytes().splitlines(keepends=True)
    )
    records = []
    preceding_step = 0
    for step in steps:
        path = training_dir / "checkpoints" / f"step-{step:08d}.pt"
        checkpoint = load_checkpoint(path)
        if (
            checkpoint.completed_step != step
            or checkpoint.metadata_sha256 != metadata_hash
            or checkpoint.metrics_sha256
            != sha256(b"".join(metric_lines[:step])).hexdigest()
        ):
            raise ValueError(
                f"checkpoint does not match the original training artifacts: {path}"
            )
        epochs, batches = divmod(step, batches_per_epoch)
        target_tokens = (
            epochs * windows + min(batches * size, windows)
        ) * config.data.context_length
        metrics = history[step - 1]
        stage_start = preceding_step + 1
        stage_metrics = history[preceding_step:step]
        stage_loss = sum(entry.train_loss for entry in stage_metrics) / len(
            stage_metrics
        )
        records.append(
            {
                "path": str(path),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
                "metadata_sha256": checkpoint.metadata_sha256,
                "metrics_prefix_sha256": checkpoint.metrics_sha256,
                "corpus_fingerprint": corpus.source.corpus_fingerprint,
                "completed_step": step,
                "training_target_tokens": target_tokens,
                "optimizer_parameter_groups": [
                    {key: value for key, value in group.items() if key != "params"}
                    for group in checkpoint.optimizer_state["param_groups"]
                ],
                "training_loss_step_range": [stage_start, step],
                "mean_training_batch_loss": stage_loss,
                "last_training_batch_loss": metrics.train_loss,
                "validation_loss": metrics.validation_loss,
                "validation_perplexity": metrics.validation_perplexity,
                "training_elapsed_seconds": metrics.elapsed_seconds,
            }
        )
        preceding_step = step
    return records


def run_pilot(
    config: PilotConfig,
    corpus_dir: Path,
    output_dir: Path,
    *,
    profile: bool = False,
) -> dict:
    """Train exactly two stages, write reports and return timings for each phase."""
    started = perf_counter()
    if profile:
        config = config.profile()
    experiment = config.experiment
    training = experiment.training
    interval = training.checkpoint_interval
    if (
        not isinstance(experiment.dataset, WikitextSource)
        or training.device != "cpu"
        or training.resume_checkpoint is not None
        or training.checkpoint_dir is not None
        or interval is None
        or not interval < training.max_steps <= 2 * interval
        or interval % training.eval_interval
    ):
        raise ValueError(
            "pilot requires a fresh CPU WikiText-2 run with one evaluated interval "
            "checkpoint before the final step"
        )

    corpus = load_wikitext(
        corpus_dir, experiment.dataset, experiment.data.context_length
    )
    plan = make_pair_plan(
        corpus, config.analysis, split=config.split, mode=config.sampling_mode
    )
    preparation_seconds = perf_counter() - started
    output_dir.mkdir(parents=True, exist_ok=False)
    write_report(output_dir / "dataset_manifest.json", corpus.manifest)
    training_dir = output_dir / "training"
    steps = (interval, training.max_steps)
    plan_path = output_dir / "analysis_config.json"
    write_report(
        plan_path,
        {
            "schema_version": 1,
            "checkpoint_steps": list(steps),
            "projection_selection": "all attention and MLP projection matrices in every layer",
            "profile": profile,
            "pair_plan": plan,
        },
    )
    start_training = perf_counter()
    history = run_experiment(
        experiment, training_dir, stop_after=training.max_steps, corpus=corpus
    )
    training_seconds = perf_counter() - start_training
    records = _checkpoint_records(training_dir, experiment, corpus, history, steps)
    metadata_path = training_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    write_report(
        output_dir / "training_manifest.json",
        {
            "schema_version": 1,
            "label": LABEL,
            "profile": profile,
            "config": asdict(experiment.bind_corpus(corpus)),
            "parameter_count": metadata["parameter_count"],
            "optimizer": metadata["optimizer"],
            "runtime": metadata["runtime"],
            "validation_target_tokens_per_evaluation": corpus.manifest["splits"][
                "validation"
            ]["target_token_count"],
            "metadata_path": str(metadata_path),
            "metrics_path": str(training_dir / "metrics.jsonl"),
            "checkpoints": records,
        },
    )
    start_analysis = perf_counter()
    saved_plan = json.loads(plan_path.read_text(encoding="utf-8"))["pair_plan"]
    raw = analyze_checkpoints(
        config, corpus, saved_plan, tuple(Path(record["path"]) for record in records)
    )
    raw["analysis_config_sha256"] = sha256_file(plan_path)
    raw_path = output_dir / "raw_pairs.json"
    write_report(raw_path, raw)
    analysis_seconds = perf_counter() - start_analysis
    start_reporting = perf_counter()
    summary = aggregate(json.loads(raw_path.read_text(encoding="utf-8")))
    write_report(output_dir / "summary.json", summary)
    write_tables(output_dir, summary)
    if not profile:
        from .pilot_plots import plot_summary

        plot_summary(output_dir / "summary.json", output_dir / "plots")
    return {
        "preparation_seconds": preparation_seconds,
        "training_seconds": training_seconds,
        "analysis_and_raw_report_seconds": analysis_seconds,
        "aggregation_and_plots_seconds": perf_counter() - start_reporting,
        "pilot_wall_seconds": perf_counter() - started,
    }
