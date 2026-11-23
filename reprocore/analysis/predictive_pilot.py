"""Run the exploratory held-out gradient pilot on existing CPU checkpoints."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch
import yaml

from reprocore.data.wikitext import (
    SPLITS,
    PreparedCorpus,
    WikitextSource,
    load_wikitext,
    sha256_file,
)
from reprocore.training.config import ExperimentConfig

from .document_sampling import make_triplet_plan
from .gradients import extract_gradients, projection_weights
from .null_model import draw_random_bases
from .predictive import BasisSelection, evaluate_bases, select_bases
from .predictive_report import POOLED_DIFFERENCE, aggregate, write_tables
from .reproducibility import (
    _batch,
    _load_model,
    _validate_sampling,
    _validate_seed,
    analysis_runtime,
    write_report,
)

LABEL = "Exploratory WikiText-2 held-out gradient pilot"
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "out_proj", "up_proj", "down_proj")
ROLES = ("a", "b", "c")
PROTOCOL = {
    "interpretation": "Exploratory within-partition prediction. This is neither an independent "
    "test-set evaluation nor a test of optimizer performance.",
    "gradients": "Frozen FP32 CPU parameters in evaluation mode; separate autograd graphs "
    "for batch-mean next-token cross-entropy; no clipping or optimizer updates.",
    "reproducibility": "Use resolved leading left SVD bases U_A and U_B up to candidate rank. "
    "If U_A.T @ U_B = L diag(cosines) R.T, take the first k columns of U_A @ L and U_B @ R, "
    "add paired columns, then take the reduced QR span. Report a failure for a candidate SVD "
    "cutoff tie, too few resolved directions, a selected cosine at or below tolerance, or a "
    "principal cosine gap across k at or below tolerance.",
    "energy_average": "Top-k left singular span of (G_A + G_B) / 2 in FP32, with the same "
    "gradient SVD and cutoff checks used for the A-only diagnostic.",
    "energy_pooled": "Top-k left singular span of the FP32 column concatenation [G_A G_B], "
    "equivalently the leading eigenspace of G_A @ G_A.T + G_B @ G_B.T. Use the shared "
    "SVD rank and cutoff checks on the concatenated matrix. This exploratory baseline "
    "was added after reviewing the initial pilot results.",
    "energy_a": "Optional top-k left singular span of G_A.",
    "random": "Mean score over seeded FP32 Gaussian reduced QR bases of rank k. Exact "
    "expected fraction is k / ambient dimension. Each seed is the integer formed by the "
    "first eight SHA-256 bytes (big-endian) of root_seed:triplet:full_matrix_name:k. "
    "The same random bases recur across checkpoints for that key.",
    "cutoffs": "Gradient numerical rank counts singular values above max(shape) * eps(FP32) * "
    "sigma_max. A gap at a gradient SVD cutoff at or below that tolerance is unresolved. "
    "For principal cosines the tolerance is ambient dimension * eps(FP32). The reproducibility "
    "method's selection numerical rank counts cosines above this tolerance; the random "
    "control's equals its selected rank.",
    "prediction_score": "Squared Frobenius norm of U.T @ G_C divided by squared Frobenius "
    "norm of G_C. Zero, nonfinite, and unavailable evaluation gradients have null scores. "
    "Gradient rank estimates on C are diagnostics only.",
    "paired_difference": "Reproducibility minus energy_average held-out score on the same "
    "triplet, matrix, rank, and checkpoint; null when either score is unavailable.",
    POOLED_DIFFERENCE: "Reproducibility minus energy_pooled held-out score using the same "
    "matched keys and availability rule. The original comparison retains its own cohort.",
}


@dataclass(frozen=True)
class PredictiveSettings:
    split: str
    checkpoint_steps: tuple[int, int]
    ranks: tuple[int, ...]
    candidate_rank: int
    projections: tuple[str, ...]
    batch_size: int
    triplet_count: int
    sampling_seed: int
    random_seed: int
    random_draws: int
    include_a_only: bool = False

    def __post_init__(self) -> None:
        _validate_sampling(self.batch_size, self.triplet_count, self.sampling_seed)
        _validate_seed("random_seed", self.random_seed)
        if self.split not in SPLITS:
            raise ValueError("split must be an official WikiText partition")
        if (
            len(self.checkpoint_steps) != 2
            or any(type(step) is not int or step < 1 for step in self.checkpoint_steps)
            or self.checkpoint_steps[0] >= self.checkpoint_steps[1]
        ):
            raise ValueError(
                "checkpoint_steps must contain two increasing positive steps"
            )
        if (
            type(self.candidate_rank) is not int
            or not self.ranks
            or any(
                type(k) is not int or not 1 <= k < self.candidate_rank
                for k in self.ranks
            )
            or len(set(self.ranks)) != len(self.ranks)
        ):
            raise ValueError(
                "ranks must be unique positive integers smaller than candidate_rank"
            )
        if (
            not self.projections
            or any(p not in PROJECTIONS for p in self.projections)
            or len(set(self.projections)) != len(self.projections)
        ):
            raise ValueError(
                "projections must specify unique attention or MLP projections"
            )
        if type(self.random_draws) is not int or self.random_draws < 1:
            raise ValueError("random_draws must be a positive integer")
        if type(self.include_a_only) is not bool:
            raise ValueError("include_a_only must be boolean")


def load_config(path: Path) -> tuple[ExperimentConfig, PredictiveSettings, Path]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != {"experiment_config", "analysis"}:
        raise ValueError("configuration requires experiment_config and analysis")
    experiment_path = path.parent / raw["experiment_config"]
    experiment = ExperimentConfig.from_mapping(
        yaml.safe_load(experiment_path.read_text(encoding="utf-8"))["experiment"]
    )
    analysis = dict(raw["analysis"])
    for key in ("checkpoint_steps", "ranks", "projections"):
        analysis[key] = tuple(analysis[key])
    return experiment, PredictiveSettings(**analysis), experiment_path


def _plan(corpus: PreparedCorpus, settings: PredictiveSettings) -> dict:
    return make_triplet_plan(
        corpus,
        split=settings.split,
        batch_size=settings.batch_size,
        triplet_count=settings.triplet_count,
        seed=settings.sampling_seed,
    )


def _projections(model, settings: PredictiveSettings) -> dict:
    matrices = {
        name: weight
        for name, weight in projection_weights(model).items()
        if name.split(".")[-2] in settings.projections
    }
    for name, weight in matrices.items():
        if settings.candidate_rank > min(weight.shape):
            raise ValueError(
                f"candidate rank exceeds min(shape) for {name}: {tuple(weight.shape)}"
            )
        if weight.device.type != "cpu":
            raise ValueError("predictive pilot requires CPU checkpoints")
    return matrices


def _extract(model, dataset, indices: list[int]) -> tuple[dict, str | None]:
    try:
        return extract_gradients(
            model, _batch(dataset, indices), allow_nonfinite=True
        ), None
    except FloatingPointError as exc:
        # A nonfinite scalar loss prevents extraction for the entire minibatch.
        return {}, str(exc)


def _prepare_methods(name, triplet_id, shape, a, b, settings):
    selected, diagnostics = select_bases(
        a,
        b,
        settings.ranks,
        settings.candidate_rank,
        include_a_only=settings.include_a_only,
    )
    seeds = {}
    for rank, methods in selected.items():
        key = f"{settings.random_seed}:{triplet_id}:{name}:{rank}".encode()
        seed = int.from_bytes(sha256(key).digest()[:8], "big")
        seeds[rank] = seed
        generator = torch.Generator(device="cpu").manual_seed(seed)
        try:
            basis = draw_random_bases(shape[0], rank, settings.random_draws, generator)
        except RuntimeError:
            methods["random"] = BasisSelection(None, "random_qr_failed")
        else:
            methods["random"] = (
                BasisSelection(basis, "ok", rank)
                if torch.isfinite(basis).all()
                else BasisSelection(None, "nonfinite_random_basis")
            )
    return selected, diagnostics, seeds


def _measure(
    model, dataset, triplets, settings, step, *, evaluation_dataset=None
) -> list[dict]:
    """Measure fixed triplets with a separate C dataset for cross-split evaluation."""
    if evaluation_dataset is None:
        evaluation_dataset = dataset
    weights = _projections(model, settings)
    rows = []
    with torch.random.fork_rng(devices=[]):
        for triplet in triplets:
            triplet_id = triplet["triplet"]
            indices = {
                role: [e["index"] for e in triplet[f"batch_{role}"]] for role in ROLES
            }
            a, error_a = _extract(model, dataset, indices["a"])
            b, error_b = _extract(model, dataset, indices["b"])
            prepared = {
                name: _prepare_methods(
                    name, triplet_id, weight.shape, a.get(name), b.get(name), settings
                )
                for name, weight in weights.items()
            }

            # C is read only after every basis for the triplet has been selected.
            c, error_c = _extract(model, evaluation_dataset, indices["c"])
            for name, (selections, selection_diagnostics, seeds) in prepared.items():
                measured, gradient_diagnostics = evaluate_bases(
                    {"a": a.get(name), "b": b.get(name), "c": c.get(name)}, selections
                )
                gradient_diagnostics["a"]["numerical_rank"] = selection_diagnostics[
                    "a"
                ]["numerical_rank"]
                gradient_diagnostics["b"]["numerical_rank"] = selection_diagnostics[
                    "b"
                ]["numerical_rank"]
                for rank, methods in measured.items():
                    methods["random"].update(
                        seed=seeds[rank],
                        draws=settings.random_draws,
                        expected_score=rank / weights[name].size(0),
                    )
                    repro, energy, pooled = (
                        methods[m]["energy"]["c"]
                        for m in ("reproducibility", "energy_average", "energy_pooled")
                    )
                    rows.append(
                        {
                            "step": step,
                            "triplet": triplet_id,
                            "indices": indices,
                            "matrix": name,
                            "layer": int(name.split(".")[1]),
                            "projection": name.split(".")[-2],
                            "gradient_shape": list(weights[name].shape),
                            "rank": rank,
                            "gradients": gradient_diagnostics,
                            "extraction_errors": {
                                "a": error_a,
                                "b": error_b,
                                "c": error_c,
                            },
                            "selection": selection_diagnostics,
                            "methods": methods,
                            "paired_difference": repro - energy
                            if repro is not None and energy is not None
                            else None,
                            POOLED_DIFFERENCE: repro - pooled
                            if repro is not None and pooled is not None
                            else None,
                        }
                    )
    return rows


def analyze_checkpoints(
    experiment: ExperimentConfig,
    corpus: PreparedCorpus,
    plan: dict,
    settings: PredictiveSettings,
    paths: tuple[Path, Path],
    *,
    profile: bool = False,
) -> dict:
    """Use the fixed audited triplets at both saved states."""
    experiment = experiment.bind_corpus(corpus)
    if plan != _plan(corpus, settings):
        raise ValueError(
            "saved triplet plan does not match the corpus and sampling settings"
        )
    triplets = plan["triplets"][:2] if profile else plan["triplets"]
    checkpoints, rows = [], []
    for expected_step, path in zip(settings.checkpoint_steps, paths, strict=True):
        model, source = _load_model(experiment, path)
        if source["completed_step"] != expected_step:
            raise ValueError(
                f"{path} contains step {source['completed_step']}, expected {expected_step}"
            )
        checkpoints.append({**source, "checkpoint_sha256": sha256_file(path)})
        rows.extend(
            _measure(
                model,
                corpus.datasets[settings.split],
                triplets,
                settings,
                expected_step,
            )
        )
    return {
        "schema_version": 1,
        "label": LABEL,
        "profile": profile,
        "dataset_split": settings.split,
        "corpus_fingerprint": corpus.source.corpus_fingerprint,
        "settings": asdict(settings),
        "protocol": PROTOCOL,
        "runtime": analysis_runtime(),
        "checkpoints": checkpoints,
        "measurements": rows,
    }


def run_predictive_pilot(
    config_path: Path,
    corpus_dir: Path,
    checkpoint_dir: Path,
    output_dir: Path,
    *,
    profile: bool = False,
    sampling_plan_path: Path | None = None,
) -> dict:
    started = perf_counter()
    experiment, settings, experiment_path = load_config(config_path)
    if not isinstance(experiment.dataset, WikitextSource):
        raise TypeError("predictive pilot requires a pinned WikiText-2 corpus")
    paths = tuple(
        checkpoint_dir / f"step-{step:08d}.pt" for step in settings.checkpoint_steps
    )
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing saved checkpoints: {', '.join(missing)}")
    corpus = load_wikitext(
        corpus_dir, experiment.dataset, experiment.data.context_length
    )
    plan = _plan(corpus, settings)
    if sampling_plan_path is not None:
        saved_plan = json.loads(sampling_plan_path.read_text(encoding="utf-8"))
        if saved_plan != plan:
            raise ValueError(
                "saved triplet plan does not match the corpus and sampling settings"
            )
        plan = saved_plan

    output_dir.mkdir(parents=True, exist_ok=False)
    write_report(output_dir / "dataset_manifest.json", corpus.manifest)
    plan_path = output_dir / "sampling_plan.json"
    write_report(plan_path, plan)
    experiment_path_record = output_dir / "experiment.json"
    write_report(
        experiment_path_record,
        {
            "schema_version": 1,
            "label": LABEL,
            "profile": profile,
            "planned_triplet_count": len(plan["triplets"]),
            "measured_triplet_count": min(2, len(plan["triplets"]))
            if profile
            else len(plan["triplets"]),
            "experiment": asdict(experiment.bind_corpus(corpus)),
            "settings": asdict(settings),
            "protocol": PROTOCOL,
            "analysis_config_path": str(config_path),
            "analysis_config_sha256": sha256_file(config_path),
            "training_config_path": str(experiment_path),
            "training_config_sha256": sha256_file(experiment_path),
            "sampling_plan_sha256": sha256_file(plan_path),
            "source_sampling_plan": str(sampling_plan_path)
            if sampling_plan_path is not None
            else None,
        },
    )
    prepared = perf_counter()
    raw = analyze_checkpoints(
        experiment, corpus, plan, settings, paths, profile=profile
    )
    raw["experiment_sha256"] = sha256_file(experiment_path_record)
    raw["sampling_plan_sha256"] = sha256_file(plan_path)
    write_report(output_dir / "raw_measurements.json", raw)
    measured = perf_counter()

    summary = aggregate(raw)
    write_report(output_dir / "summary.json", summary)
    write_tables(output_dir, raw, summary)
    if not profile:
        from .predictive_plots import plot_results

        plot_results(raw, summary, output_dir / "plots")
    finished = perf_counter()
    return {
        "preparation_seconds": prepared - started,
        "measurement_and_raw_report_seconds": measured - prepared,
        "reporting_and_plots_seconds": finished - measured,
        "pilot_wall_seconds": finished - started,
    }
