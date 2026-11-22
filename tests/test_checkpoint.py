"""Checkpoint integrity and exact CPU continuation for the AdamW experiment."""

import json
import random
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from reprocore.data import DataConfig, create_dataloaders
from reprocore.data.sampling import ResumableBatches
from reprocore.models.transformer import Transformer, TransformerConfig
from reprocore.training import experiment
from reprocore.training.checkpoint import (
    FORMAT_VERSION,
    Checkpoint,
    capture_rng,
    load_checkpoint,
    restore_rng,
    restore_training_state,
    save_checkpoint,
)
from reprocore.training.config import DatasetSource, ExperimentConfig, TrainingConfig
from reprocore.training.experiment import run_experiment

CPU = torch.device("cpu")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def preserve_rng() -> Iterator[None]:
    state = capture_rng(CPU)
    try:
        yield
    finally:
        restore_rng(state, CPU)


@pytest.fixture
def config() -> ExperimentConfig:
    return ExperimentConfig(
        model=TransformerConfig(
            vocab_size=257,
            context_length=4,
            n_layers=1,
            d_model=8,
            n_heads=2,
            mlp_ratio=2,
            dropout=0.25,
        ),
        data=DataConfig(context_length=4, batch_size=3, validation_ratio=0.25, seed=9),
        training=TrainingConfig(
            max_steps=10,
            eval_interval=3,
            log_interval=5,
            seed=26,
            device="cpu",
            checkpoint_interval=3,
            save_final_checkpoint=True,
        ),
        dataset=DatasetSource(
            source="synthetic",
            documents=(
                "abcdefghijklmn",
                "opqrstuvwxyzAB",
                "CDEFGHIJKLMNOP",
                "QRSTUVWXYZ0123",
            ),
        ),
        tokenizer="byte",
    )


def _checkpoint(run_dir: Path, step: int) -> Path:
    return run_dir / "checkpoints" / f"step-{step:08d}.pt"


def _resume(
    config: ExperimentConfig, path: Path, **changes: object
) -> ExperimentConfig:
    return replace(
        config, training=replace(config.training, resume_checkpoint=path, **changes)
    )


@pytest.fixture
def paused_run(config: ExperimentConfig, tmp_path: Path) -> tuple[Path, Path]:
    run_dir = tmp_path / "paused"
    run_experiment(config, run_dir, stop_after=2)
    return run_dir, _checkpoint(run_dir, 2)


def assert_exact(actual: object, expected: object) -> None:
    """Check full structure, tensor dtypes and devices, and exact tensor values."""
    assert type(actual) is type(expected)
    if isinstance(actual, torch.Tensor):
        assert actual.dtype == expected.dtype
        assert actual.device == expected.device
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key, value in actual.items():
            assert_exact(value, expected[key])
    elif isinstance(actual, (list, tuple)):
        for value, reference in zip(actual, expected, strict=True):
            assert_exact(value, reference)
    else:
        assert actual == expected


def _metrics(run_dir: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_bytes().splitlines()
    ]


def test_model_and_optimizer_round_trip(
    config: ExperimentConfig, paused_run: tuple[Path, Path], tmp_path: Path
) -> None:
    saved = load_checkpoint(paused_run[1])
    copy_path = tmp_path / "copy.pt"
    save_checkpoint(copy_path, saved)
    reconstructed = load_checkpoint(copy_path)

    model = Transformer(config.model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.training.learning_rate)
    restore_training_state(reconstructed, model, optimizer)
    assert_exact(model.state_dict(), saved.model_state)
    assert_exact(optimizer.state_dict(), saved.optimizer_state)
    assert optimizer.state
    for state in optimizer.state.values():
        assert state["step"].item() == saved.completed_step == 2
        assert state["exp_avg"].count_nonzero().item() > 0
        assert state["exp_avg_sq"].count_nonzero().item() > 0


def test_checkpoint_save_never_replaces_existing_file(
    paused_run: tuple[Path, Path],
) -> None:
    path = paused_run[1]
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        save_checkpoint(path, load_checkpoint(path))
    assert path.read_bytes() == original
    assert list(path.parent.iterdir()) == [path]


def test_checkpoint_format_version(tmp_path: Path) -> None:
    path = tmp_path / "future.pt"
    torch.save({"format_version": FORMAT_VERSION + 1}, path)
    with pytest.raises(ValueError, match="unsupported checkpoint format version"):
        load_checkpoint(path)


def test_missing_checkpoint(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="missing.pt"):
        load_checkpoint(tmp_path / "missing.pt")


def test_invalid_checkpoint_payload(tmp_path: Path) -> None:
    path = tmp_path / "invalid.pt"
    path.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="invalid checkpoint"):
        load_checkpoint(path)
    torch.save({"format_version": FORMAT_VERSION}, path)
    with pytest.raises(ValueError, match="invalid checkpoint"):
        load_checkpoint(path)


def test_checkpoint_rejects_pickled_numpy_objects(tmp_path: Path) -> None:
    path = tmp_path / "objects.pt"
    torch.save({"format_version": FORMAT_VERSION, "object": np.arange(4)}, path)
    with pytest.raises(ValueError, match="invalid checkpoint"):
        load_checkpoint(path)


def test_rng_round_trip(paused_run: tuple[Path, Path], tmp_path: Path) -> None:
    random.seed(13)
    np.random.seed(13)
    torch.manual_seed(13)
    random.gauss(0, 1)
    np.random.standard_normal()
    path = tmp_path / "rng.pt"
    save_checkpoint(
        path, replace(load_checkpoint(paused_run[1]), rng_state=capture_rng(CPU))
    )

    def sample() -> tuple:
        return (
            random.random(),
            random.gauss(0, 1),
            np.random.random(),
            np.random.standard_normal(),
            torch.rand(6),
        )

    expected = sample()
    sample()
    restore_rng(load_checkpoint(path).rng_state, CPU)
    assert_exact(sample(), expected)


@pytest.mark.parametrize("workers", [0, 1])
def test_sampler_restores_across_epochs_without_advancing_model_rng(
    config: ExperimentConfig, workers: int
) -> None:
    def loader() -> ResumableBatches:
        train, _ = create_dataloaders(
            config.dataset.documents, replace(config.data, num_workers=workers)
        )
        return ResumableBatches(train)

    batches = loader()
    try:
        assert [len(inputs) for inputs, _ in batches] == [3, 3, 3, 2]
    except RuntimeError as exc:
        if (
            workers
            and "torch_shm_manager" in str(exc)
            and "Operation not permitted" in str(exc)
        ):
            pytest.skip("sandbox restricts PyTorch's worker shared-memory helper")
        raise
    iterator = iter(batches)
    next(iterator)
    state = batches.state_dict()
    assert (state["epoch"], state["batches_consumed"]) == (1, 1)
    expected = list(iterator) + list(batches)

    global_rng = torch.get_rng_state()
    restored = loader()
    restored.load_state_dict(state, completed_step=5)
    assert_exact(restored.state_dict(), state)
    assert_exact(list(restored) + list(restored), expected)
    assert_exact(torch.get_rng_state(), global_rng)


@pytest.mark.parametrize("stop", [2, 4], ids=["mid_epoch", "epoch_boundary"])
@pytest.mark.parametrize("dropout", [0.0, 0.25])
def test_interruption_matches_uninterrupted_training(
    config: ExperimentConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stop: int,
    dropout: float,
) -> None:
    config = replace(config, model=replace(config.model, dropout=dropout))
    batches = []

    def observed_model(settings: TransformerConfig) -> Transformer:
        model = Transformer(settings)

        def record_batch(module: Transformer, args: tuple) -> None:
            if module.training:
                batches.append(tuple(tensor.clone() for tensor in args))

        model.register_forward_pre_hook(record_batch)
        return model

    monkeypatch.setattr(experiment, "Transformer", observed_model)
    reference_dir = tmp_path / "reference"
    reference_logs = []
    run_experiment(
        config, reference_dir, on_progress=lambda row: reference_logs.append(row.step)
    )
    reference_batches = batches.copy()
    batches.clear()

    resumed_dir = tmp_path / "resumed"
    resumed_logs = []

    def log_step(row) -> None:
        resumed_logs.append(row.step)

    first = run_experiment(config, resumed_dir, on_progress=log_step, stop_after=stop)
    metadata_before = (resumed_dir / "metadata.json").read_bytes()
    first_metrics = (resumed_dir / "metrics.jsonl").read_bytes()
    checkpoint_path = _checkpoint(resumed_dir, stop)
    paused = load_checkpoint(checkpoint_path)
    assert paused.completed_step == paused.sampler_state["batches_consumed"] == stop
    second = run_experiment(
        _resume(config, checkpoint_path), resumed_dir, on_progress=log_step
    )

    assert [row.step for row in first] == list(range(1, stop + 1))
    assert [row.step for row in second] == list(range(stop + 1, 11))
    assert [row.step for row in first + second if row.validation_loss is not None] == [
        3,
        6,
        9,
        10,
    ]
    assert resumed_logs == reference_logs == [1, 3, 5, 6, 9, 10]
    assert (resumed_dir / "metadata.json").read_bytes() == metadata_before
    assert (resumed_dir / "metrics.jsonl").read_bytes().startswith(first_metrics)
    rows = _metrics(resumed_dir)
    assert [row["step"] for row in rows] == list(range(1, 11))
    assert rows[stop]["elapsed_seconds"] == (
        rows[stop - 1]["elapsed_seconds"] + rows[stop]["session_elapsed_seconds"]
    )
    assert rows[-1]["elapsed_seconds"] > rows[stop - 1]["elapsed_seconds"]
    for actual, expected in zip(rows, _metrics(reference_dir), strict=True):
        for key in actual.keys() - {"elapsed_seconds", "session_elapsed_seconds"}:
            assert actual[key] == expected[key], (actual["step"], key)

    assert [len(inputs) for inputs, _ in batches] == [3, 3, 3, 2, 3, 3, 3, 2, 3, 3]
    assert_exact(batches, reference_batches)
    actual = load_checkpoint(_checkpoint(resumed_dir, 10))
    expected = load_checkpoint(_checkpoint(reference_dir, 10))
    assert actual.completed_step == expected.completed_step == 10
    assert_exact(actual.model_state, expected.model_state)
    assert_exact(actual.optimizer_state, expected.optimizer_state)
    assert_exact(actual.rng_state, expected.rng_state)
    assert_exact(actual.sampler_state, expected.sampler_state)
    assert_exact(actual.validation_rng, expected.validation_rng)
    assert {
        state["step"].item() for state in actual.optimizer_state["state"].values()
    } == {10}


@pytest.mark.parametrize(
    ("section", "field", "value", "message"),
    [
        ("model", "n_layers", 2, "model configuration"),
        ("model", "dropout", 0.0, "model configuration"),
        ("data", "batch_size", 2, "data configuration"),
        ("data", "seed", 6, "data configuration"),
        ("dataset", "documents", ("abcdefgh", "ijklmnop"), "dataset configuration"),
        ("training", "learning_rate", 0.01, "training.learning_rate"),
        ("training", "eval_interval", 2, "training.eval_interval"),
        ("training", "max_steps", 2, "max_steps must exceed"),
    ],
)
def test_rejects_incompatible_resume_config(
    config: ExperimentConfig,
    paused_run: tuple[Path, Path],
    section: str,
    field: str,
    value: object,
    message: str,
) -> None:
    run_dir, path = paused_run
    settings = _resume(config, path)
    changed = replace(
        settings, **{section: replace(getattr(settings, section), **{field: value})}
    )
    with pytest.raises(ValueError, match=message):
        run_experiment(changed, run_dir)
    assert len(_metrics(run_dir)) == 2


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("checkpoint_interval", 0, ValueError),
        ("checkpoint_interval", True, TypeError),
        ("checkpoint_dir", "", ValueError),
        ("resume_checkpoint", 3, TypeError),
        ("save_final_checkpoint", "false", TypeError),
    ],
)
def test_checkpoint_config_validation(
    field: str, value: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match=field):
        TrainingConfig(**{field: value})


def test_saves_at_periodic_and_final_steps(
    config: ExperimentConfig, tmp_path: Path
) -> None:
    config = replace(
        config, training=replace(config.training, checkpoint_dir="snapshots")
    )
    run_experiment(config, tmp_path)
    paths = sorted((tmp_path / "snapshots").glob("*.pt"))
    assert [path.name for path in paths] == [
        f"step-{step:08d}.pt" for step in (3, 6, 9, 10)
    ]
    assert [load_checkpoint(path).completed_step for path in paths] == [3, 6, 9, 10]


def test_resume_rejects_metrics_logged_after_latest_checkpoint(
    config: ExperimentConfig, tmp_path: Path
) -> None:
    config = replace(config, training=replace(config.training, checkpoint_interval=2))

    def interrupt_on_third_step(row) -> None:
        if row.step == 3:
            raise InterruptedError("interrupted after logging")

    with pytest.raises(InterruptedError, match="after logging"):
        run_experiment(config, tmp_path, on_progress=interrupt_on_third_step)
    assert [row["step"] for row in _metrics(tmp_path)] == [1, 2, 3]
    with pytest.raises(ValueError, match="ahead of checkpoint step 2"):
        run_experiment(_resume(config, _checkpoint(tmp_path, 2)), tmp_path)
    assert [row["step"] for row in _metrics(tmp_path)] == [1, 2, 3]


@pytest.mark.parametrize(
    ("change", "message"),
    [("missing", "behind"), ("duplicate", "consecutive"), ("edited", "does not match")],
)
def test_resume_rejects_inconsistent_history(
    config: ExperimentConfig, paused_run: tuple[Path, Path], change: str, message: str
) -> None:
    run_dir, checkpoint = paused_run
    path = run_dir / "metrics.jsonl"
    first, second = path.read_bytes().splitlines(keepends=True)
    revised = {
        "missing": first,
        "duplicate": first + first,
        "edited": first
        + (json.dumps(json.loads(second) | {"train_loss": 42}) + "\n").encode(),
    }[change]
    path.write_bytes(revised)
    with pytest.raises(ValueError, match=message):
        run_experiment(_resume(config, checkpoint), run_dir)
    assert path.read_bytes() == revised


def test_resume_requires_matching_metadata(
    config: ExperimentConfig, paused_run: tuple[Path, Path]
) -> None:
    run_dir, checkpoint = paused_run
    with (run_dir / "metadata.json").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="run metadata does not match"):
        run_experiment(_resume(config, checkpoint), run_dir)


def test_invalid_sampler_cursor_is_rejected(
    config: ExperimentConfig, paused_run: tuple[Path, Path], tmp_path: Path
) -> None:
    run_dir, path = paused_run
    checkpoint = load_checkpoint(path)
    invalid = tmp_path / "invalid_cursor.pt"
    save_checkpoint(
        invalid,
        replace(
            checkpoint, sampler_state=checkpoint.sampler_state | {"batches_consumed": 0}
        ),
    )
    with pytest.raises(ValueError, match="batch position does not match"):
        run_experiment(_resume(config, invalid), run_dir)


def test_invalid_optimizer_step_is_rejected(
    config: ExperimentConfig, paused_run: tuple[Path, Path], tmp_path: Path
) -> None:
    run_dir, path = paused_run
    checkpoint = load_checkpoint(path)
    state = next(iter(checkpoint.optimizer_state["state"].values()))
    state["step"] = torch.tensor(1.0)
    invalid = tmp_path / "invalid_step.pt"
    save_checkpoint(invalid, checkpoint)
    with pytest.raises(ValueError, match="AdamW step differs from the completed step"):
        run_experiment(_resume(config, invalid), run_dir)
    assert len(_metrics(run_dir)) == 2


def test_resume_rejects_extending_off_interval_final_validation(
    config: ExperimentConfig, tmp_path: Path
) -> None:
    config = replace(config, training=replace(config.training, max_steps=2))
    run_experiment(config, tmp_path)
    with pytest.raises(ValueError, match="off-interval final validation"):
        run_experiment(_resume(config, _checkpoint(tmp_path, 2), max_steps=4), tmp_path)


def test_resume_extends_a_completed_run_with_aligned_validation(
    config: ExperimentConfig, tmp_path: Path
) -> None:
    config = replace(config, training=replace(config.training, max_steps=3))
    run_experiment(config, tmp_path)
    history = run_experiment(
        _resume(config, _checkpoint(tmp_path, 3), max_steps=5), tmp_path
    )
    assert [row.step for row in history] == [4, 5]
    assert [
        row["step"] for row in _metrics(tmp_path) if row["validation_loss"] is not None
    ] == [3, 5]


def test_cli_pauses_and_resumes_with_max_steps_override(
    config: ExperimentConfig, tmp_path: Path
) -> None:
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(yaml.safe_dump(asdict(config)), encoding="utf-8")
    run_dir = tmp_path / "cli"
    command = [
        sys.executable,
        "scripts/train.py",
        "--config",
        str(config_path),
        "--output-dir",
        str(run_dir),
    ]

    def run(*arguments: str) -> str:
        result = subprocess.run(
            [*command, *arguments],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout

    first = run("--stop-after", "4")
    path = _checkpoint(run_dir, 4)
    assert isinstance(load_checkpoint(path), Checkpoint)
    assert "step    3" in first
    assert "step    4" not in first
    second = run("--resume", str(path), "--max-steps", "7")
    assert "step    1" not in second
    assert "step    7" in second
    rows = _metrics(run_dir)
    assert [row["step"] for row in rows] == list(range(1, 8))
    assert [row["step"] for row in rows if row["validation_loss"] is not None] == [
        3,
        6,
        7,
    ]
    assert load_checkpoint(_checkpoint(run_dir, 7)).completed_step == 7
