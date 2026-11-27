"""No-download Task 024 fixture and independent checkpoint-replay process."""

import argparse
import json
import random
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from reprocore.analysis.gradients import projection_weights
from reprocore.data.wikitext import sha256_file
from reprocore.models.transformer import Transformer, TransformerConfig
from reprocore.optim.checkpoint import CPU, model_hashes
from reprocore.optim.dynamic_allocation import (
    MatrixSpec,
    account_state,
    partition_trainable_parameters,
)
from reprocore.optim.dynamic_checkpoint import RunSpec, record_sha256
from reprocore.optim.dynamic_runner import (
    DynamicRunner,
    FrozenBatches,
    TrainingSelector,
    fit_initial_bases,
)
from reprocore.training.config import TrainingConfig
from reprocore.training.trainer import evaluate

CONFIG = TransformerConfig(
    vocab_size=31,
    context_length=6,
    n_layers=1,
    d_model=8,
    n_heads=2,
    mlp_ratio=2,
    dropout=0.2,
)
CUTS = (0, 19, 20, 21, 39, 40, 41, 60, 80)


class FixtureTransformer(Transformer):
    """Include mutable buffers and a marked, zero-gradient calibration batch."""

    def __init__(self, config=CONFIG):
        super().__init__(config)
        self.register_buffer("training_forwards", torch.zeros((), dtype=torch.int64))
        self.register_buffer(
            "calibration_probe", torch.zeros((), dtype=torch.int64), persistent=False
        )

    def forward(self, input_ids, targets=None):
        logits, loss = super().forward(input_ids, targets)
        if self.training:
            self.training_forwards.add_(1)
        elif input_ids[0, 0].item() == self.config.vocab_size - 1:
            self.calibration_probe.add_(1)
            loss = loss * 0
        return logits, loss


def fixture_evaluate(model, batches, generator, step):
    loader = torch.utils.data.DataLoader(
        batches, batch_size=None, shuffle=False, generator=generator
    )
    return evaluate(model, loader, CPU)


def fixture_selector(model, optimizer, step, triplet, timings):
    method = "refit" if step == 40 else "pooled"
    return TrainingSelector(method=method, candidate_rank=4)(
        model, optimizer, step, triplet, timings
    )


def setup(seeds, *, interop_threads=None):
    torch.set_num_threads(2)
    if interop_threads is not None:
        torch.set_num_interop_threads(interop_threads)
    torch.use_deterministic_algorithms(True)
    random.seed(seeds)
    np.random.seed(seeds)
    torch.manual_seed(seeds)


def fixture():
    generator = torch.Generator(device=CPU).manual_seed(7612)

    def batch():
        tokens = torch.randint(
            CONFIG.vocab_size - 1, (3, CONFIG.context_length + 1), generator=generator
        )
        return tokens[:, :-1], tokens[:, 1:]

    refresh = (20, 40, 60)
    evaluation = (0, 20, 40, 60, 80)
    training = tuple(batch() for _ in range(80))
    calibration = {step: tuple(batch() for _ in range(3)) for step in (0, *refresh)}
    # Keep A/B valid. The marked C batch yields a true zero gradient through
    # the model, exercising the frozen exact-live-basis fallback.
    calibration[60][2][0][0, 0] = CONFIG.vocab_size - 1
    inputs = FrozenBatches(training, calibration, (batch(), batch()))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(451)
        model = FixtureTransformer()
    ranks = dict.fromkeys(projection_weights(model), 2)
    selected, common = partition_trainable_parameters(model, ranks)
    matrices = tuple(MatrixSpec(name, *p.shape, 1, 3) for name, p in selected.items())
    budget = account_state(
        matrices,
        ranks,
        common_elements={name: p.numel() for name, p in common.items()},
    ).reserved_bytes
    root = Path(__file__).resolve().parents[1]
    files = [
        "tests/dynamic_fixture.py",
        "reprocore/optim/dynamic_allocation.py",
        "reprocore/optim/dynamic_subspace.py",
        "reprocore/optim/dynamic_candidates.py",
        "reprocore/optim/dynamic_checkpoint.py",
        "reprocore/optim/dynamic_runner.py",
        "reprocore/optim/fixed_subspace.py",
        "reprocore/models/transformer.py",
        "reprocore/analysis/gradients.py",
        "reprocore/analysis/predictive.py",
        "reprocore/analysis/subspace.py",
        "reprocore/training/trainer.py",
        "reprocore/training/checkpoint.py",
    ]
    protocol = {
        "refresh": refresh,
        "evaluation": evaluation,
        "rank_bounds": (1, 3),
        "initial_rank": 2,
        "candidate_rank": 4,
        "selectors": ["pooled", "refit", "pooled"],
        "max_steps": 80,
        "startup": "reproducibility",
        "fixture": "marked_zero_c_v1",
    }
    spec = RunSpec(
        TrainingConfig(max_steps=80, device="cpu"),
        matrices,
        budget,
        1.0,
        {
            "run_id": "task024/synthetic/dropout",
            "protocol_sha256": record_sha256(protocol),
            "code_sha256": record_sha256(
                {name: sha256_file(root / name) for name in files}
            ),
            "input_sha256": {
                **inputs.hashes,
                "warm_model": record_sha256(model_hashes(model)),
            },
            "streams": {
                "input_seed": 7612,
                "initialization_seed": 451,
                "validation_seed": 519,
                "train_seed": 998,
            },
        },
        refresh_steps=refresh,
        evaluation_steps=evaluation,
        validation_generator=True,
    )
    return model, ranks, spec, inputs


def fresh_runner():
    model, ranks, spec, inputs = fixture()
    initial = fit_initial_bases(model, spec, inputs, ranks, candidate_rank=4)
    return DynamicRunner.start(
        spec,
        inputs,
        model,
        initial.bases,
        validation_generator=torch.Generator(device=CPU).manual_seed(519),
        selector=fixture_selector,
        evaluation=fixture_evaluate,
    )


def resume_runner(manifest):
    _, _, spec, inputs = fixture()
    return DynamicRunner.resume(
        manifest,
        spec,
        inputs,
        FixtureTransformer,
        selector=fixture_selector,
        evaluation=fixture_evaluate,
    )


def assert_exact(actual, expected):
    """Compare scalar types and logical tensor bytes, including signed zero."""
    assert type(actual) is type(expected)
    if isinstance(actual, torch.Tensor):
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        assert actual.device == expected.device
        assert torch.equal(
            actual.contiguous().reshape(-1).view(torch.uint8),
            expected.contiguous().reshape(-1).view(torch.uint8),
        )
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_exact(actual[key], expected[key])
    elif isinstance(actual, (list, tuple)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            assert_exact(left, right)
    else:
        assert actual == expected


def checkpoint_payload(manifest):
    return torch.load(manifest.with_suffix(".pt"), map_location=CPU, weights_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay-from", type=Path)
    parser.add_argument("--interop-threads", type=int, default=1)
    args = parser.parse_args()
    started = perf_counter()
    setup(998, interop_threads=args.interop_threads)
    if args.replay_from is None:
        runner = fresh_runner()
        final = runner.advance(directory=args.output, checkpoint_at=CUTS)[80]
        history = runner.optimizer.refresh_history
        print(
            json.dumps(
                {
                    "endpoint": str(final),
                    "budget": runner.optimizer.budget_bytes,
                    "live_bytes": runner.optimizer.memory()["live_bytes"],
                    "refresh": [
                        {
                            "step": e["step"],
                            "ranks": {
                                name: row["new_rank"]
                                for name, row in e["matrices"].items()
                            },
                            "resets": sum(
                                row["action"] == "reset"
                                for row in e["matrices"].values()
                            ),
                            "staged_selected_bytes": e[
                                "additional_staged_selected_bytes"
                            ],
                        }
                        for e in history
                    ],
                    "runtime_seconds": perf_counter() - started,
                    "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    * (1 if sys.platform == "darwin" else 1024),
                }
            )
        )
    else:
        reference = checkpoint_payload(args.replay_from / "step-00000080.json")
        for step in CUTS:
            manifest = args.replay_from / f"step-{step:08d}.json"
            runner = resume_runner(manifest)
            endpoint = runner.advance(
                directory=args.output / str(step), checkpoint_at=(80,)
            )[80]
            assert_exact(checkpoint_payload(endpoint), reference)
        print(
            json.dumps(
                {
                    "exact_replay_steps": CUTS,
                    "runtime_seconds": perf_counter() - started,
                }
            )
        )


if __name__ == "__main__":
    main()
