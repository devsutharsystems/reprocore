# Task 014 · Fixed-subspace basis-orientation robustness

Paths marked **local-only** refer to the original experiment archive. The
public release excludes the original experiment data.

Task 013's exploratory mean reproducibility-minus-pooled validation loss difference of −0.004681 nats/token motivated this diagnostic. Task 014 holds each selected subspace fixed and changes only the basis coordinates. The three independently trained warm starts are the units of replication. Each calibration plan and orientation repeats measurements within a warm start.

## Measured results

All 36 projected arms completed, yielding 18 matched comparisons. Reproducibility had lower mean step-40 loss at each of the three orientations. Both rotations flipped the winner in plan B for seeds 180 and 184, from pooled energy to reproducibility. The mean absolute change in the matched difference was 0.007093 nats/token, with a seed-level sample SD of 0.000688. Eight of twelve absolute changes exceeded the magnitude of the historical two-schedule mean, and the largest was 0.013323.

| Initialization seed | Canonical Δ | Haar A Δ | Haar B Δ |
| --- | ---: | ---: | ---: |
| 180 | −0.007617 | −0.004743 | −0.010682 |
| 182 | −0.004481 | −0.013400 | −0.008284 |
| 184 | −0.007061 | −0.008814 | −0.004492 |
| Equal-seed mean | −0.006386 | −0.008986 | −0.007819 |
| Sample SD | 0.001674 | 0.004331 | 0.003121 |

Δ is reproducibility minus pooled energy, in nats/token. Each seed mean weights the two plans equally. The mean absolute within-method shift was 0.004130 for reproducibility (best −0.007371, worst +0.012500) and 0.005113 for pooled energy (best −0.009358, worst +0.010987). The mean direction held under both controls. The size of the difference and individual winners depended on coordinates. The diagnostic covers schedule 1 and two specified rotations. The contribution of coordinates to the full historical two-schedule difference remains unresolved.

The largest projector entry change was 4.938 × 10⁻⁸. The largest captured-energy fraction difference was 3.888 × 10⁻⁸, and the largest residual change relative to the full calibration gradient norm was 5.442 × 10⁻⁸. All arms used 219,840 bytes of allocated persistent state. Both methods in seed 180, plan A, Haar A replayed exactly from step 20 to step 40. An archive audit verified six prepared basis bundles, 36 final snapshots and two step-20 snapshots. The 12 canonical arms exactly matched the corresponding Task 013 schedule-1 validation trajectories.

| Phase | Wall time | Process CPU time | Peak RSS |
| --- | ---: | ---: | ---: |
| Freeze | 2.39 s | 1.13 s | 291.2 MiB |
| Prepare | 2.87 s | 1.65 s | 250.3 MiB |
| Two-update matched profile | 3.24 s | 3.44 s | 336.5 MiB |
| Full run and exports | 83.14 s | 88.71 s | 343.6 MiB |

Scientific report with all 36 final losses and five plots (local-only, `../results/task014_orientation_study/run/report.md`) · Archive audit (local-only, `../results/task014_orientation_study/archive_verification.json`) · Replay (local-only, `../results/task014_orientation_study/run/replay.json`) · Runtime (local-only, `../results/task014_orientation_study/run/runtime.json`)

## Frozen design

The frozen study crosses Task 008 step-80 checkpoints for initialization/shuffle seeds 180/181, 182/183 and 184/185 with Task 013 calibration plans A (seed 220) and B (seed 221), three basis orientations and two projected selection methods. The 36 arms use the exact archived schedule 1 (seed 230) and train sequentially from the matching model tensors with fresh optimizer state. Both methods select bases from the same pair of train-only FP32 gradients. The twelve selected matrices are Q, K, V, attention output, MLP up and MLP down weights in each of the two blocks. Candidate rank is 8 and fixed rank is 4.

Each continuation uses 40 updates, batch size 8, context length 64, CPU FP32, learning rate 0.003, weight decay 0.01, betas (0.9, 0.999), epsilon 1e-8, global gradient clipping 1.0 and tail scale 1.0. Token-weighted validation covers all 119,040 targets in the prepared official WikiText-2 validation partition at steps 0, 10, 20, 30 and 40. The endpoint is step 40. The verified corpus was built from cached train and validation shards at revision `b08601e04326c79dfdd32d625aee71d232d685c3`. Its train/validation fingerprint is `446db407a0e1b2d958611845b782750f08a5f4e7453177ec0b28b8856f45e675`.

The freeze pins the full Task 008 and Task 013 provenance. It verifies and copies the archived plans byte-for-byte and records the realized grid, Task 008 model and training-manifest hashes, corpus fingerprint and local execution environment. The canonical and rotated FP32 basis tensors and their hashes are sealed in a separate preparation manifest before the first profile update.

| Frozen input | SHA-256 |
| --- | --- |
| Task 014 protocol | `32235d178edcfb833c7ef3f47084d1aaae8a5b3fdbb5f371f29cf6a83bfd7434` |
| Task 014 prepared bases manifest | `416efaeca8bf30a7e81d4dedc45cc921697b45bec824934f66d5e8c111de194f` |
| Task 013 protocol | `6331b29dbfb5f0c022556abdedd7cddb3d3ea9f5b97ff19e95666ce8919b2fdd` |
| Calibration A | `7330199e46086ee106793ffb8e67ce7611940184c4a0c3a4dac05f38c95e9c71` |
| Calibration B | `91daddd4de732a2436826651aec19ad7be8b02f303d32e4090eabd2977254b3f` |
| Schedule 1 | `21dd4578ae178a90e2254b90232ec9ddb86c6e8c81eb3bc0b1f191425a6bb156` |

Frozen protocol (local-only, `../results/task014_orientation_study/protocol.json`) · Checkpoint verification (local-only, `../results/task014_orientation_study/checkpoint_verification.json`) · Dataset manifest (local-only, `../results/task014_orientation_study/dataset_manifest.json`) · Prepared basis manifest (local-only, `../results/task014_orientation_study/prepare/manifest.json`)

## Coordinates and controls

Canonical arms use the original selected basis. For Haar A and B, the seed (240 or 241) and full parameter name determine a local CPU RNG seed via SHA-256. The runner draws a square standard Gaussian matrix in FP64, applies reduced QR, and multiplies each Q column by the sign of the corresponding R diagonal entry. This convention makes the diagonal positive and the factorization unique almost surely. Orthogonal invariance of the Gaussian then gives Haar measure on the full orthogonal group, with both determinant signs. Each parameter's Q is shared by both selection methods and across checkpoints and calibration plans. The rotated basis is computed in FP64 and stored in FP32.

For orthogonal Q, `(UQ)(UQ).T = U U.T` and `(UQ).T G = Q.T (U.T G)`. The projector, captured energy and residual are preserved within floating-point tolerance. Coordinatewise second moments can change under a general Q. Signed permutations instead permute the second moments and transform the first moments by the corresponding signed permutation, which is undone by the map back to the full space. The synthetic tests verify both cases without modifying the optimizer or checkpoint format.

Rotation matrices, local keys and hashes (local-only, `../results/task014_orientation_study/rotations.json`)

## Commands

Run these commands from the repository root with the cached inputs present.

```zsh
source .venv/bin/activate
export PYTHONPATH="$PWD"
python scripts/run_orientation_study.py freeze
python scripts/run_orientation_study.py prepare
python scripts/run_orientation_study.py profile
python scripts/run_orientation_study.py run
PYTHONPATH="$PWD" python -m pytest -q
python -m ruff check .
python -m ruff format --check .
git diff --check
git status --short
```

The sandboxed suite reported 318 passed and one skip in 38.03 s. The skip was the existing one-worker sampler checkpoint case, which requires PyTorch's shared-memory helper. The targeted out-of-sandbox retry passed in 7.62 s, verifying all 305 existing and 14 new cases across the two invocations. Ruff lint and format checks and Git's whitespace check passed.

```zsh
PYTHONPATH="$PWD" .venv/bin/python -m pytest -q -rs 'tests/test_checkpoint.py::test_sampler_restores_across_epochs_without_advancing_model_rng[1]'
```

Each invocation creates new artifacts in its designated phase directory. A new execution can use `--output-dir` pointing to an unused location. The ignored measurement directory preserves the full trajectories, explicit arm statuses, final snapshots, matched comparisons, shifts, replay and memory records, and five measured plots.

Summary JSON (local-only, `../results/task014_orientation_study/run/summary.json`) · CSV endpoints (local-only, `../results/task014_orientation_study/run/arms.csv`)
