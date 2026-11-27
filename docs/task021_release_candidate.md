# Task 021 · Research-engineering v1 release candidate

**Technical decision.** ReproCore is ready for local review as a CPU
research-engineering v1 release candidate. The distribution metadata is
`reprocore 0.1.0`. Project terms, redistribution scope, version and publication
require owner approval. The owner checklist covers GitHub and package-index
publication as independent decisions. [Owner approval checklist](attribution.md#owner-decisions-before-publication)

## Baseline and scope

The checkout started clean on `main` at `c1396b127817463aa34d8ee51c9cb65d64e9364f`.
Read-only queries found no configured Git remotes and no tags. Verification
used macOS 27.2.1 arm64, Apple M2 with 8 GB unified memory, Python 3.12.16 and
PyTorch 2.15.0. NumPy 2.5.5 and PyYAML 6.0.4 were used in both the development
and installed-wheel environments. Build tooling was setuptools 84.2.1 and
pip 26.3. Task 020 records establish the earlier installation and baseline
comparison. The candidate results below are new Task 021 checks unless
explicitly marked otherwise. [Task 020 audit](task020_release_audit.md)

## Status gates

| # | Gate | Status | Evidence and scope |
| --- | --- | --- | --- |
| 1 | Scientific claim accuracy | PASS | Recomputed signed Task 018 deltas and storage percentages, and reviewed the earlier gradient geometry, prediction and FP32 findings. See [research summary](research_summary.md). |
| 2 | README presentation | PASS | Explains the research question, implemented methods, measured tradeoffs, CPU smoke and evidence limits. Earlier workflows are linked from the [README](../README.md). |
| 3 | Public research evidence | PASS | Verified seven export hashes and independently recomputed 108 paired differences and 18 endpoint/comparator summaries from the 48 unique runs. [Evidence index](evidence/README.md) |
| 4 | Figure provenance | PASS | Visually reviewed five figures, checked source and PNG SHA-256 values and reproduced all five PNGs byte for byte with the local renderer. [Source manifest](figures/task019_figure_sources.json) |
| 5 | Python package metadata | PASS | Source, wheel and installed metadata agree on `0.1.0`, Python bounds, three runtime dependencies and `dev`/`pilot` extras. License metadata is pending. [Metadata source](../pyproject.toml) |
| 6 | Wheel build | PASS | Built with PEP 517 isolation from the inspected local source distribution using cached setuptools. |
| 7 | Installed-package import | PASS | A clean virtual environment installed the wheel and runtime dependencies offline. `pip check`, isolated imports and the documented optimizer API example passed outside the checkout. |
| 8 | Synthetic CPU smoke | PASS | Source and installed commands exited 0 with one update and 52 state bytes. Two installed runs agreed. An injected assertion failure in the smoke exited nonzero. |
| 9 | Unit tests | PASS | Full configured suite returned 376 passed and one managed-sandbox skip. The skipped shared-memory checkpoint case passed separately with shared-memory access. All 377 existing cases were exercised. |
| 10 | Lint and formatting | PASS | Ruff lint, Ruff formatting and `git diff --check` passed. |
| 11 | Documentation links | PASS | Checked 193 relative file and heading links, 17 upstream link occurrences and 57 source CLI references. The 150 historical local archive links require local files. |
| 12 | Repository hygiene | PASS | Scanned tracked and proposed files, artifact contents, and reachable history path names and sizes. No credential patterns or personal absolute paths were found in the candidate content. |
| 13 | Attribution | PASS | Dataset origin, pinned revision, citation and separate dependency notices are recorded. This gate covers the accuracy of the documentation. [Attribution](attribution.md) |
| 14 | Project license | OWNER_APPROVAL_REQUIRED | No approved project license found in the repository. Record terms, scope, contributor permissions and notices before publication. |
| 15 | Dataset redistribution rights | OWNER_APPROVAL_REQUIRED | The pinned upstream card gives conflicting license information. Approve exclusion or obtain a rights review and explicit scope for redistribution. |
| 16 | Historical checkpoint availability | NOT_VERIFIED | The required Task 018 snapshots and warm starts verified in the local checkout. Availability to independent reviewers remains unverified. The candidate includes no checkpoints. |
| 17 | Platform support limitations | PASS | Verification covers one macOS arm64 CPU environment. Other Python versions, dependency lower bounds, OS and accelerator combinations remain unverified. [Compatibility](installation.md#dependencies) |
| 18 | Release notes | PASS | Draft records components, results, commands and release decisions. [Draft release notes](RELEASE_NOTES_DRAFT.md) |
| 19 | Version approval | OWNER_APPROVAL_REQUIRED | Current package metadata is `0.1.0`. Approve the release version, name and any date. |
| 20 | GitHub publication approval | OWNER_APPROVAL_REQUIRED | Choose visibility and destination and decide whether to authorize an official release and tag. |
| 21 | Package-index publication approval | OWNER_APPROVAL_REQUIRED | Decide separately whether to publish and specify the index and approved artifacts. |
| 22 | Local-only research archive disclosure | PASS | The reproducibility guide distinguishes source, public exports and the locked local prerequisites for experiment reruns. [Reproducibility levels](reproducibility.md) |
| 23 | No unintended binary artifacts | PASS | The five Task 019 PNGs are the candidate's only binary source files. The wheel contains Python modules and distribution metadata. The source distribution includes the five figures. |
| 24 | Final release artifact integrity | PASS | Inspected both archives against the candidate inventory, checked wheel records and verified local artifact checksums. A repeat build matched both artifacts byte for byte under the same tooling. |

## Evidence and historical integrity

For the three reused Task 018 warm-start initializations, step-80 loss
(reproducibility minus comparator) was **−0.003224 nats/token** against pooled
energy, **−0.005706** against the two-draw random mean and **+0.063951** against
restarted full AdamW. Negative deltas indicate lower reproducibility loss.
Full AdamW finished lower in all six blocks. Each seed contributes equally
after averaging its two plans. The shared controls and small cohort limit the
selector results to exploratory evidence. The **209,088** versus **701,072**
bytes measure persistent optimizer tensors including bases, a **70.18%**
reduction for the projected layout. Recorded CPU update compute favored full
AdamW, pooled energy and the two-draw random mean over reproducibility
selection. Per-method peak memory and matched time to quality are unavailable.
[Loss summaries](evidence/task018_loss_summary.csv) ·
[Memory accounting](evidence/optimizer_memory_comparison.csv) ·
[Compute scope](task019_tradeoff_and_release_readiness.md#compute-calibration-and-amortization)

The read-only Task 018 audit verified the frozen protocol, versioned config,
source fingerprints, original results, 12 basis bundles, three warm starts,
48 endpoint snapshots and six replay-boundary snapshots. It rechecked the
six stored exact replay records and rebuilt the checked-in evidence bytes in
memory. The reviewed historical plot-source revision remains recorded. Frozen
protocol SHA-256 is `c2e7a0bd840e0c9995759f21096a2b3c2f1c9e42c424f8a846f9d38fa1bbdd24`.
Raw-results SHA-256 is `540d5d88a19af1d46c33f0ad12df6c7f8e7383801afdf96d0fe4783f65fbe393`.
Tracked configs, scientific code, historical reports, exports and figures
match the starting revision. SHA-256 checks matched 1,423 local files against
the Task 020 pre-edit inventory. The official test shard stayed unread. Its
prior digest remains in the historical record. Task 021 performed
no historical model retraining, replay execution, calibration or optimizer
benchmark. The existing unit suite uses synthetic fixtures.
[Task 019 provenance and unavailable measurements](task019_tradeoff_and_release_readiness.md#public-artifacts-and-missing-evidence) ·
[Export hashes](evidence/evidence_provenance.json)

The local audit verified saved observations. Raw calibration gradients,
token-level validation logits and replay-generated final snapshots were
unavailable for independent inspection. The checkout includes configs, code,
reports and derived evidence. Full historical reruns require separate locked
inputs and an appropriate runtime.

## Local build and verification records

The local output is under the ignored `results/task021_release_candidate/`
directory. `reprocore-0.1.0.tar.gz` includes the candidate source files,
configs, tests, runner scripts, guides and derived evidence. The
[manifest](../MANIFEST.in) includes those files so the source distribution
preserves the review and test workflows. `reprocore-0.1.0-py3-none-any.whl`
contains the ReproCore modules and generated metadata. Archive inspection
found 155 candidate source files plus seven generated files in the source
distribution, and 65 Python modules plus four metadata files in the wheel.
The build used a fresh source copy, an isolated source-build environment and
pip's isolated wheel build. The local tarball uses normalized ownership and
timestamps. Installation and smoke ran in a separate clean environment
from an external working directory with `PYTHONPATH` cleared. Twelve smoke
and evidence tests also passed from the unpacked source distribution with
the configured development dependencies. A cold installation of the full
`pilot` extra was not verified. PyArrow and Matplotlib were exercised in the
existing development environment.

The ignored record contains `SHA256SUMS`, per-file candidate and archive
inventories, documentation-link results, build and test logs, and the
historical integrity checks. The checksums identify the exact local artifacts.
Approved licensing and publication scope may require a subsequent rebuild.

## Proposed maintenance checks

A future GitHub Actions job could use Python 3.12 on a verified CPU runner,
install `.[dev,pilot]`, and run the unit suite, Ruff lint and formatting, and
the isolated synthetic CPU smoke. It would use synthetic fixtures and require
no configured credentials. Remote runners and dependency availability on them
remain unverified, so this candidate includes no workflow.

## Proposed commit contents

| Action | Files |
| --- | --- |
| Modify | `README.md`, `docs/attribution.md`, `docs/installation.md`, `docs/optimizer_api.md`, `docs/reproducibility.md` |
| Add | `MANIFEST.in`, `docs/RELEASE_NOTES_DRAFT.md`, `docs/experiment_workflows.md`, `docs/task021_release_candidate.md` |

The working candidate remains unstaged. Git HEAD, tags, remotes and
visibility were left as found. The build artifacts are local review copies.
