# Task 020 · Research-engineering release candidate audit

ReproCore qualifies as a **local CPU research-engineering v1 release
candidate**. An offline wheel build and clean installation, isolated
imports, a deterministic optimizer smoke and the documented API example
passed on macOS arm64. **LICENSE DECISION REQUIRED** before conventional
open-source publication. The owner also needs to approve the exact
public evidence scope. The audited distribution version is `0.1.0`.
[Installation](installation.md) · [Attribution](attribution.md)

## Baseline and engineering changes

The initial `main` checkout at `50fedd50e95f832a45cb8cc2d7e91278f20f1eb0`
was clean. The baseline collected 376 tests. In the managed sandbox,
375 passed and the existing PyTorch shared-memory worker case skipped.
Ruff lint and formatting passed before editing. The baseline and
pre-edit SHA-256 inventories are local-only in
`results/task020_release_audit/`. The audit used Python 3.12.16,
PyTorch 2.15.0, pip 26.3 and setuptools 84.2.1.

- The wheel already imported outside the checkout. A dependency-only
  environment reproduced `ModuleNotFoundError: No module named 'reprocore'`
  when a source script was executed by file path. Python uses the
  script directory as its first import path in this mode. The source
  module invocation, explicit source `PYTHONPATH` and package installation
  each resolved the import in their respective workflows.
- The deterministic check now has a packaged `python -m` entry point.
  The original source script delegates to it. The test checks finite values,
  exact parameter coverage, moment shapes, expected updates and 52 bytes of
  optimizer storage. A focused test covers source module execution without
  `PYTHONPATH`. [Packaged smoke](../reprocore/smoke_fixed_subspace.py) ·
  [Source wrapper](../scripts/smoke_fixed_subspace.py) ·
  [Test](../tests/test_release_readiness.py)
- Package metadata now describes the implemented prototypes and exposes
  the README. Discovery is limited to regular ReproCore packages and
  automatic package data inclusion is disabled. All dependency bounds and
  the version are preserved. The ignore rules now cover root build outputs.
  [Package metadata](../pyproject.toml) · [Ignore rules](../.gitignore)

## Verification and evidence scope

The audit built `reprocore-0.1.0-py3-none-any.whl` with PEP 517 build
isolation from a temporary source copy. In a fresh virtual environment
with system site-packages disabled, pip resolved the project and its
dependencies from a local wheelhouse using `--no-index`. The 246,477-byte
wheel contained 65 Python modules and four metadata files. Every wheel
record was checked, and `pip check` passed. Python `-I` from a separate
directory loaded the package, model, optimizer, checkpoint, data loader
and smoke module from the new environment's `site-packages`. Installed
and source smoke runs reported one finite update with 52 optimizer bytes.
The installed API example exercised autograd and same-settings state
restoration. Regular and editable local source installs also passed
using cached wheels. The clean runtime installation used base dependencies.
PyArrow and Matplotlib were exercised in the existing development
environment. A fresh install of the full `pilot` extra with these exact
versions was unverified because the matching cached PyArrow wheel was
unavailable. [Installation commands](installation.md) ·
[Reproducibility levels](reproducibility.md) · [API example](optimizer_api.md)

All seven data export checksums and five figure checksums matched. A
read-only archive audit re-derived the committed evidence from the saved
Task 018 measurements. The figure check reproduced the five PNGs and
figure manifest byte for byte on this machine. From the public CSVs alone,
the audit verified schemas, 48 unique runs for 72 logical references,
shared controls across plans, 108 paired deltas, and equal-plan-within-seed
then equal-seed weighting. The local checks also verified the stored
checkpoint hashes and replay records. Independent freeze chronology and
a fresh-clone end-to-end historical rerun remain unverified.
[Public evidence](evidence/README.md) · [Figure inputs](figures/task019_figure_sources.json) ·
[Historical audit scope](task019_tradeoff_and_release_readiness.md)

The studies support recurrent gradient structure and some predictive
advantage for held-out gradient energy in their measured scope. At step 80
of Task 018, selected validation loss minus comparator loss was
**−0.003224 nats/token** versus pooled energy, **−0.005706** versus the
mean of the two random draws, and **+0.063951** versus restarted full
AdamW. Column-isotropic projected AdamW used **209,088 bytes** of persistent
optimizer tensors including bases, versus **701,072 bytes** for full
AdamW, a **70.18%** reduction under that accounting. The study observed
higher update compute for the reproducibility arm and lacks isolated
peak training memory by method. General optimizer superiority, large-model
transfer, end-to-end compute savings and strict FP32 parameter-level
orientation invariance remain unestablished. Dynamic allocation, rank
changes and state transport remain future research. [Research summary](research_summary.md) ·
[Loss summaries](evidence/task018_loss_summary.csv) ·
[Memory accounting](evidence/optimizer_memory_comparison.csv)

## Release checklist

Audit log names in this table refer to the **local-only** directory
`results/task020_release_audit/`.

| Gate | Status | Evidence and procedure | Required action |
| --- | --- | --- | --- |
| 1. Initial Git baseline | PASS | `git rev-parse HEAD`, `git status --porcelain=v1` and `initial-environment.json` | None |
| 2. Package metadata | PASS | `pyproject.toml` and installed wheel metadata report the intended version, direct dependencies and extras | Apply approved license metadata at release preparation |
| 3. Wheel build | PASS | `pip wheel --no-deps --no-index --find-links "$wheelhouse"` with build isolation | Rebuild the exact publication candidate |
| 4. Isolated wheel installation | PASS | Clean venv, local wheelhouse, `pip install --no-index --find-links "$wheelhouse" <wheel>`, and `pip check` | None for the audited base install |
| 5. Imports outside checkout | PASS | `python -I`, external working directory, `installed-imports-api.log` confirms package files in new `site-packages` | None |
| 6. CPU synthetic smoke | PASS | `python -I -m reprocore.smoke_fixed_subspace` and `python -m scripts.smoke_fixed_subspace` | None |
| 7. Unit tests | PASS | Required pytest command yielded 376 passed and one sandbox skip. The skipped worker case passed in a separate local invocation outside the sandbox | None |
| 8. Linting | PASS | `.venv/bin/python -m ruff check .` | None |
| 9. Formatting | PASS | `.venv/bin/python -m ruff format --check .` and `git diff --check` | None |
| 10. Documentation links | PASS | Checkout paths, anchors, source CLI targets, public evidence and upstream attribution links checked. Historical archive links are local-only. See `links.json` | Provide canonical project URLs if publishing metadata outside the repository |
| 11. Dataset attribution | NEEDS_WORK | Pinned provider, original paper and dataset card identified. The card lists conflicting license versions. See [Attribution](attribution.md#dataset-and-research-materials) | Confirm release-specific rights and keep corpus and snapshots out of the release until verified |
| 12. Dependency attribution | PASS | Exact installed notices and official upstream sources reviewed. The wheel references its dependencies | Review notices for any future vendoring |
| 13. Project license | NEEDS_WORK | No project license file, metadata field or SPDX header. See [Owner checklist](attribution.md#owner-decisions-before-publication) | Obtain explicit approval for license and scope |
| 14. Package contents | PASS | `wheel-contents.json` and wheel `RECORD` contain the intended Python modules and metadata only | Repeat the inventory after approved metadata changes |
| 15. Public evidence provenance | PASS | `--check-public`, figure `--check`, recorded SHA-256 values and public-only CSV calculations agreed | None for the checked-in derived bundle |
| 16. Research claims | PASS | [Research summary](research_summary.md), [Task 017](task017_research_assessment.md) and [Task 019](task019_tradeoff_and_release_readiness.md) describe scope and limitations | None |
| 17. Historical artifact preservation | PASS | SHA-256 of 1,424 local historical files and 15 committed evidence and figure files matched the pre-edit inventory. Versioned reports, configs and research implementations are unchanged | None |
| 18. Checkpoint compatibility | PASS | Existing CPU round-trip tests, matching-basis example and read-only verification of historical snapshot identities. Cross-version and cross-platform compatibility are unverified | Retain the documented same-configuration requirement |
| 19. Secret disclosure scan | PASS | Candidate filenames, common credential patterns, personal absolute paths and PNG metadata checked. No hits. See `hygiene.json` | Recheck the final publication tree |
| 20. Research binary size and hygiene | PASS | Only five intended PNG binaries. Largest candidate and reachable Git blob was 83,987 bytes. Wheel excludes checkpoints, datasets, and plots | Keep ignored data and results local |
| 21. Platform claims | PASS | [Compatibility table](installation.md#dependencies) scopes execution evidence to macOS arm64 CPU with Python 3.12.16 and PyTorch 2.15.0 | Test additional combinations before claiming them |
| 22. Release documentation | PASS | README, install, optimizer API, reproduction, attribution and this checklist are present | Update terms and publication URLs after owner decisions |
| 23. Open research limits | PASS | [Research limits](research_summary.md#limits-and-future-work) and [Tradeoff report](task019_tradeoff_and_release_readiness.md) | Retain these limits in release notes |
| 24. Owner decisions | NEEDS_WORK | [Owner checklist](attribution.md#owner-decisions-before-publication) | Approve ownership, license scope, evidence scope, release version and destinations |
| Fresh-clone historical rerun | NOT_VERIFIED | Level 3 needs the local frozen archive. Task 020 verified existing measurements | Keep the partial reproducibility scope explicit |
| Production deployment | NOT_APPLICABLE | Research prototype evaluation and local packaging audit | None |

## Task 021 scope

1. Obtain and record the owner's decisions on licensing, contributor
   permissions, evidence redistribution, version and intended destinations.
   Add the approved license and any required notices and package metadata.
   Publishable content should be limited to approved source, documentation,
   and derived evidence. Record any excluded assets.
2. Prepare release notes with the reproducibility levels, tested platform
   and measured state, loss and compute tradeoffs. Set canonical project
   URLs for package metadata if the owner selects a registry destination.
3. Build and inspect the exact intended distribution files, repeat the
   offline clean-install and smoke checks and run the release checklist
   against the resulting tree. Record artifact SHA-256 values and retain
   the verification results for owner review before publication.

Task 020 verification ended at `50fedd5` with unstaged release-audit changes.
Those changes were subsequently committed at `c1396b1`.
During verification, no experiment or official test-set evaluation was run,
and no commit, push, tag or publication occurred.
