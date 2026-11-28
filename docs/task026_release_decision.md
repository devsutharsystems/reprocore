# Task 026 · Release decision

**Recommendation.** Prepare a versioned v0.2.0 source-and-evidence release
as a negative-results research artifact. The cohort, exact optimizer-state
accounting, and deterministic CPU recovery records support that scope.
The preregistered advancement criterion **failed**. Fixed reproducibility
remains the matched-budget reference, and full AdamW remains the quality
reference. The project owner decides whether to release after independent
review of this candidate.
[Scientific assessment](task026_scientific_assessment.md) ·
[Draft release notes](release_notes_v0.2.0.md)

## Public and retained materials

The proposed public release includes source, synthetic tests and CPU smoke,
frozen protocol and config documentation, attribution and license, the Task
026 assessment, the evidence auditor, and the curated JSON/CSV exports.
Its derived evidence identifies the original experimental commit
`337371e59848339928f5b0dd6311d3141d61e9bf` and its v6 freeze. Release
documentation and exports were assembled after the run. A release checkout
may differ from the original execution checkout.
[Public evidence index](evidence/README.md#task-025b-v6-derived-evidence) ·
[Attribution and license scope](attribution.md)

Retain the original v6 freeze, unredacted preflight and approval, checkpoints,
original review ZIP, and other run records in the local scientific archive
with controlled access. Preserve the historical v1–v5 materials, including
the failed v3 attempt. The original ZIP includes host-specific paths.
Model weights, corpus shards and text, binaries, and private logs are
outside the public artifact. The original experiment and this audit kept
the official test shard unopened.
[Audit workflows](reproducibility.md#task-025b-public-record-audit)

## Claims and remaining limits

- External review independently reproduced archived JSON/CSV findings and
  checked the replay receipts at record level. Task 025B local verification
  recorded exact equality of the original and recovered logical payloads.
  Task 026 rechecks retained bytes against the recorded hashes. External
  tensor-level comparison would require authorized reviewer access to the
  saved pairs and a scoped read-only comparison on the recorded CPU stack.
- Persistent optimizer-state savings of 70.18% apply to full restarted
  AdamW. Dynamic and fixed reproducibility and rank-4 refit share the
  209,088 B reserve. Claims about total training-memory savings, broad
  optimizer superiority, and production throughput exceed the evidence.
- The current scope justifies a source release after review. A distribution
  version bump is warranted if the owner later chooses to ship a distinct
  versioned Python distribution. It is unnecessary for source and evidence
  review. The package metadata currently remains `0.1.0`. A later `0.2.0`
  distribution candidate needs separately approved metadata changes,
  offline build and clean-install checks against the exact artifact, and
  its own package inventory and checksums. Preserve the pinned experimental
  commit for all frozen-source validation.

## Approval gates

1. Recompute published paired statistics and the failed gate from the
   public export copy. Run the frozen local audit and compare retained
   archive hashes before and after release preparation.
2. Run the configured synthetic suite, Ruff lint and format checks,
   diff checks, documentation link and command checks, and CPU smoke.
   Record platform-related skips and the exact smoke environment.
3. Review the proposed source diff, new exports, archive preservation
   record, and candidate inventory. Verify that final checksums are for the
   exact candidate and that the public artifact contains the intended files.
4. Obtain independent source and scientific claim review. Obtain separate
   owner authorization for any commit or publication. The recorded failed
   advancement criterion is part of the release acceptance requirements.

## Assemble the source-review bundle locally

The local-only manifest at `results/task026_release_review/SHA256SUMS`
lists the changed and new candidate source, documentation, tests, and
evidence files. Verify it from the repository root and archive the listed
paths while preserving their relative names.

```sh
shasum -a 256 -c results/task026_release_review/SHA256SUMS
python3 -I - <<'PY'
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

review = Path("results/task026_release_review")
entries = (review / "SHA256SUMS").read_text().splitlines()
with ZipFile(review / "task026-source-review.zip", "x", ZIP_DEFLATED) as bundle:
    for entry in entries:
        _, name = entry.split("  ", 1)
        bundle.write(name, name)
PY
```

The reviewer needs the approved base commit and the listed files. Keep
`verification.json` and `verification.log` from the same local review
directory for independent review of the checks. Distribute the ZIP only
after owner authorization.
