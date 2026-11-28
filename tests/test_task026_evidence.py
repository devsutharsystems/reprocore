"""Exercise the Task 026 verifier with synthetic and tampered public records."""

import csv
import json
from hashlib import sha256
from pathlib import Path

import pytest

from scripts import audit_task026_evidence as audit

EVIDENCE = Path(__file__).resolve().parents[1] / "docs/evidence"


@pytest.fixture
def bundle(tmp_path):
    for path in EVIDENCE.glob(audit.PREFIX + "*"):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    return tmp_path


def rewrite_csv(bundle, monkeypatch, name, change):
    path = bundle / (audit.PREFIX + name + ".csv")
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    change(rows)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    # Repin only the copied, deliberately corrupted bundle to exercise semantic checks.
    manifest = bundle / audit.PROVENANCE
    provenance = json.loads(manifest.read_bytes())
    provenance["export_sha256"][path.name] = sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(provenance), encoding="ascii")
    monkeypatch.setattr(
        audit, "PROVENANCE_SHA256", sha256(manifest.read_bytes()).hexdigest()
    )


def test_public_bundle_audits_without_mutation(bundle):
    before = {path.name: path.read_bytes() for path in bundle.iterdir()}
    result = audit.audit_public(bundle)
    assert result == audit.audit_public(bundle)
    assert result["status"] == "PASS"
    assert result["scientific_advancement"] == "FAILED"
    assert result["planned_runs"] == 36
    assert result["validation_observations"] == 180
    assert result["paired_comparisons"] == 18
    assert result["dynamic_repro_rank_changes"] == 100
    assert result["dynamic_repro_selected_state_resets"] == 143
    assert {path.name: path.read_bytes() for path in bundle.iterdir()} == before


@pytest.mark.parametrize(
    ("table", "change", "message"),
    [
        (
            "completion_matrix",
            lambda rows: rows.append(rows[0]),
            "duplicate planned run",
        ),
        ("completion_matrix", lambda rows: rows.pop(), "missing planned run"),
        (
            "validation_trajectories",
            lambda rows: rows.append(rows[0]),
            "duplicate validation",
        ),
        ("validation_trajectories", lambda rows: rows.pop(), "missing validation"),
        (
            "validation_trajectories",
            lambda rows: rows[0].update(step="21"),
            "missing validation",
        ),
        (
            "validation_trajectories",
            lambda rows: rows[0].update(arm="rank4_refit"),
            "run identity",
        ),
        (
            "validation_trajectories",
            lambda rows: rows[0].update(loss_nats_per_token="NaN"),
            "invalid numeric",
        ),
        (
            "validation_trajectories",
            lambda rows: rows[0].update(loss_nats_per_token="900"),
            "validation value",
        ),
        (
            "paired_comparisons",
            lambda rows: next(
                row for row in rows if row["comparator"] == "random_within_seed_mean"
            ).update(delta_260="0"),
            "paired comparison mismatch",
        ),
        (
            "rank_and_reset_history",
            lambda rows: rows[0].update(new_age="20"),
            "refresh action or moment age",
        ),
        (
            "optimizer_memory",
            lambda rows: rows[0].update(live_bytes="0"),
            "inconsistent optimizer memory",
        ),
        (
            "wall_timing",
            lambda rows: rows[0].update(elapsed_seconds="0"),
            "invalid wall timing",
        ),
        (
            "completion_matrix",
            lambda rows: rows[0].update(warm_model_sha256="/private/home/model.pt"),
            "unexpected characters",
        ),
    ],
)
def test_rejects_malformed_or_incomplete_records(
    bundle, monkeypatch, table, change, message
):
    rewrite_csv(bundle, monkeypatch, table, change)
    with pytest.raises(ValueError, match=message):
        audit.audit_public(bundle)


def test_detects_missing_export_and_extra_binary(bundle):
    path = bundle / (audit.PREFIX + "unknown.pt")
    path.write_bytes(b"synthetic binary")
    with pytest.raises(ValueError, match="unexpected or missing public evidence file"):
        audit.audit_public(bundle)
    path.unlink()
    (bundle / (audit.PREFIX + "wall_timing.csv")).unlink()
    with pytest.raises(ValueError, match="unexpected or missing public evidence file"):
        audit.audit_public(bundle)


def test_rejects_corrupted_exports_and_provenance(bundle):
    path = bundle / (audit.PREFIX + "wall_timing.csv")
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="export digest mismatch"):
        audit.audit_public(bundle)
    path = bundle / audit.PROVENANCE
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="public provenance digest mismatch"):
        audit.audit_public(bundle)


def test_rejects_symlinked_export(bundle):
    path = bundle / (audit.PREFIX + "wall_timing.csv")
    target = path.with_name("copy.csv")
    path.rename(target)
    path.symlink_to(target)
    with pytest.raises(ValueError, match="unsafe export"):
        audit.audit_public(bundle)


def test_random_pairing_averages_within_seed():
    losses = {}
    for seed, draw1, draw2 in zip(audit.SEEDS, (4, 6, 8, 2), (8, 6, 0, 2), strict=True):
        losses[seed, audit.DYNAMIC, 80] = 4.0
        losses[seed, audit.RANDOM_ARMS[0], 80] = float(draw1)
        losses[seed, audit.RANDOM_ARMS[1], 80] = float(draw2)
    result = audit.paired_statistics(losses, 80, "random_within_seed_mean")
    assert [result[key] for key in audit.DELTA_COLUMNS] == [-2, -2, 0, 2]
    assert result["mean"] == -0.5
    assert result["sample_sd"] == pytest.approx((11 / 3) ** 0.5)
    assert (result["min"], result["max"]) == (-2, 2)
    assert (result["favorable"], result["adverse"], result["ties"]) == (2, 1, 1)


def test_gate_requires_both_primary_means_sign_counts_and_rank_movement():
    pairs = {(80, arm): {"mean": -1.0, "favorable": 3} for arm in audit.PRIMARY}
    assert audit.advancement_passed(pairs, rank_changes=1)
    assert not audit.advancement_passed(pairs, rank_changes=0)
    pairs[80, "fixed_repro"]["favorable"] = 2
    assert not audit.advancement_passed(pairs, rank_changes=1)
    pairs[80, "fixed_repro"]["favorable"] = 3
    pairs[80, "rank4_refit"]["mean"] = 0
    assert not audit.advancement_passed(pairs, rank_changes=1)
