import json

import pytest

from scripts import audit_research_assessment as audit


def test_paired_differences_weight_seeds_instead_of_blocks():
    rows = [
        audit.paired_block(
            10,
            "A",
            "1",
            "canonical",
            {
                audit.REPRO: 3.0,
                audit.POOLED: 2.0,
                audit.FULL: 2.5,
            },
        ),
        *[
            audit.paired_block(
                20,
                plan,
                "1",
                "canonical",
                {
                    audit.REPRO: 1.0,
                    audit.POOLED: 2.0,
                    audit.FULL: 0.5,
                },
            )
            for plan in ("A", "B", "C")
        ],
    ]
    result = audit.cohort(rows, "delta", -1)
    assert result["unit"] == audit.LOSS
    assert result["equal_seed_mean"] == 0
    assert result["sample_sd_across_seeds"] == pytest.approx(2**0.5)
    assert result["n_seeds"] == 2
    assert (result["favorable"], result["unfavorable"], result["ties"]) == (3, 1, 0)
    assert result["min"] == -1
    assert rows[0]["repro_minus_full"] == 0.5


def test_single_seed_has_no_between_seed_sd_and_keeps_adverse_outcome():
    result = audit.cohort([{"seed": 9, "advantage_pp": -2.0}], "advantage_pp", 1)
    assert result["equal_seed_mean"] == -2.0
    assert result["sample_sd_across_seeds"] is None
    assert result["favorable_seeds"] == 0
    assert result["unit"] == audit.ENERGY


def test_every_cell_must_be_complete_to_include_an_index_in_balanced_cohort():
    measurements = [
        {
            "initialization_seed": 10,
            "step": 80,
            "rank": 2,
            "ab_plan": ab,
            "c_plan": c,
            "triplet": index,
            "matrix": f"matrix.{matrix}",
            "methods": {
                audit.REPRO: {
                    "energy": {
                        "c": None if (ab, c, index, matrix) == (0, 0, 2, 0) else 0.25
                    }
                },
                audit.POOLED: {"energy": {"c": 0.5}},
            },
        }
        for ab in range(3)
        for c in range(3)
        for index in (1, 2)
        for matrix in range(12)
    ]
    triplets = audit.capture_triplets(measurements, 80, 2)
    used, cells = audit.capture_cells(triplets, "balanced")
    assert len(used) == len(cells) == 9
    assert all(row["triplet"] == 1 for row in used)
    assert all(row["advantage_pp"] == -25.0 for row in used)
    assert audit.cohort(cells, "advantage_pp", 1)["n_seeds"] == 1
    assert len(audit.capture_cells(triplets, "complete")[0]) == 17
    assert len(audit.capture_cells(triplets, "pairwise")[0]) == 18


def test_persistent_bytes_include_basis_and_counters_once():
    def tensor(shape, kind, size):
        return {"shape": shape, "dtype": kind, "bytes": size, "storage_bytes": size}

    state = {
        "model_parameter_bytes": 28,
        "memory_final": {
            "total_state_bytes": 48,
            "parameters": {
                "chosen": {
                    "path": "selected",
                    "tensors": {
                        "basis": tensor([2, 1], "torch.float32", 8),
                        "exp_avg": tensor([1, 2], "torch.float32", 8),
                        "exp_avg_sq": tensor([2], "torch.float32", 8),
                        "step": tensor([], "torch.int64", 8),
                    },
                },
                "other": {
                    "path": "common",
                    "tensors": {"exp_avg": tensor([4], "torch.float32", 16)},
                },
            },
        },
    }
    counted = audit.memory_counts(state)
    assert counted["fixed_basis"] == 8
    assert counted["common_state_total"] == 16
    assert counted["persistent_optimizer_state_bytes"] == 48
    state["memory_final"]["total_state_bytes"] = 49
    with pytest.raises(ValueError, match="Tensor sum"):
        audit.memory_counts(state)


def test_partial_audit_names_missing_inputs_without_opening_official_shard(tmp_path):
    test_file = tmp_path / "data/wikitext-2-raw-v1/test-00000-of-00001.parquet"
    test_file.parent.mkdir(parents=True)
    test_file.write_bytes(b"sentinel")
    archive, metrics = audit.collect(tmp_path)
    assert not metrics["optimizer"]
    assert any(
        issue["path"].endswith("task006_final/raw_pairs.json")
        for issue in archive.missing
    )
    with pytest.raises(ValueError, match="metadata-only"):
        archive.digest(test_file.relative_to(tmp_path))
    audit.export(tmp_path, archive, metrics)
    verification = json.loads(
        (tmp_path / audit.OUTPUT / "verification.json").read_text()
    )
    assert verification["official_test_shard_present_metadata_only"]
    assert not verification["official_test_shard_opened"]


def test_exports_keep_cohorts_separate_and_are_idempotent(tmp_path):
    old = tmp_path / "results/task015_column_isotropic_study/run/raw_results.json"
    old.parent.mkdir(parents=True)
    old.write_bytes(b'{"historical": true}')
    archive = audit.Archive(tmp_path)
    archive.read(old.relative_to(tmp_path))
    optimizer = {}
    for task, seed, losses in (("015", 180, (1.0, 2.0)), ("016", 186, (2.0, 1.0))):
        block = audit.paired_block(
            seed,
            "A",
            "1",
            "canonical",
            {
                audit.REPRO: losses[0],
                audit.POOLED: losses[1],
                audit.FULL: 0.0,
            },
        )
        optimizer[task] = {
            "blocks": [block],
            "by_orientation": {"canonical": audit.cohort([block], "delta", -1)},
            "memory_by_method": {audit.REPRO: {"persistent_optimizer_state_bytes": 20}},
            "timing": {"phase_peak_rss_bytes": 200},
        }
    metrics = {"optimizer": optimizer, "gradient_capture": {}}
    audit.export(tmp_path, archive, metrics)
    output = tmp_path / audit.OUTPUT
    first = {path.name: path.read_bytes() for path in output.iterdir()}
    audit.export(tmp_path, archive, metrics)
    assert first == {path.name: path.read_bytes() for path in output.iterdir()}
    assert old.read_bytes() == b'{"historical": true}'
    loaded = json.loads(first["recomputed_metrics.json"])["optimizer"]
    assert loaded["015"]["by_orientation"]["canonical"]["equal_seed_mean"] == -1
    assert loaded["016"]["by_orientation"]["canonical"]["equal_seed_mean"] == 1
