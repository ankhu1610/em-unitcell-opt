"""Independently verify a saved response analysis and unevaluated sampling plan.

Reads historical arrays and JSON only; never invokes an electromagnetic solver.
The only written file is verification.json in the supplied derived-output folder.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_response_sampling_plan_v1 as producer


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def close(actual, expected, label, atol=1e-12):
    actual, expected = np.asarray(actual), np.asarray(expected)
    require(actual.shape == expected.shape and np.isfinite(actual).all()
            and np.isfinite(expected).all()
            and np.allclose(actual, expected, rtol=0, atol=atol), label)


def independent_edges(frequencies):
    values = np.asarray(frequencies, dtype=np.float64)
    require(values.shape == (281, 2), "Unexpected band-array shape")
    require(np.isfinite(values).all(), "Nonfinite frequency")
    require(np.all(values[:, 1] >= values[:, 0]), "Unsorted bands")
    low_index, high_index = int(np.argmax(values[:, 0])), int(np.argmin(values[:, 1]))
    low, high = float(values[low_index, 0]), float(values[high_index, 1])
    return values, {
        "lower_edge_GHz": low,
        "upper_edge_GHz": high,
        "gap_GHz": high - low,
        "mid_GHz": (high + low) / 2,
        "lower_edge_k_index": low_index,
        "upper_edge_k_index": high_index,
        "positive_path_gap": high > low,
    }


def check_edges(row, frequencies):
    values, derived = independent_edges(frequencies)
    for field, expected in derived.items():
        require(row[field] == expected, f"Derived {field} mismatch for {row.get('id', 'source')}")
    return values


def independent_groups(points, tolerance):
    """Union-find grouping, independent of the analysis traversal implementation."""
    x = np.asarray(points, dtype=np.float64)
    parent = list(range(len(x)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(x)):
        for j in range(i):
            if float(np.sqrt(np.sum((x[i] - x[j]) ** 2))) <= tolerance:
                parent[root(i)] = root(j)
    result = {}
    for i in range(len(x)):
        result.setdefault(root(i), []).append(i)
    return list(result.values())


def check_csv(path, expected_rows):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        rows = list(reader)
    require(columns is not None and "id" in columns, f"Missing CSV header: {path.name}")
    require(len(rows) == len(expected_rows), f"CSV count mismatch: {path.name}")
    require([row["id"] for row in rows] == [row["id"] for row in expected_rows],
            f"CSV identity/order mismatch: {path.name}")
    for row, expected in zip(rows, expected_rows):
        for field in columns:
            require(field in expected, f"Unexpected CSV column {field}")
            value = expected[field]
            if isinstance(value, bool):
                require(row[field] == str(value), f"CSV boolean mismatch: {field}")
            elif isinstance(value, (float, int)):
                parsed = float(row[field])
                require(np.isfinite(parsed) and parsed == value,
                        f"CSV numeric mismatch: {expected['id']}/{field}")
            else:
                require(row[field] == str(value), f"CSV text mismatch: {expected['id']}/{field}")


def verify(out):
    analysis_path, plan_path = out / "analysis.json", out / "sampling_plan.json"
    input_hashes = {str(p): digest(p) for p in (analysis_path, plan_path)}
    analysis, plan = read_json(analysis_path), read_json(plan_path)
    require(analysis["physics_executed"] is False, "Analysis claims physics execution")
    require(analysis["audit_status"] == "verified_complete", "Source replay audit is incomplete")
    require(plan["status"] == "coordinates_frozen_labels_not_generated", "Unexpected plan status")
    require(plan["source_snapshot_hashes"] == analysis["source_snapshot_hashes"],
            "Analysis and plan source snapshots differ")
    source_hashes = analysis["source_snapshot_hashes"]
    for path, expected in source_hashes.items():
        require(digest(path) == expected, f"Changed source: {path}")
    require(digest(producer.__file__) == analysis["implementation_sha256"],
            "Analysis implementation changed after generation")

    config = analysis["numerical_config"]
    require(config["full_path_count"] == 281, "Unexpected sampled-path size")
    box = np.asarray(config["side_multiplier_bounds"], dtype=np.float64) * config["a_um"] / np.sqrt(3)
    require(box.shape == (2, 2) and np.all(box[:, 1] > box[:, 0]), "Invalid physical box")
    close(analysis["bounds_um"], box, "Analysis bounds differ from source configuration")
    close(plan["bounds_um"], box, "Plan bounds differ from source configuration")
    widths = box[:, 1] - box[:, 0]

    # Derive the full M20 source inventory independently of saved summary rows.
    raw = {}
    for name in producer.SOURCE_RUNS:
        folder = ROOT / "results" / name
        manifest_path = folder / "manifest.json"
        require(str(manifest_path.resolve()) in source_hashes, "Source manifest not frozen")
        require(read_json(manifest_path)["effective_forward_config"] == config,
                f"Incompatible source formulation: {name}")
        for path in sorted((folder / "evaluations").glob("*.json")):
            record = read_json(path)
            require(str(path.resolve()) in source_hashes, f"Source checkpoint not frozen: {path}")
            require(record["identity"]["cutoff"] in (20, 25), "Unexpected source cutoff")
            if record["identity"]["cutoff"] != 20:
                continue
            result = record["result"]
            require(result["cutoff"] == 20, "Identity/result cutoff mismatch")
            coordinates = np.array([float.fromhex(v) for v in record["identity"]["normalized_x_hex"]])
            close(result["normalized_x"], coordinates, "Source normalized-coordinate mismatch", atol=0)
            close(result["sides_um"], box[:, 0] + widths * coordinates, "Source side-length mismatch")
            frequencies, edges = independent_edges(result["frequencies_GHz"])
            require(result["gap_GHz"] == edges["gap_GHz"], "Source gap does not match saved bands")
            raw[str(path.resolve())] = dict(x=coordinates, f=frequencies, gap=edges["gap_GHz"])

    pwe = analysis["datasets"]["pwe"]
    rows = pwe["rows"]
    require(len(raw) == pwe["raw_count"], "M20 source count mismatch")
    require(len(rows) == pwe["geometry_group_count"], "Geometry-group count mismatch")
    require(len({r["id"] for r in rows}) == len(rows), "Repeated PWE summary ID")
    paths = list(raw)
    derived_groups = independent_groups([raw[p]["x"] for p in paths], 1e-8)
    expected_groups = {frozenset(paths[i] for i in group) for group in derived_groups}
    actual_groups = {frozenset(str(Path(p).resolve()) for p in r["group_sources"]) for r in rows}
    require(expected_groups == actual_groups, "Saved grouping differs from independent near-duplicate grouping")
    require(sum(r["group_size"] for r in rows) == len(raw), "Group sizes do not conserve records")
    maximum_band_spread = 0.0
    for row in rows:
        representative = str(Path(row["evaluation_path"]).resolve())
        members = [str(Path(p).resolve()) for p in row["group_sources"]]
        require(representative in members and len(members) == row["group_size"], "Invalid group representative")
        values = check_edges(row, raw[representative]["f"])
        close(row["frequencies_GHz"], values, "Stored summary bands differ from source", atol=0)
        close([row["x1"], row["x2"]], raw[representative]["x"], "Summary geometry mismatch", atol=0)
        close([row["L1_um"], row["L2_um"]], box[:, 0] + widths * raw[representative]["x"],
              "PWE summary side-length mismatch")
        gap_spread = max(abs(raw[p]["gap"] - row["gap_GHz"]) for p in members)
        band_spread = max(float(np.max(np.abs(raw[p]["f"] - values))) for p in members)
        require(row["group_gap_spread_GHz"] == gap_spread, "Stored group gap spread mismatch")
        require(row["group_full_band_spread_GHz"] == band_spread, "Stored group full-band spread mismatch")
        require(max(gap_spread, band_spread) <= 1e-5, "Conflicting near-duplicate labels")
        maximum_band_spread = max(maximum_band_spread, band_spread)

    references = analysis["datasets"]["reference"]["rows"]
    require(len(references) == 64 and len({r["id"] for r in references}) == 64,
            "Expected 64 separate para reference geometries")
    require(analysis["datasets"]["reference"]["separate_from_PWE"] is True,
            "Reference/PWE label separation missing")
    reference_path = ROOT / "data" / "processed" / "bands.npz"
    with np.load(reference_path, allow_pickle=False) as data:
        require(data["F"].shape == (2, 8, 8, 281, 2), "Reference band-array shape mismatch")
        require(data["L1_um"].shape == data["L2_um"].shape == (8,), "Reference axis shape mismatch")
        expected_k = config["full_path_start"] + config["full_path_step"] * np.arange(281)
        close(data["k"], expected_k, "Reference sampled path mismatch")
        for i in range(8):
            for j in range(8):
                row = references[8 * i + j]
                require(row["id"] == f"R{8 * i + j + 1:03d}", "Reference identity/order mismatch")
                sides = np.array([data["L1_um"][i], data["L2_um"][j]])
                close([row["L1_um"], row["L2_um"]], sides, "Reference sides mismatch", atol=0)
                close([row["x1"], row["x2"]], (sides - box[:, 0]) / widths,
                      "Reference normalized coordinates mismatch")
                check_edges(row, data["F"][0, i, j])

    for dataset, summaries in (("pwe", rows), ("reference", references)):
        for field in producer.FIELDS:
            y = np.array([r[field] for r in summaries])
            for method in ("pearson", "spearman"):
                expected = []
                for axis in ("x1", "x2"):
                    x = np.array([r[axis] for r in summaries])
                    expected.append(float(np.corrcoef(x, y)[0, 1]) if method == "pearson"
                                    else float(spearmanr(x, y).statistic))
                close(analysis["correlations"][dataset][method][field], expected,
                      f"Correlation mismatch: {dataset}/{method}/{field}")

    # Inventory includes unfit Studio/other-experiment coordinates and the earlier
    # radial-audit proxy/finite-difference layouts; their labels remain excluded.
    evidence = producer.Evidence()
    _, known = producer.inventory_and_exclusions(config, evidence)
    for path, expected in evidence.hashes.items():
        require(source_hashes.get(path) == expected, f"Novelty inventory changed: {path}")
    evidence.recheck()
    old = np.unique(np.asarray(known + [[r["x1"], r["x2"]] for r in rows + references]), axis=0)
    planned = plan["rows"]
    require(len(planned) == 40 and len({r["id"] for r in planned}) == 40, "Expected 40 unique IDs")
    points = np.array([[r["x1"], r["x2"]] for r in planned])
    require(points.shape == (40, 2) and np.isfinite(points).all()
            and np.all((points >= 0) & (points <= 1)), "Planned coordinates outside exact bounds")
    require(len(np.unique(points, axis=0)) == 40, "Repeated planned geometry")
    require([r["split"] for r in planned] == ["test"] * 20 + ["development"] * 20,
            "Test-first 20/20 split/order violated")
    require([r["id"] for r in planned] == [f"T{i:02d}" for i in range(1, 21)]
            + [f"D{i:02d}" for i in range(1, 21)], "Unexpected frozen selection order")
    require(plan["selection"]["labels_used_for_selection"] is False, "Selection uses outcome labels")
    require(plan["selection"]["minimum_normalized_separation"] == .045, "Changed separation rule")
    require(plan["selection"]["candidate_grid_size"] == 101, "Changed candidate grid")
    close(points * 100, np.round(points * 100), "Coordinates are not on frozen grid")
    for i, row in enumerate(planned):
        require(row["label_status"] == "not_generated", "A proposed label has already been populated")
        require(row["fabrication_status"] == "not_assessed_process_limits_missing",
                "Unsubstantiated fabrication status")
        require(row["planned_cutoff"] == 20, "Unexpected pilot fidelity")
        require(float.fromhex(row["x1_hex"]) == points[i, 0]
                and float.fromhex(row["x2_hex"]) == points[i, 1], "Hex coordinate mismatch")
        close([row["L1_um"], row["L2_um"]], box[:, 0] + widths * points[i], "Planned sides mismatch")
        if row["role"].startswith("boundary"):
            _, axis, edge = row["role"].split("_")
            dimension = int(axis[1:]) - 1
            require(points[i, dimension] == int(edge) and 0 < points[i, 1 - dimension] < 1,
                    "Boundary role disagrees with coordinates")
        else:
            require(np.all((points[i] > 0) & (points[i] < 1)), "Interior role is on a boundary")
            if row["split"] == "test":
                cell = np.floor(points[i] * 4).astype(int) + 1
                require(row["role"] == f"interior_stratum_{cell[0]}_{cell[1]}", "Wrong test stratum")
        nearest = float(np.sqrt(np.sum((old - points[i]) ** 2, axis=1)).min())
        prior = old if i == 0 else np.vstack([old, points[:i]])
        selected_distance = float(np.sqrt(np.sum((prior - points[i]) ** 2, axis=1)).min())
        close(row["nearest_existing_normalized"], nearest, "Stored novelty distance mismatch")
        close(row["separation_at_selection_normalized"], selected_distance, "Stored selection distance mismatch")

    for split in ("test", "development"):
        subset = [r for r in planned if r["split"] == split]
        boundaries = [r for r in subset if r["role"].startswith("boundary")]
        interiors = [r for r in subset if r["role"].startswith("interior")]
        require(len(boundaries) == 4 and len(interiors) == 16, "Wrong boundary/interior allocation")
        require({r["role"] for r in boundaries} == {f"boundary_x{axis}_{edge}"
                for axis in (1, 2) for edge in (0, 1)}, "Missing or repeated boundary")
        for subgroup in (boundaries, interiors):
            require(sum(r["proposed_M25_spot_check"] for r in subgroup) == 2,
                    "M25 spot-check allocation mismatch")
        if split == "test":
            require(len({r["role"] for r in interiors}) == 16, "Repeated test stratum")
    require(sum(r["proposed_M25_spot_check"] for r in planned) == 8, "Expected eight M25 proposals")
    distances = np.sqrt(np.sum((points[:, None] - points[None, :]) ** 2, axis=2))
    np.fill_diagonal(distances, np.inf)
    pairwise_min = float(distances.min())
    known_min = float(np.sqrt(np.sum((points[:, None] - old[None, :]) ** 2, axis=2)).min())
    require(min(pairwise_min, known_min) >= .045, "Novelty/separation threshold violated")
    close(plan["checks"]["minimum_pairwise_distance"], pairwise_min, "Pairwise-distance summary mismatch")
    close(plan["checks"]["minimum_distance_to_known_geometry"], known_min, "Known-distance summary mismatch")
    require(plan["checks"]["old_coordinate_count"] == len(old), "Known-coordinate inventory count mismatch")

    replayed = producer.make_plan(rows, references, known, box, source_hashes)
    require(replayed == plan, "Deterministic coordinate-only plan replay differs")
    csv_files = (("sampling_plan.csv", planned), ("pwe_geometry_summary.csv", rows),
                 ("reference_geometry_summary.csv", references))
    for name, expected in csv_files:
        check_csv(out / name, expected)
    # Recheck after all work to detect source/analysis changes during verification.
    for path, expected in {**source_hashes, **input_hashes}.items():
        require(digest(path) == expected, f"Input changed during verification: {path}")
    return {
        "status": "verified",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "physics_executed": False,
        "checks": {
            "source_hash_count": len(source_hashes),
            "raw_M20_records": len(raw),
            "PWE_geometry_groups": len(rows),
            "maximum_group_full_band_spread_GHz": maximum_band_spread,
            "reference_geometries_independently_rederived": len(references),
            "planned_geometries": len(planned),
            "development": 20,
            "reserved_test": 20,
            "M25_proposals": 8,
            "minimum_pairwise_normalized_distance": pairwise_min,
            "minimum_known_normalized_distance": known_min,
            "known_coordinates_including_reference_and_proxies": len(old),
            "deterministic_plan_replay": True,
            "csv_json_agreement": [name for name, _ in csv_files],
            "bands_edges_groups_correlations_rederived": True,
            "source_hashes_unchanged_after_checks": True,
        },
        "input_hashes": input_hashes,
        "verifier_sha256": digest(__file__),
        "scope": "Saved-data and sampling-protocol verification only; no new electromagnetic calculation, independent physical accuracy, full-zone or fabrication certification.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, required=True)
    out = parser.parse_args().outdir.resolve()
    require(out.is_dir(), "Derived-output directory does not exist")
    try:
        result = verify(out)
    except Exception as error:
        result = {"status": "failed", "physics_executed": False,
                  "generated_utc": datetime.now(timezone.utc).isoformat(),
                  "error_type": type(error).__name__, "error": str(error),
                  "verifier_sha256": digest(__file__)}
        (out / "verification.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        raise SystemExit(1)
    (out / "verification.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
