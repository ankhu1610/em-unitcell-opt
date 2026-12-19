"""Describe saved field continuity where the frozen v2 cardinality rule fails.

This is explicitly post hoc. It solves no electromagnetic eigenproblem and
changes no acceptance condition, frozen source file or experiment result.
All in-gap modes are retained, including the additional near-edge state.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT/"src") not in sys.path:
    sys.path.insert(0, str(ROOT/"src"))
from invdes.valley_interface_diagnostics import local_field_signature


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def review(output_dir):
    root = Path(output_dir).resolve()
    source = root/"results.json"
    source_bytes = source.read_bytes()
    data = json.loads(source_bytes)
    k, cutoff = .36, 24
    from_N, to_N = 8, 12
    rows = []
    arrays = []
    vector_paths = []
    for N in (from_N, to_N):
        found = [row for run in data["runs"] if (run["N"], run["cutoff"]) == (N, cutoff)
                 for row in run["rows"] if abs(row["kx_fraction"]-k) < 1e-12]
        if len(found) != 1:
            raise ValueError(f"Need exactly one saved N{N}/R{cutoff}/k={k} row")
        row = found[0]
        path = (root/row["vectors_file"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Vector artifact is outside the experiment directory")
        with np.load(path, allow_pickle=False) as saved:
            ids, vectors = saved["indices"], saved["vectors"]
        if vectors.shape != (len(ids), len(row["modes"])):
            raise ValueError("Saved vector columns do not match mode metadata")
        rows.append(row)
        arrays.append((ids, vectors))
        vector_paths.append(path)

    def modes(row):
        return [{"index": i, "frequency_GHz": m["frequency_GHz"],
                 "eigen_index": m["eigen_index"], "dominant_wall": m["dominant_wall"],
                 "clearance_GHz": m["projected_bulk_clearance_GHz"],
                 "effective_width_a": m["effective_width_a"],
                 "remote_core_ratio": m["remote_core_density_ratio_max"],
                 "owned_wall_basin_fraction": m["owned_wall_basin_fraction"],
                 "group_velocity_over_c": m["group_velocity_over_c"]}
                for i, m in enumerate(row["modes"])]

    from_modes, to_modes = map(modes, rows)
    comparisons = []
    for wall in (0, 1):
        signatures = []
        for N, (ids, vectors) in zip((from_N, to_N), arrays):
            signatures.append(np.array([
                local_field_signature(ids, vectors[:, i], N, wall,
                                      halfwidth=1.5, nx=96, ny=257)
                for i in range(vectors.shape[1])
            ]))
        overlap = np.abs(signatures[0].conj() @ signatures[1].T)**2
        # This maximizes the sum of field overlaps only for a descriptive
        # correspondence. It has no overlap threshold or acceptance verdict.
        left, right = linear_sum_assignment(-overlap)
        assignment = [{"from_index": int(i), "to_index": int(j),
                       "overlap_squared": float(overlap[i, j]),
                       "frequency_shift_GHz": float(to_modes[j]["frequency_GHz"]-from_modes[i]["frequency_GHz"])}
                      for i, j in zip(left, right)]
        comparisons.append({"wall": wall, "overlap_squared_matrix": overlap.tolist(),
                            "descriptive_assignment": assignment,
                            "assignment_objective_sum": float(overlap[left, right].sum())})
    counts = {label: {str(wall): sum(mode["dominant_wall"] == wall for mode in recorded)
                      for wall in (0, 1)}
              for label, recorded in (("from", from_modes), ("to", to_modes))}
    result = {
        "classification": "post_hoc_descriptive_does_not_override_frozen_assessment",
        "comparison": {"kx_fraction": k, "cutoff": cutoff, "from_N": from_N, "to_N": to_N},
        "field_window": {"halfwidth_a": 1.5, "nx": 96, "ny": 257,
                         "normalization": "Each complex periodic Hz field is normalized within the same physical wall-centered window; trapezoidal y weights are included."},
        "from_modes": from_modes, "to_modes": to_modes,
        "cardinalities_by_dominant_wall": counts,
        "overlaps_by_wall": comparisons,
        "interpretation": [
            "The frozen assessor requires exactly one positive-clearance in-gap mode per dominant wall in every required row. This review leaves that condition and its result unchanged.",
            f"At k={k}, N{from_N} has {len(from_modes)} in-gap states and dominant-wall counts {counts['from']}; N{to_N} has {len(to_modes)} and counts {counts['to']}. An additional in-gap state therefore triggers the strict cardinality rule.",
            "The matrices retain all states and show descriptive field continuity independently of the wall-count rule. A large overlap identifies similar local field shapes; it does not change any frozen acceptance decision.",
            "The near-upper-edge state's small sampled-bulk clearance, broader effective width and larger remote/core ratio distinguish it from the two lower-frequency modes. Those diagnostics alone do not prove it is a numerical artifact or a bulk state.",
            "The one-to-one assignments maximize total local field overlap without a new acceptance threshold. They are post-hoc correspondences, not a full-band connectivity, continuum convergence or protected transport certificate.",
            "No new electromagnetic eigenproblem was solved. The original numerical result and frozen assessor were only read, and their scientific verdict remains authoritative for the preregistered v2 screen.",
        ],
        "provenance": {
            "source": str(source.relative_to(ROOT)),
            "source_status_when_read": data.get("status"),
            "source_assessment_when_read": data.get("assessment", {}).get("status"),
            "source_bytes_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "vectors_sha256": {str(p.relative_to(root)): digest(p) for p in vector_paths},
            "generator_sha256": digest(__file__),
            "diagnostic_helper_sha256": digest(ROOT/"src/invdes/valley_interface_diagnostics.py"),
            "frozen_assessor_sha256": digest(ROOT/"scripts/assess_valley_convergence_v2.py"),
        },
    }
    target = root/"branch_identity_review.json"
    target.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"results/valley_interface_convergence_v2")
    args = parser.parse_args()
    result = review(args.output_dir)
    print(json.dumps({"classification": result["classification"],
                      "output": str(args.output_dir/"branch_identity_review.json"),
                      "cardinalities": result["cardinalities_by_dominant_wall"],
                      "assignments": [{"wall": x["wall"], "pairs": x["descriptive_assignment"]}
                                      for x in result["overlaps_by_wall"]]}, indent=2))


if __name__ == "__main__":
    main()
