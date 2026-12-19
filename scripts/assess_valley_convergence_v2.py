"""Assess saved v2 evidence without running physics or mutating any files.

V1's narrow-strip acceptance result is not reconsidered. V2 tests a separately
frozen width/decay/convergence question. Ambiguous same-wall in-gap modes are
reported rather than resolved by a favorable frequency assignment.
"""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT/"src") not in sys.path:
    sys.path.insert(0, str(ROOT/"src"))
from invdes.valley_interface_diagnostics import coefficient_overlap, local_field_signature


REQUIRED_CONTROLS = ("derivative_check", "time_reversal", "independent_repeat")
FOURIER = ((6, 12), (6, 16), (6, 20), (6, 24), (6, 28))
WIDTH = ((6, 24), (8, 24), (12, 24))
FINAL = (12, 28)


def assess(data, output_dir):
    """Return a serializable assessment of the complete or partial saved run.

    Rows retain only in-gap eigenmodes, in the order of their saved NPZ vector
    columns. Matching requires exactly one eligible mode per dominant wall in
    every row; competing eligible modes make the result ambiguous. Same-N
    comparisons use full normalized Fourier coefficients, and different-N
    comparisons use the same physical wall-centered complex-field window.
    """
    cfg = data.get("config", {})
    root = Path(output_dir).resolve()
    missing = []
    artifact_errors = []
    controls = data.get("controls", {})
    if not isinstance(controls, dict):
        controls = {}
    for name in REQUIRED_CONTROLS:
        if not isinstance(controls.get(name), dict) or not isinstance(controls[name].get("passed"), bool):
            missing.append(f"control:{name}")
    control_gates = {name: control["passed"] is True for name, control in controls.items()
                     if isinstance(control, dict) and isinstance(control.get("passed"), bool)}
    controls_pass = all(control_gates.get(name, False) for name in REQUIRED_CONTROLS) and all(control_gates.values())
    needed_thresholds = (
        "basis_match_overlap_squared_min", "local_field_overlap_squared_min",
        "local_field_window_halfwidth_a", "match_runner_up_margin_min",
        "cutoff_final_shift_max_GHz", "cutoff_shift_contraction_slack_GHz",
        "width_final_shift_max_GHz", "mixed_correction_difference_max_GHz",
        "effective_width_relative_change_max", "remote_core_density_ratio_max",
        "remote_ratio_decrease_floor", "bulk_clearance_min_GHz",
        "group_velocity_abs_min_over_c", "bulk_sampling_shift_max_GHz",
    )
    missing += [f"config:{name}" for name in needed_thresholds if name not in cfg]
    kpoints = cfg.get("kx_fraction", [])
    if len(kpoints) != 3:
        missing.append("config:three prescribed kx_fraction values")
    required_runs = tuple(dict.fromkeys(FOURIER + WIDTH + (FINAL,)))
    rows = {}
    artifacts = {}
    for key in required_runs:
        runs = [r for r in data.get("runs", []) if (r.get("N"), r.get("cutoff")) == key]
        for k in kpoints:
            found = [row for run in runs for row in run.get("rows", [])
                     if isinstance(row.get("kx_fraction"), (int, float)) and abs(row["kx_fraction"]-k) < 1e-12]
            token = (key, k)
            label = f"N{key[0]} R{key[1]} k={k:.12g}"
            if len(found) != 1:
                missing.append(f"row:{label} (found {len(found)})")
                continue
            row = rows[token] = found[0]
            try:
                path = (root/row["vectors_file"]).resolve()
                if not path.is_relative_to(root):
                    raise ValueError("vector artifact lies outside this experiment directory")
                with np.load(path, allow_pickle=False) as saved:
                    ids = np.asarray(saved["indices"])
                    vectors = np.asarray(saved["vectors"], dtype=np.complex128)
                if (ids.ndim != 2 or ids.shape[1] != 2 or len(ids) == 0
                        or not np.isfinite(ids).all() or not np.equal(ids, np.rint(ids)).all()
                        or len(np.unique(ids, axis=0)) != len(ids)):
                    raise ValueError("invalid Fourier-index array")
                if (vectors.shape != (len(ids), len(row["modes"]))
                        or not np.isfinite(vectors).all()
                        or np.any(np.linalg.norm(vectors, axis=0) <= 0)):
                    raise ValueError("vectors do not match the recorded in-gap mode columns")
                if not np.isfinite(row["bulk_sampling_shift_GHz"]) or row["bulk_sampling_shift_GHz"] < 0:
                    raise ValueError("invalid transverse bulk-sampling shift")
                artifacts[token] = (ids.astype(np.int64), vectors)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                artifact_errors.append(f"{label}: {type(exc).__name__}: {exc}")

    signatures = {}

    def mode_at(key, k, wall):
        row = rows[(key, k)]
        eligible = [(i, m) for i, m in enumerate(row["modes"])
                    if m.get("dominant_wall") == wall and m.get("projected_bulk_clearance_GHz", 0) > 0]
        if len(eligible) != 1:
            return None, f"N{key[0]} R{key[1]} has {len(eligible)} eligible in-gap modes for wall {wall}"
        return eligible[0], None

    def basis_overlap(key1, key2, k, selected):
        ids1, v1 = artifacts[(key1, k)]
        ids2, v2 = artifacts[(key2, k)]
        return coefficient_overlap(ids1, v1[:, selected[key1][0]], ids2, v2[:, selected[key2][0]])

    def signature(key, k, wall, index):
        token = (key, k, wall, index)
        if token not in signatures:
            ids, vectors = artifacts[(key, k)]
            signatures[token] = local_field_signature(
                ids, vectors[:, index], key[0], wall,
                halfwidth=cfg["local_field_window_halfwidth_a"], nx=96, ny=257,
            )
        return signatures[token]

    records = []
    numeric_names = (
        "frequency_GHz", "group_velocity_over_c", "cutoff_shift_GHz",
        "final_width_cutoff_shift_GHz", "previous_cutoff_shift_GHz", "width_shift_GHz",
        "mixed_correction_difference_GHz", "effective_width_relative_change",
        "minimum_basis_overlap_squared", "minimum_width_overlap_squared",
        "remote_core_ratio", "bulk_clearance_GHz", "error_budget_GHz",
    )
    config_complete = not any(value.startswith("config:") for value in missing)
    for k in kpoints:
        for wall in (0, 1):
            record = {"kx_fraction": k, "wall": wall, **{key: None for key in numeric_names},
                      "gates": {}, "passed": False, "matching_notes": []}
            records.append(record)
            available = all((key, k) in rows and (key, k) in artifacts for key in required_runs)
            record["gates"]["required_evidence_available"] = available and config_complete
            if not available or not config_complete:
                record["matching_notes"].append("A required row, vector artifact or configuration field is missing/invalid.")
                continue
            selected = {}
            for key in required_runs:
                candidate, problem = mode_at(key, k, wall)
                if problem:
                    record["matching_notes"].append(problem)
                else:
                    selected[key] = candidate
            record["gates"]["unique_same_wall_in_gap_match"] = len(selected) == len(required_runs)
            if len(selected) != len(required_runs):
                continue
            try:
                mode = lambda key: selected[key][1]
                freq = lambda key: float(mode(key)["frequency_GHz"])
                f28, f24, f20 = freq((6, 28)), freq((6, 24)), freq((6, 20))
                finalf28, finalf24 = freq(FINAL), freq((12, 24))
                cut = abs(f28-f24)
                previous_cut = abs(f24-f20)
                final_cut = abs(finalf28-finalf24)
                width = abs(freq((12, 24))-freq((8, 24)))
                mixed = abs((finalf28-finalf24)-(f28-f24))
                efinal = float(mode((12, 24))["effective_width_a"])
                if not np.isfinite(efinal) or efinal <= 0:
                    raise ValueError("invalid effective width")
                effective_change = abs(efinal-float(mode((8, 24))["effective_width_a"]))/efinal
                bpairs = list(zip(FOURIER, FOURIER[1:])) + [((12, 24), FINAL)]
                overlaps = [basis_overlap(a, b, k, selected) for a, b in bpairs]
                width_overlaps = [float(abs(np.vdot(signature(a, k, wall, selected[a][0]),
                                                       signature(b, k, wall, selected[b][0])))**2)
                                  for a, b in zip(WIDTH, WIDTH[1:])]
                remote = [float(mode((12, 24))[f"remote_core_density_ratio_{side}"]) for side in ("left", "right")]
                oldremote = [float(mode((8, 24))[f"remote_core_density_ratio_{side}"]) for side in ("left", "right")]
                sampling = max(float(rows[(key, k)]["bulk_sampling_shift_GHz"]) for key in required_runs)
                clearance = float(mode(FINAL)["projected_bulk_clearance_GHz"])
                velocity = float(mode(FINAL)["group_velocity_over_c"])
                budget = final_cut+width+mixed+sampling
                record.update(frequency_GHz=finalf28, group_velocity_over_c=velocity,
                              cutoff_shift_GHz=cut, final_width_cutoff_shift_GHz=final_cut,
                              previous_cutoff_shift_GHz=previous_cut, width_shift_GHz=width,
                              mixed_correction_difference_GHz=mixed,
                              effective_width_relative_change=effective_change,
                              minimum_basis_overlap_squared=min(overlaps),
                              minimum_width_overlap_squared=min(width_overlaps),
                              remote_core_ratio=max(remote), bulk_clearance_GHz=clearance,
                              error_budget_GHz=budget, bulk_sampling_shift_GHz=sampling,
                              remote_core_ratio_left=remote[0], remote_core_ratio_right=remote[1],
                              previous_remote_core_ratio_left=oldremote[0], previous_remote_core_ratio_right=oldremote[1],
                              basis_overlap_squared=overlaps, width_overlap_squared=width_overlaps,
                              eigen_indices_by_cutoff=[mode(key)["eigen_index"] for key in FOURIER],
                              cutoff_signed_changes_GHz=[freq(b)-freq(a) for a, b in zip(FOURIER, FOURIER[1:])],
                              effective_width_a=efinal,
                              effective_width_relative_change_definition="abs(W_N12_R24-W_N8_R24)/W_N12_R24")
                finite = all(np.isfinite(record[key]) for key in numeric_names)
                ranks = [mode(key)["eigen_index"] for key in FOURIER]
                rank_ok = len(set(ranks)) == 1 and mode((12, 24))["eigen_index"] == mode(FINAL)["eigen_index"]
                # There is exactly one eligible mode per wall. No alternative
                # eligible match has been discarded to manufacture a pass.
                minimum_margin = min(overlaps+width_overlaps)
                record["minimum_match_runner_up_margin"] = minimum_margin
                record["matching_notes"].append("Exactly one in-gap mode per wall in every row; no eligible runner-up. Overlap is not a frequency-only assignment.")
                record["gates"].update({
                    "finite_metrics": finite,
                    "basis_rank_consistent": rank_ok,
                    "basis_overlap": min(overlaps) >= cfg["basis_match_overlap_squared_min"],
                    "width_local_field_overlap": min(width_overlaps) >= cfg["local_field_overlap_squared_min"],
                    "unambiguous_match_margin": minimum_margin >= cfg["match_runner_up_margin_min"],
                    "cutoff_shift_N6": cut <= cfg["cutoff_final_shift_max_GHz"],
                    "cutoff_shift_N12": final_cut <= cfg["cutoff_final_shift_max_GHz"],
                    "cutoff_shift_contracts": cut <= previous_cut+cfg["cutoff_shift_contraction_slack_GHz"],
                    "width_frequency_shift": width <= cfg["width_final_shift_max_GHz"],
                    "mixed_correction_consistency": mixed <= cfg["mixed_correction_difference_max_GHz"],
                    "effective_width_stability": effective_change <= cfg["effective_width_relative_change_max"],
                    "remote_left_small": remote[0] <= cfg["remote_core_density_ratio_max"],
                    "remote_right_small": remote[1] <= cfg["remote_core_density_ratio_max"],
                    "remote_left_decreases": remote[0] <= oldremote[0]+cfg["remote_ratio_decrease_floor"],
                    "remote_right_decreases": remote[1] <= oldremote[1]+cfg["remote_ratio_decrease_floor"],
                    "bulk_sampling_converged": sampling <= cfg["bulk_sampling_shift_max_GHz"],
                    "bulk_clearance_minimum": clearance >= cfg["bulk_clearance_min_GHz"],
                    "bulk_clearance_exceeds_measured_error_budget": clearance > budget,
                    "nonzero_longitudinal_group_velocity": abs(velocity) >= cfg["group_velocity_abs_min_over_c"],
                })
                record["passed"] = all(record["gates"].values())
            except (KeyError, ValueError, TypeError, IndexError) as exc:
                message = f"wall {wall}, k={k:.12g}: {type(exc).__name__}: {exc}"
                artifact_errors.append(message)
                record["matching_notes"].append(message)
                record["gates"]["valid_metric_evidence"] = False

    for record in records:
        record["failed_checks"] = [name for name, passed in record["gates"].items() if not passed]
    mode_walls = [wall for wall in (0, 1) if len(kpoints) == 3
                  and all(any(r["wall"] == wall and r["kx_fraction"] == k and r["passed"] for r in records) for k in kpoints)]
    complete = not missing and not artifact_errors
    supported = mode_walls if controls_pass and complete else []
    status = "incomplete" if not complete else "supported" if supported else "inconclusive"
    reason = {
        "incomplete": "Required saved rows, artifacts, configuration or independent controls are incomplete/invalid.",
        "supported": "At least one interface termination passes all prescribed k points and all independent controls under the frozen v2 criteria.",
        "inconclusive": "No interface termination passes every prescribed k point together with all independent controls; failed checks are retained.",
    }[status]
    return {
        "status": status, "supported_walls": supported, "mode_supported_walls": mode_walls,
        "modes": records, "all_gates_pass": bool(complete and controls_pass and len(records) == 6 and all(r["passed"] for r in records)),
        "controls_pass": bool(controls_pass), "control_gates": control_gates,
        "failed_controls": [name for name, passed in control_gates.items() if not passed],
        "missing_evidence": missing, "artifact_errors": artifact_errors, "reason": reason,
        "limits": "Finite-basis, sampled-projection, ideal lossless 2D straight-interface evidence. No continuum error bound, protected bend transport, slab loss, fabrication or communications certificate. V1 remains inconclusive under its original strip criterion.",
    }
