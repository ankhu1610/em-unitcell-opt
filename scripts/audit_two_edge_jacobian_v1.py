"""Preflight or run the frozen Case2 A1 derivative audit in an isolated directory."""
import argparse
import os
from pathlib import Path
import sys
from time import monotonic
import traceback

import recover_two_edge_case1_v1 as frozen
from two_edge_recovery_awake import keep_awake

import numpy as np

from invdes.inverse.edge_jacobian_v1 import EdgeJacobian

# The legacy sensitivity import sets thread environment variables after NumPy loads.
os.environ.update(frozen.THREAD_ENV)

ROOT = frozen.ROOT
PLAN = ROOT / "results/two_edge_jacobian_plan_20261113/protocol.json"
READINESS = ROOT / "results/two_edge_validation_final_20261113/baseline_readiness.json"
OUTPUT = ROOT / "results/two_edge_jacobian_audit_20261113_v1"
LOCK = ROOT / "results/two_edge_recovery_locks/two_edge_jacobian_v1.lock"
STEPS = (.001, .0005, .00025)
INDICES = [190, 90]
DEADLINE_SECONDS = 3600
CONFIG = ROOT / "configs/pure_pwe_math_inverse_v1.json"


def check_sources(hashes):
    changed = frozen.changed_files(hashes)
    if changed:
        raise RuntimeError(f"A1 input or implementation hashes changed: {changed}")


def preflight():
    pinned = {
        str(PLAN): "5e0fa671ce7457fe0b1a0ae8533ab96021b2c3fd3fdaf5a1c9f2c25975044e96",
        str(READINESS): "2dbd0e54f002c2ea535186d82c3482dac5c41773bb4785bdbe95e144c8e66da5",
        str(CONFIG): "8db5035a0a10b5fef5e22bc2cff9460e4491e5070d7b3ef339d657d183e1b13c",
    }
    check_sources(pinned)
    plan = frozen.read_json(PLAN)
    gate = frozen.read_json(READINESS)
    if (gate["ready"] is not True or gate["all_four_cases_recomputed_and_passed"] is not True
            or gate["berry_status"] != "bulk_valley_screen_pass" or gate["berry_checks_passed"] != 13
            or {row["id"] for row in gate["case_results"]} != {f"atlas_target_{i:02}" for i in range(4)}
            or any(row["internal_error_M20_GHz"] > .01 or max(row["edge_errors_M25_GHz"]) > .05
                   or max(row["edge_empirical_guards_GHz"]) > .05 for row in gate["case_results"])):
        raise ValueError("All-four baseline readiness gate failed")
    baseline = {name: row["expected_sha256"] for name, row in gate["verification_details"].items()}
    archives = plan["evidence"]["archived_evaluations"]
    hashes = {**pinned, **baseline, **{str(ROOT / p): v for p, v in plan["provenance_sha256"].items()}}
    hashes.update({str(ROOT / row["path"]): row["sha256"] for row in archives})
    implementation = {str(p): frozen.digest(p) for p in (
        Path(__file__).resolve(), ROOT / "src/invdes/inverse/edge_jacobian_v1.py",
        ROOT / "src/invdes/inverse/edge_target_analytic_v1.py",
    )}
    check_sources({**hashes, **implementation})
    frozen.require_original_worker_finished()
    config = frozen.read_json(CONFIG)
    fingerprint = hashes[str(frozen.ORIGINAL / "manifest.json")]
    validator = frozen.RecoveryQuadratureForward(config, OUTPUT, fingerprint, device="cuda")
    verified = {}
    for entry in archives:
        path = ROOT / entry["path"]
        record = frozen.read_json(path)
        frozen.validate_record(validator, record, path)
        result = record["result"]
        if (result["cutoff"] != 20 or result["normalized_x"] != entry["normalized_x"]
                or result["identity_hash"] != entry["identity_hash"]):
            raise ValueError(f"Archived Case2 record differs from the frozen plan: {path}")
        verified[entry["path"]] = result
    groups = plan["evidence"]["all_case2_archived_bases_and_forward_probes"]
    selected = plan["evidence"]["selected_derivative_gate_bases"]
    if (len(groups) != 4 or len(verified) != 13
            or [row["evidence"] for row in selected] != [groups[0], groups[-1]]
            or tuple(plan["derivative_gate"]["central_normalized_steps"]) != STEPS
            or plan["evidence"]["archived_active_edge_indices_all"] != INDICES):
        raise ValueError("Frozen A1 evidence roster disagrees with the derivative protocol")
    for group in groups:
        base = verified[group["base"]["path"]]
        if len(group["probes"]) != 2 or [probe["axis"] for probe in group["probes"]] != [0, 1]:
            raise ValueError("Each frozen base must have its two ordered forward probes")
        for probe in group["probes"]:
            x = np.array(base["normalized_x"])
            x[probe["axis"]] += STEPS[0]
            result = verified[probe["record"]["path"]]
            if (probe["h_normalized"] != STEPS[0] or result["normalized_x"] != x.tolist()
                    or probe["record"]["sha256"] != hashes[str(ROOT / probe["record"]["path"])]):
                raise ValueError("Frozen forward probe is inconsistent")
    return config, groups, verified, hashes, implementation


def branch_reliable(result, config):
    return (
        result["checks"]["edge_indices"] == INDICES and result["gradient_reliable"]
        and min(result["checks"]["edge_uniqueness_margins_GHz"]) > config["near_tied_edge_tolerance_GHz"]
        and min(result["checks"]["active_mode_relative_separations"]) > config["near_degenerate_relative_separation"]
    )


def component_gate(left, right):
    left, right = np.asarray(left), np.asarray(right)
    error = abs(left - right)
    bound = .05 + .002 * np.maximum(abs(left), abs(right))
    return {"absolute_error": error.tolist(), "bound": bound.tolist(), "passes": bool(np.all(error <= bound))}


def fixed_comparison(callback, result, config):
    fixed = callback.fixed_edges(result["normalized_x"], INDICES)
    archived = frozen.edges(result)
    error = abs(np.asarray(fixed["edges_GHz"]) - archived)
    return {
        "x": result["normalized_x"], "identity_hash": result["identity_hash"], "fixed": fixed,
        "global_edges_GHz": archived.tolist(), "absolute_error_GHz": error.tolist(),
        "passes": bool(np.all(error <= 1e-5) and branch_reliable(result, config)
                       and fixed_branch(fixed, config)),
    }


def fixed_branch(fixed, config):
    frequencies = np.asarray(fixed["frequencies_at_active_k_GHz"])
    margins = [frequencies[0, 0] - frequencies[1, 0], frequencies[0, 1] - frequencies[1, 1]]
    return (min(fixed["active_mode_relative_separations"]) > config["near_degenerate_relative_separation"]
            and min(margins) > config["near_tied_edge_tolerance_GHz"])


def central_checks(callback, base, analytic, config):
    x = np.asarray(base["normalized_x"])
    estimates = []
    for step in STEPS:
        matrix, probes = np.empty((2, 2)), []
        for axis, delta in enumerate(np.eye(2) * step):
            plus = callback.fixed_edges(x + delta, INDICES)
            minus = callback.fixed_edges(x - delta, INDICES)
            matrix[:, axis] = (np.array(plus["edges_GHz"]) - minus["edges_GHz"]) / (2 * step)
            probes.append({"axis": axis, "plus": plus, "minus": minus,
                           "fixed_branch_reliable": fixed_branch(plus, config) and fixed_branch(minus, config)})
        estimates.append({"h_normalized": step, "central": matrix.tolist(), "probes": probes,
                          "analytic_comparison": component_gate(analytic, matrix)})
    mutual = component_gate(estimates[1]["central"], estimates[2]["central"])
    passed = (mutual["passes"] and all(row["analytic_comparison"]["passes"] for row in estimates[1:])
              and all(probe["fixed_branch_reliable"] for row in estimates for probe in row["probes"]))
    return {"estimates": estimates, "two_small_steps_consistency": mutual, "passes": passed,
            "coverage": "These perturbations compare the two frozen k points. Global extrema are measured only for archived and new full paths."}


def audit(output, manifest, config, groups, verified, deadline):
    archive_fingerprint = next(iter(verified.values()))["scientific_fingerprint"]
    archived_forward = frozen.RecoveryQuadratureForward(config, output, archive_fingerprint, deadline_check=deadline)
    forward = frozen.RecoveryQuadratureForward(config, output, manifest["checkpoint_fingerprint"],
                                                device="cuda", deadline_check=deadline)
    callback = EdgeJacobian(archived_forward)
    all_fixed = []
    for group in groups:
        base = fixed_comparison(callback, verified[group["base"]["path"]], config)
        probes = []
        for probe in group["probes"]:
            row = fixed_comparison(callback, verified[probe["record"]["path"]], config)
            secant = (np.asarray(row["global_edges_GHz"]) - base["global_edges_GHz"]) / STEPS[0]
            probes.append({**row, "axis": probe["axis"], "archived_forward_secant": secant.tolist()})
        all_fixed.append({"base": base, "probes": probes})
    if not all(group["base"]["passes"] and all(row["passes"] for row in group["probes"]) for group in all_fixed):
        frozen.atomic_json_retry(output / "fixed_k.json", {"archived": all_fixed})
        raise ValueError("Archived fixed-k versus global comparison or branch check failed")
    derivative = []
    for group in (groups[0], groups[-1]):
        base = verified[group["base"]["path"]]
        info = callback(base)
        checked = central_checks(callback, base, info["jacobian_GHz_per_normalized_x"], config)
        derivative.append({"x": base["normalized_x"], "analytic": info, "fixed_k_central": checked})
    frozen.atomic_json_retry(output / "fixed_k.json", {"archived": all_fixed, "derivative": derivative})
    if not all(row["analytic"]["reliable"] and row["fixed_k_central"]["passes"] for row in derivative):
        raise ValueError("Predeclared fixed-k derivative check failed")
    group = groups[0]
    base = verified[group["base"]["path"]]
    x = np.asarray(base["normalized_x"])
    matrix, negatives = np.empty((2, 2)), []
    for probe in group["probes"]:
        axis = probe["axis"]
        point = x.copy()
        point[axis] -= STEPS[0]
        deadline()
        negative = forward.evaluate(point, cutoff=20)
        positive = verified[probe["record"]["path"]]
        matrix[:, axis] = (frozen.edges(positive) - frozen.edges(negative)) / (2 * STEPS[0])
        negatives.append({
            "axis": axis, "x": point.tolist(), "path": negative["evaluation_path"],
            "sha256": frozen.digest(negative["evaluation_path"]), "edges_GHz": frozen.edges(negative).tolist(),
            "active_indices": negative["checks"]["edge_indices"], "reliable": branch_reliable(negative, config),
            "cached": negative["cached"], "resumed_point_count": negative["resumed_point_count"],
        })
    comparison = component_gate(derivative[0]["analytic"]["jacobian_GHz_per_normalized_x"], matrix)
    passed = comparison["passes"] and all(row["reliable"] for row in negatives)
    return {"passed": passed, "fixed_k": all_fixed, "derivative": derivative,
            "first_base_global_central": {"central": matrix.tolist(), "comparison": comparison,
                                          "negative_full_paths": negatives}}


def make_manifest(config, hashes, implementation):
    identity = {"protocol": "case2_two_edge_jacobian_audit_v1", "config": config, "source_hashes": hashes,
                "implementation_hashes": implementation}
    return {**identity, "checkpoint_fingerprint": frozen.checksum(identity), "status": "running", "passed": False}


def deadline_for(start):
    def deadline():
        if monotonic() - start >= DEADLINE_SECONDS:
            raise TimeoutError("A1 attempt reached the 60-minute deadline")
    return deadline


def execute(output, manifest, work, *, resume=False):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("A1 full-path verification requires the historical CUDA backend")
    if resume:
        previous = frozen.read_json(output / "manifest.json")
        if (previous["checkpoint_fingerprint"] != manifest["checkpoint_fingerprint"]
                or previous["status"] == "complete"):
            raise ValueError("Recovery requires identical provenance and an unfinished A1 audit")
        manifest["resumed_from_manifest_sha256"] = frozen.digest(output / "manifest.json")
    else:
        output.mkdir(parents=True, exist_ok=False)
    start = monotonic()
    manifest["awake_execution_state"] = {}
    try:
        with keep_awake(DEADLINE_SECONDS, state=manifest["awake_execution_state"]):
            frozen.atomic_json_retry(output / "manifest.json", manifest)
            result = work(deadline_for(start))
        check_sources({**manifest["source_hashes"], **manifest["implementation_hashes"]})
        frozen.atomic_json_retry(output / "result.json", result)
        manifest.update(status="complete", passed=result["passed"], result_sha256=frozen.digest(output / "result.json"))
    except Exception as exc:
        manifest.update(status="failed", passed=False, error=str(exc), traceback=traceback.format_exc())
        if getattr(exc, "recovery_temp_path", None):
            manifest["recovery_temp_path"] = exc.recovery_temp_path
        raise
    finally:
        manifest["wall_seconds"] = monotonic() - start
        active_error = sys.exc_info()[1]
        try:
            frozen.atomic_json_retry(output / "manifest.json", manifest)
        except OSError as write_error:
            if active_error is None:
                raise
            active_error.add_note(f"Could not persist the A1 manifest: {write_error!r}")
    return result["passed"]


def main():
    parser = argparse.ArgumentParser()
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--run", action="store_true")
    operation.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config, groups, verified, hashes, implementation = preflight()
    if not args.run and not args.resume:
        print(f"A1 preflight passed: {len(verified)} Case2 M20 records and {len(hashes)} source hashes verified.")
        return
    with frozen.case_lock(LOCK):
        manifest = make_manifest(config, hashes, implementation)
        def work(deadline):
            return audit(OUTPUT, manifest, config, groups, verified, deadline)
        if not execute(OUTPUT, manifest, work, resume=args.resume):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
