"""Independently audit a completed atlas pilot using saved evidence only.

No PWE evaluation or COMSOL execution occurs. Solver replay uses a lookup of
already-validated records. The sole output is a new derived audit JSON file.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import LinearNDInterpolator, RBFInterpolator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT/"scripts"))

from invdes.inverse.atlas_pilot_v1 import CONTROL_KEYS
from invdes.inverse.math_inverse_experiment import independent_assessment
from invdes.inverse.physics_trust_region import solve_gap_target
from invdes.inverse.quadrature_forward import QuadratureForward

MODEL_NAMES = ("frozen_rbf", "linear_tail_rbf", "piecewise_linear")
ARMS = ("baseline", "improved")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def numeric(value, label):
    require(isinstance(value, (float, int)) and not isinstance(value, bool)
            and np.isfinite(value) and value >= 0, f"Invalid {label}")
    return float(value)


def same(actual, expected, label, *, atol=1e-9):
    """Compare reproduced numerical artifacts while keeping structure exact."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and set(actual) == set(expected), f"{label}: fields differ")
        for key in expected:
            same(actual[key], expected[key], f"{label}/{key}", atol=atol)
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), f"{label}: length differs")
        for i, (a, b) in enumerate(zip(actual, expected)):
            same(a, b, f"{label}/{i}", atol=atol)
    elif isinstance(expected, float):
        require(isinstance(actual, (float, int)) and np.isfinite(actual)
                and np.isclose(actual, expected, rtol=1e-12, atol=atol), f"{label}: numeric mismatch")
    else:
        require(actual == expected, f"{label}: value differs")


class Evidence:
    def __init__(self):
        self.hashes = {}

    def read(self, path):
        path = Path(path).resolve()
        raw = path.read_bytes()
        checksum = hashlib.sha256(raw).hexdigest()
        if str(path) in self.hashes:
            require(self.hashes[str(path)] == checksum, f"Evidence changed: {path}")
        self.hashes[str(path)] = checksum
        return json.loads(raw)

    def verify(self, hashes=None):
        for path, expected in (self.hashes if hashes is None else hashes).items():
            require(digest(path) == expected, f"Protected source changed: {path}")


def all_evaluations(folder, forward, fingerprint, evidence):
    folder = Path(folder).resolve()
    evaluator = QuadratureForward(forward, folder, fingerprint, device="cpu")
    values = {}
    inventory = sorted((folder/"evaluations").glob("*.json"))
    for path in inventory:
        record = evidence.read(path)
        identity = record["identity"]
        cutoff = identity["cutoff"]
        require(cutoff in (20, 25), "Unexpected numerical cutoff")
        x = np.array([float.fromhex(v) for v in identity["normalized_x_hex"]])
        expected = evaluator._identity(x, cutoff)
        key = evaluator._identity_hash(expected)
        require(path.stem == key and key not in values, "Checkpoint inventory/identity mismatch")
        evaluator._validate_checkpoint(record, expected, key, x,
                                       evaluator.sides_from_x(x), cutoff, path)
        require("result" in record, f"Incomplete checkpoint: {path}")
        values[key] = record["result"]
    require(inventory == sorted((folder/"evaluations").glob("*.json")), "Checkpoint inventory changed")
    return evaluator, values


def result_at(evaluator, values, x, cutoff):
    x = np.asarray(x, dtype=float)
    key = evaluator._identity_hash(evaluator._identity(x, cutoff))
    require(key in values, "Required geometry/cutoff checkpoint missing")
    return values[key]


def band_label(plan_row, value):
    f = np.asarray(value["frequencies_GHz"], dtype=float)
    lower, upper = float(f[:, 0].max()), float(f[:, 1].min())
    return dict(id=plan_row["id"], split=plan_row["split"], normalized_x=value["normalized_x"],
                sides_um=value["sides_um"], gap_GHz=upper-lower,
                lower_edge_GHz=lower, upper_edge_GHz=upper, mid_GHz=(lower+upper)/2,
                evaluation_path=value["evaluation_path"], evaluation_key=value["evaluation_key"],
                elapsed_seconds=value["elapsed_seconds"], cutoff=value["cutoff"])


def fit(name, rows):
    require(name in MODEL_NAMES, "Unknown candidate model")
    require(all(r["split"] in ("existing", "development") for r in rows), "Test label entered fit")
    x = np.asarray([r["normalized_x"] for r in rows], dtype=float)
    y = np.asarray([r["gap_GHz"] for r in rows], dtype=float)
    if name == "piecewise_linear":
        return LinearNDInterpolator(x, y, fill_value=np.nan)
    return RBFInterpolator(x, y, kernel="thin_plate_spline", smoothing=.02,
                           degree=-1 if name == "frozen_rbf" else 1)


def selection(training):
    summaries = []
    for name in MODEL_NAMES:
        records, errors = [], []
        for i, row in enumerate(training):
            pred = float(fit(name, training[:i]+training[i+1:])([row["normalized_x"]])[0])
            error = pred-row["gap_GHz"] if np.isfinite(pred) else None
            if error is not None:
                errors.append(error)
            records.append(dict(id=row["id"], prediction_GHz=pred if np.isfinite(pred) else None,
                                error_GHz=error, abstained=error is None))
        absolute = np.abs(errors)
        summaries.append(dict(name=name, total_count=len(training),
                              within_tolerance_count=int(np.sum(absolute <= .05)),
                              abstention_count=len(training)-len(errors),
                              MAE_GHz=float(absolute.mean()) if len(errors) else None,
                              max_absolute_GHz=float(absolute.max()) if len(errors) else None,
                              holdouts=records))
    ranked = sorted(summaries, key=lambda r:(-r["within_tolerance_count"],
                    r["MAE_GHz"] if r["MAE_GHz"] is not None else float("inf"), MODEL_NAMES.index(r["name"])))
    return dict(selected_model=ranked[0]["name"], models=summaries,
                selection_rule="Maximize count of all geometry holdouts within0.05GHz (abstentions fail); then finite MAE; then fixed model order.",
                test_labels_used=False, training_rows_sha256=json_hash(training))


def proposal(model, target, size):
    axis = np.linspace(0., 1., size)
    grid = np.asarray([(x,y) for x in axis for y in axis])
    values = np.asarray(model(grid), dtype=float)
    require(np.isfinite(values).any(), "No finite proposal")
    residual = np.where(np.isfinite(values), np.abs(values-target), np.inf)
    index = int(np.argmin(residual))
    return dict(normalized_x=grid[index].tolist(), prediction_GHz=float(values[index]),
                residual_GHz=float(residual[index]), grid_size=size)


def metrics(rows, tolerance):
    finite = [r["error_GHz"] for r in rows if r["error_GHz"] is not None]
    e = np.asarray(finite, dtype=float)
    count = len(rows)
    good = int(np.sum(np.abs(e) <= tolerance))
    return dict(count=count, finite_count=len(finite), abstention_count=count-len(finite),
                MAE_GHz=float(np.abs(e).mean()) if len(e) else None,
                RMSE_GHz=float(np.sqrt(np.mean(e**2))) if len(e) else None,
                max_absolute_GHz=float(np.abs(e).max()) if len(e) else None,
                within_tolerance_count=good, fraction_within_tolerance=good/count if count else None)


def audit_case(case_out, spec, protocol, fingerprint, freeze_hash, evidence):
    forward, tolerance = protocol["effective_forward_config"], protocol["acceptance_tolerance_GHz"]
    case_fp = json_hash(dict(protocol=fingerprint, arm=spec["arm"], target_index=spec["target_index"]))
    manifest = evidence.read(case_out/"manifest.json")
    expected = dict(protocol_fingerprint=fingerprint, case_fingerprint=case_fp,
                    effective_forward_config=forward, spec=spec, model_freeze_sha256=freeze_hash)
    require(manifest == expected, "Case manifest differs from frozen protocol")
    evaluator, values = all_evaluations(case_out, forward, case_fp, evidence)
    result = evidence.read(case_out/"result.json")
    require(result.get("payload_sha256") == json_hash({k:v for k,v in result.items() if k != "payload_sha256"}),
            "Case result checksum mismatch")
    require(all(result.get(k) == v for k,v in spec.items()), "Case specification mismatch")
    require(result["model_freeze_sha256"] == freeze_hash, "Case model hash mismatch")
    used = set()
    for stored in result["evaluation_calls"]+[result["M20_result"], result["M25_result"]]:
        actual = result_at(evaluator, values, stored["normalized_x"], stored["cutoff"])
        require(all(stored.get(k) == v for k,v in actual.items() if k != "cached"), "Case record differs from checkpoint")
        require(isinstance(stored.get("cached"), bool), "Missing cache provenance")
        numeric(stored["call_elapsed_seconds"], "call elapsed time")
        used.add(actual["evaluation_key"])
    require(used == set(values), "Unreferenced or missing benchmark checkpoint")
    cursor = 0
    calls = result["evaluation_calls"]
    def replay(x):
        nonlocal cursor
        require(cursor < len(calls), "Missing search-call evidence")
        value = calls[cursor]
        require(value["cutoff"] == 20 and np.array_equal(value["normalized_x"], x), "Search geometry/cutoff replay differs")
        cursor += 1
        return value
    search = solve_gap_target(replay, spec["target_gap_GHz"], spec["proposal"]["normalized_x"], tolerance_ghz=.01,
                              **{k:forward["trust_region"][k] for k in CONTROL_KEYS})
    require(cursor == len(calls) and search == result["search"], "Optimizer trace replay differs")
    m20, m25 = result["M20_result"], result["M25_result"]
    require(m20["cutoff"] == 20 and m25["cutoff"] == 25, "Final check cutoffs differ")
    require(search["x"] == m20["normalized_x"], "Final check does not match returned geometry")
    assessment = independent_assessment(m20, m25, spec["target_gap_GHz"], tolerance)
    success = bool(search["matched"] and assessment["matches_at_M25"] and assessment["passes_empirical_refinement_guard"])
    outcome = "success" if success else ("unresolved_local_search" if not search["matched"] else "independent_refinement_failed")
    require(assessment == result["assessment"] and success is result["success"] and outcome == result["outcome"],
            "Final physics acceptance differs")
    fresh_count = sum(not r["cached"] for r in calls)
    cached_count = sum(r["cached"] for r in calls)
    require(result["fresh_M20_calls"] == fresh_count and result["cached_M20_calls"] == cached_count, "Incorrect cache-call counts")
    fresh = result["timing_is_uninterrupted_fresh_case"]
    require(isinstance(fresh, bool) and result["physics_acceptance_unchanged"] is True, "Invalid benchmark scope flags")
    if fresh:
        seen = set()
        for r in calls:
            key = r["evaluation_key"]
            require(r["cached"] is (key in seen), "Fresh-case cache provenance inconsistent")
            require(r["resumed_point_count"] == 0, "Resumed physics mislabeled fresh")
            seen.add(key)
        require(m25["cached"] is False and m25["resumed_point_count"] == 0, "Fresh verification was cached or resumed")
    elapsed = numeric(result["elapsed_seconds"], "case elapsed time")
    total = numeric(result["total_latency_seconds"], "case latency")
    require(total == elapsed+spec["proposal_seconds"], "Case timing arithmetic differs")
    physics_seconds = sum(v["elapsed_seconds"] for v in values.values())
    require(np.isclose(result["recorded_unique_solver_seconds"], physics_seconds, rtol=1e-12, atol=1e-8), "Cumulative physics time differs")
    call_seconds = sum(r["call_elapsed_seconds"] for r in calls)+m25["call_elapsed_seconds"]
    if fresh:
        # The case timer encloses every evaluator call. Solver-work timestamps
        # exclude some wrapper/cleanup work, so both are strict lower bounds
        # apart from floating-point summation. Resumes include earlier work
        # in checkpoint elapsed times and must not use the second bound.
        require(elapsed+1e-6 >= call_seconds, "Fresh case latency is shorter than its recorded calls")
        require(elapsed+1e-6 >= physics_seconds, "Fresh case latency is shorter than its solver work")
    return dict(case_id=spec["case_id"], arm=spec["arm"], target_index=spec["target_index"],
                target_gap_GHz=spec["target_gap_GHz"], success=success, outcome=outcome,
                search_status=search["status"], start_normalized=spec["proposal"]["normalized_x"],
                final_sides_um=m20["sides_um"], gap_M20_GHz=m20["gap_GHz"], gap_M25_GHz=m25["gap_GHz"],
                error_M25_GHz=assessment["error_M25_GHz"], error_plus_refinement_GHz=assessment["error_plus_refinement_GHz"],
                passes_empirical_refinement_guard=assessment["passes_empirical_refinement_guard"],
                fresh_M20_calls=fresh_count, cached_M20_calls=cached_count, total_M20_calls=len(calls),
                unique_M20_evaluations=sum(v["cutoff"] == 20 for v in values.values()),
                latency_seconds=total if fresh else None, resume_attempt_latency_seconds=None if fresh else total,
                recorded_unique_solver_seconds=physics_seconds, timing_is_uninterrupted_fresh_case=fresh,
                recorded_call_seconds=call_seconds,
                M25_elapsed_seconds=m25["elapsed_seconds"])


def audit(out):
    out = Path(out).resolve()
    require(not (out/"run.lock").exists(), "Wait for the pilot worker to release its lock")
    evidence = Evidence()
    protocol = evidence.read(out/"manifest.json")
    status = evidence.read(out/"status.json")
    fingerprint = json_hash(protocol)
    require(status["status"] == "complete" and status["phase"] == "complete", "Pilot has not completed")
    require(status["scientific_fingerprint"] == fingerprint and status["current"] is None, "Root protocol/status mismatch")
    require(protocol["version"] == "atlas_pilot_40_v1", "Unsupported pilot version")
    evidence.verify(protocol["source_hashes"])
    evidence.hashes.update(protocol["source_hashes"])
    config, forward = protocol["config"], protocol["effective_forward_config"]
    require(config == evidence.read(ROOT/"configs/atlas_pilot_40_v1.json"), "Pilot configuration changed")
    require(forward == evidence.read(ROOT/config["base_config"]), "Numerical configuration changed")
    require((ROOT/config["output_directory"]).resolve() == out, "Wrong pilot output directory")
    tolerance = protocol["acceptance_tolerance_GHz"]
    require(tolerance == .05 and forward["internal_tolerance_GHz"] == .01, "Acceptance tolerances changed")
    require(evidence.read(ROOT/forward["final_tolerance_source"])[forward["final_tolerance_key"]] == tolerance,
            "Reference final tolerance differs")
    require(config["candidate_models"] == list(MODEL_NAMES) and config["smoothing"] == .02, "Model family changed")
    require(protocol["runtime"]["dtype"] == "float64/complex128", "Wrong numerical dtype")
    analysis = evidence.read(ROOT/config["analysis_source"])
    plan = evidence.read(ROOT/config["sampling_plan"])
    old = evidence.read(ROOT/config["baseline_source"])
    plan_rows = plan["rows"]
    require(len(plan_rows) == 40 and len({r["id"] for r in plan_rows}) == 40, "Plan count/IDs differ")
    require(all(r["label_status"] == "not_generated" for r in plan_rows), "Immutable sampling plan was rewritten")
    for split in ("development", "test"):
        chosen = [r for r in plan_rows if r["split"] == split]
        require(len(chosen) == 20, "Wrong development/test split")
        require(sum(r["role"].startswith("boundary") for r in chosen) == 4, "Wrong boundary allocation")
    require(len({r["role"] for r in plan_rows if r["split"] == "test" and r["role"].startswith("interior")}) == 16,
            "Test strata differ")
    x = np.array([[float.fromhex(r["x1_hex"]), float.fromhex(r["x2_hex"])] for r in plan_rows])
    require(np.array_equal(x, np.array([[r["x1"],r["x2"]] for r in plan_rows])), "Hex/decimal coordinates differ")
    require(np.isfinite(x).all() and ((x >= 0)&(x <= 1)).all(), "Out-of-bounds plan")
    distance = np.linalg.norm(x[:,None]-x[None,:], axis=2)
    np.fill_diagonal(distance, np.inf)
    require(distance.min() >= .045, "New geometry separation violated")
    dataset_fp = json_hash(dict(pilot=fingerprint, scope="dataset"))
    evaluator, values = all_evaluations(out/"dataset", forward, dataset_fp, evidence)
    require(sum(v["cutoff"] == 20 for v in values.values()) == 40, "Expected 40 M20 dataset records")
    require(sum(v["cutoff"] == 25 for v in values.values()) == 8, "Expected eight M25 spot checks")
    freeze = evidence.read(out/"model_freeze.json")
    freeze_hash = digest(out/"model_freeze.json")
    require(freeze["protocol_fingerprint"] == fingerprint and freeze["test_labels_used"] is False, "Invalid model freeze")
    label_sets, used = {}, set()
    for split in ("development", "test"):
        labels = evidence.read(out/(split+"_labels.json"))
        require(labels["complete"] is True and len(labels["rows"]) == 20, "Incomplete label set")
        require(labels["model_freeze_sha256"] == (freeze_hash if split == "test" else None), "Label/freeze hash differs")
        expected = []
        for row in sorted((r for r in plan_rows if r["split"] == split), key=lambda r:r["id"]):
            value = result_at(evaluator, values, [row["x1"],row["x2"]], 20)
            # The immutable normalized coordinates are exact. The plan computes
            # interval widths by subtracting physical endpoints; the evaluator
            # scales multiplier widths first, producing at most roundoff here.
            require(np.allclose(value["sides_um"], [row["L1_um"], row["L2_um"]], rtol=0, atol=1e-12),
                    "Physical side lengths differ from plan")
            expected.append(band_label(row, value))
            used.add(value["evaluation_key"])
        require(labels["rows"] == expected, "Band-derived labels/provenance differ")
        label_sets[split] = labels["rows"]
    existing = [dict(id=r["id"], split="existing", normalized_x=[r["x1"],r["x2"]], gap_GHz=r["gap_GHz"])
                for r in analysis["datasets"]["pwe"]["rows"]]
    require(len(existing) == 64, "Expected 64 existing geometry groups")
    training = existing+[dict(id=r["id"],split="development",normalized_x=r["normalized_x"],gap_GHz=r["gap_GHz"])
                         for r in label_sets["development"]]
    baseline = [dict(id=f"B{i:03d}",split="existing",**r) for i,r in enumerate(old["source_observations"])]
    require(len(baseline) == 58 and freeze["training_rows"] == training and freeze["baseline_rows"] == baseline,
            "Training/baseline inventory differs")
    tx = np.asarray([r["normalized_x"] for r in training])
    separation = np.linalg.norm(tx[:,None]-tx[None,:], axis=2)
    np.fill_diagonal(separation, np.inf)
    require(separation.min() > 1e-8, "Training contains near-duplicate geometry groups")
    qx = np.asarray([r["normalized_x"] for r in label_sets["test"]])
    require(np.linalg.norm(tx[:,None]-qx[None,:], axis=2).min() > 1e-8, "Test geometry leaked into training")
    selected = selection(training)
    same(freeze["selected"], selected, "training-only model selection")
    fits = dict(baseline=fit("frozen_rbf",baseline), improved=fit(selected["selected_model"],training),
                existing64_linear_tail=fit("linear_tail_rbf",existing), augmented84_frozen_rbf=fit("frozen_rbf",training))
    test_plan = [r for r in plan_rows if r["split"] == "test"]
    predictions = {name:[dict(id=r["id"],prediction_GHz=float(model([[r["x1"],r["x2"]]])[0]))
                        for r in test_plan] for name,model in fits.items()}
    same(freeze["test_predictions"],predictions,"frozen test forecasts")
    schedule=[]
    for i,target in enumerate(config["benchmark_targets_GHz"]):
        for arm in (ARMS if i%2 == 0 else ARMS[::-1]):
            schedule.append(dict(case_id=f"target_{i:02d}_{arm}",target_index=i,target_gap_GHz=float(target),arm=arm))
    require(len(schedule) == 12 and protocol["benchmark_schedule"] == schedule, "Paired schedule differs")
    require(len(freeze["benchmark_starts"]) == len(schedule), "Benchmark-start count differs")
    for spec,base in zip(freeze["benchmark_starts"],schedule):
        require(all(spec[k] == v for k,v in base.items()), "Benchmark start order differs")
        same(spec["proposal"],proposal(fits[spec["arm"]],spec["target_gap_GHz"],config["selection_grid_size"]),"frozen proposal")
        numeric(spec["proposal_seconds"],"proposal time")
    spots=evidence.read(out/"spot_checks.json")
    planned_spots=sorted((r for r in plan_rows if r["proposed_M25_spot_check"]),key=lambda r:r["id"])
    require(spots["complete"] is True and len(spots["rows"]) == len(planned_spots) == 8, "Spot-check inventory differs")
    for row,expected_row in zip(spots["rows"],planned_spots):
        point=[expected_row["x1"],expected_row["x2"]]
        v20,v25=(result_at(evaluator,values,point,cutoff) for cutoff in (20,25))
        expected=dict(id=expected_row["id"],split=expected_row["split"],M20_gap_GHz=v20["gap_GHz"],M25_gap_GHz=v25["gap_GHz"],
                      cutoff_change_GHz=abs(v20["gap_GHz"]-v25["gap_GHz"]),M25_evaluation_path=v25["evaluation_path"],
                      M20_evaluation_path=v20["evaluation_path"],elapsed_seconds=v25["elapsed_seconds"])
        require(row == expected,"Spot-check result differs")
        used.add(v25["evaluation_key"])
    require(used == set(values),"Unexpected dataset checkpoint")
    lookup={r["id"]:r for r in label_sets["test"]}
    holdout_rows=[]
    for row in test_plan:
        actual=lookup[row["id"]]
        forecast={name:next(p["prediction_GHz"] for p in freeze["test_predictions"][name] if p["id"] == row["id"])
                  for name in fits}
        holdout_rows.append(dict(id=row["id"],role=row["role"],normalized_x=actual["normalized_x"],actual_gap_GHz=actual["gap_GHz"],
                                 predictions={name:dict(prediction_GHz=p,error_GHz=p-actual["gap_GHz"]) for name,p in forecast.items()}))
    holdout_models={name:{group:metrics([r["predictions"][name] for r in holdout_rows
                                       if group == "all" or r["role"].startswith(group)],tolerance)
                          for group in ("all","interior","boundary")} for name in fits}
    case_dirs=sorted(p.name for p in (out/"benchmark").iterdir() if p.is_dir())
    require(case_dirs == sorted(s["case_id"] for s in schedule),"Unexpected benchmark case directories")
    cases=[audit_case(out/"benchmark"/spec["case_id"],spec,protocol,fingerprint,freeze_hash,evidence)
           for spec in freeze["benchmark_starts"]]
    pairs=[]
    for i,target in enumerate(config["benchmark_targets_GHz"]):
        pair={arm:next(c for c in cases if c["target_index"] == i and c["arm"] == arm) for arm in ARMS}
        both=all(c["success"] for c in pair.values())
        eligible=both and all(c["timing_is_uninterrupted_fresh_case"] for c in pair.values())
        b,n=pair["baseline"],pair["improved"]
        require(not eligible or n["latency_seconds"] > 0,"Nonpositive timing denominator")
        pairs.append(dict(target_index=i,target_gap_GHz=float(target),**pair,both_success=both,
                          eligible_for_speed_comparison=eligible,
                          speedup_baseline_over_improved=b["latency_seconds"]/n["latency_seconds"] if eligible else None,
                          saved_latency_seconds=b["latency_seconds"]-n["latency_seconds"] if eligible else None,
                          M20_call_reduction=b["total_M20_calls"]-n["total_M20_calls"]))
    eligible=[p for p in pairs if p["eligible_for_speed_comparison"]]
    aggregate=(sum(p["baseline"]["latency_seconds"] for p in eligible)/sum(p["improved"]["latency_seconds"] for p in eligible)) if eligible else None
    comparison=dict(baseline_successes=sum(c["success"] for c in cases if c["arm"] == "baseline"),
                    improved_successes=sum(c["success"] for c in cases if c["arm"] == "improved"),
                    paired_target_count=len(pairs),eligible_speed_pairs=len(eligible),
                    median_speedup=float(np.median([p["speedup_baseline_over_improved"] for p in eligible])) if eligible else None,
                    aggregate_speedup=aggregate,
                    mean_saved_seconds_per_eligible_pair=float(np.mean([p["saved_latency_seconds"] for p in eligible])) if eligible else None,
                    baseline_total_M20_calls=sum(c["total_M20_calls"] for c in cases if c["arm"] == "baseline"),
                    improved_total_M20_calls=sum(c["total_M20_calls"] for c in cases if c["arm"] == "improved"))
    cost=dict(development_M20_seconds=sum(r["elapsed_seconds"] for r in label_sets["development"]),
              test_M20_seconds=sum(r["elapsed_seconds"] for r in label_sets["test"]),
              spot_M25_seconds=sum(r["elapsed_seconds"] for r in spots["rows"]),
              offline_solver_seconds=sum(r["elapsed_seconds"] for r in values.values()),
              benchmark_solver_seconds=sum(r["recorded_unique_solver_seconds"] for r in cases),
              benchmark_fresh_latency_seconds=sum(r["latency_seconds"] for r in cases if r["latency_seconds"] is not None),
              notes="Solver work sums unique saved evaluations; fresh case latency includes proposals and M25. Resumed attempt latency is not total job time. Model fitting/reporting overhead is not measured by solver-work sums.")
    require(status["completed_development"] == status["completed_test"] == 20
            and status["completed_spot_checks"] == 8 and status["completed_benchmark_cases"] == 12,"Final counters differ")
    require(not (out/"run.lock").exists(),"Worker appeared during audit")
    evidence.verify()
    return dict(status="verified_complete",generated_utc=datetime.now(timezone.utc).isoformat(),
                physics_executed=False,protocol_fingerprint=fingerprint,selected_model=selected["selected_model"],
                acceptance_tolerance_GHz=tolerance,training_geometry_count=len(training),test_geometry_count=20,
                cases=cases,pairs=pairs,holdout=dict(rows=holdout_rows,models=holdout_models),
                spots=dict(rows=spots["rows"],max_cutoff_change_GHz=max(r["cutoff_change_GHz"] for r in spots["rows"])),
                cost=cost,comparison=comparison,source_snapshot_hashes=evidence.hashes,
                audit_implementation_hashes={str(Path(__file__).resolve()):digest(__file__)},
                interpretation=["Fresh physics retains the unchanged M20/M25 acceptance checks. All successful and unsuccessful target cases are retained.",
                    "Baseline58 versus selected84 compares data and interpolation together. Prediction-only ablations are separate from inverse-runtime evidence.",
                    "The20 test geometries form a designed spatial holdout, not an iid estimate of future requests. Six paired targets do not establish universal speedup.",
                    "Timing ratios include only pairs where both arms succeeded without interruption. All cases and their cumulative solver work remain reported.",
                    "All responses are signed sampled-path gaps. No full-zone, continuum, unique-inverse, fabrication-readiness or assembled-device-loss certificate is implied."])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir",type=Path,default=ROOT/"results/atlas_pilot_40_v1")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        raise ValueError("Refusing to overwrite existing audit evidence")
    result=audit(args.outdir)
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(status=result["status"],selected_model=result["selected_model"],
                          comparison=result["comparison"],holdout_models=result["holdout"]["models"],
                          cost=result["cost"]),indent=2))


if __name__ == "__main__":
    main()
