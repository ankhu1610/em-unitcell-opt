"""Small-data interpolation pilot; all accepted inverses still use fresh PWE.

Pure functions here separate model development from untouched test labels.
No neural model, COMSOL labels, or new physical approximation is introduced.
"""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np
from scipy.interpolate import LinearNDInterpolator, RBFInterpolator

from invdes.inverse.math_inverse_experiment import independent_assessment
from invdes.inverse.physics_trust_region import solve_gap_target

MODEL_NAMES = ("frozen_rbf", "linear_tail_rbf", "piecewise_linear")
CONTROL_KEYS = ("max_trial_evaluations", "initial_radius", "maximum_radius",
                "minimum_radius", "acceptance_ratio", "shrink_ratio", "expand_ratio",
                "gradient_norm_floor", "rejected_models_before_poll")


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def fit_response(name, rows):
    if name not in MODEL_NAMES:
        raise ValueError("Unknown interpolation model")
    if any(r.get("split") not in ("existing", "development") for r in rows):
        raise ValueError("Only existing and development labels may be fitted")
    x = np.asarray([r["normalized_x"] for r in rows], dtype=np.float64)
    y = np.asarray([r["gap_GHz"] for r in rows], dtype=np.float64)
    if x.shape != (len(rows), 2) or len(rows) < 4 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Finite geometry/response data required")
    if name == "piecewise_linear":
        return LinearNDInterpolator(x, y, fill_value=np.nan)
    return RBFInterpolator(x, y, kernel="thin_plate_spline", smoothing=.02,
                           degree=-1 if name == "frozen_rbf" else 1)


def select_model(training_rows):
    """Freeze a model using geometry holdouts of existing+development data only."""
    if any(r.get("split") not in ("existing", "development") for r in training_rows):
        raise ValueError("Test labels are forbidden during model selection")
    points = np.asarray([r["normalized_x"] for r in training_rows])
    distances = np.linalg.norm(points[:, None]-points[None, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    if np.min(distances) <= 1e-8:
        raise ValueError("Group near-duplicate geometries before selection")
    summaries = []
    for name in MODEL_NAMES:
        errors, records = [], []
        for i, row in enumerate(training_rows):
            model = fit_response(name, training_rows[:i]+training_rows[i+1:])
            pred = float(model([row["normalized_x"]])[0])
            error = pred-row["gap_GHz"] if np.isfinite(pred) else None
            if error is not None:
                errors.append(error)
            records.append(dict(id=row["id"], prediction_GHz=pred if np.isfinite(pred) else None,
                                error_GHz=error, abstained=error is None))
        abs_errors = np.abs(errors)
        summaries.append(dict(name=name, total_count=len(training_rows),
                              within_tolerance_count=int(np.sum(abs_errors <= .05)),
                              abstention_count=len(training_rows)-len(errors),
                              MAE_GHz=float(abs_errors.mean()) if len(errors) else None,
                              max_absolute_GHz=float(abs_errors.max()) if len(errors) else None,
                              holdouts=records))
    ranked = sorted(summaries, key=lambda r:(-r["within_tolerance_count"],
                    r["MAE_GHz"] if r["MAE_GHz"] is not None else float("inf"),
                    MODEL_NAMES.index(r["name"])))
    return dict(selected_model=ranked[0]["name"], models=summaries,
                selection_rule="Maximize count of all geometry holdouts within0.05GHz (abstentions fail); then finite MAE; then fixed model order.",
                test_labels_used=False, training_rows_sha256=json_hash(training_rows))


def benchmark_schedule(targets):
    result = []
    for i, target in enumerate(targets):
        for arm in (("baseline", "improved") if i % 2 == 0 else ("improved", "baseline")):
            result.append(dict(case_id=f"target_{i:02d}_{arm}", target_index=i,
                               target_gap_GHz=float(target), arm=arm))
    return result


def case_fingerprint(protocol_fingerprint, arm, target_index):
    if arm not in ("baseline", "improved") or not isinstance(target_index, int) or target_index < 0:
        raise ValueError("Invalid benchmark namespace")
    return json_hash(dict(protocol=protocol_fingerprint, arm=arm, target_index=target_index))


def choose_start(model, target, grid_size=81):
    axis = np.linspace(0., 1., grid_size)
    grid = np.asarray([(x,y) for x in axis for y in axis])
    prediction = np.asarray(model(grid), dtype=float)
    finite = np.isfinite(prediction)
    if not finite.any():
        raise ValueError("Model supplies no finite proposals")
    residual = np.where(finite, np.abs(prediction-target), np.inf)
    winner = int(np.argmin(residual))  # Lexicographic grid; same as current Studio.
    return dict(normalized_x=grid[winner].tolist(), prediction_GHz=float(prediction[winner]),
                residual_GHz=float(residual[winner]), grid_size=grid_size)


def run_benchmark_case(evaluator, target, start, controls, tolerance=.05, *, allow_resume=False):
    """One identical bounded search plus unchanged-geometry M25 verification."""
    started = time.perf_counter()
    calls, saved = [], {}

    def evaluate(x):
        value = evaluator(x, cutoff=20)
        key = tuple(float(v).hex() for v in x)
        if key not in saved and value.get("cached", False) and not allow_resume:
            raise ValueError("Fresh benchmark geometries must not use existing cached physics")
        calls.append(value)
        saved[key] = value
        return value

    search = solve_gap_target(evaluate, target, start, tolerance_ghz=.01,
                              **{k:controls[k] for k in CONTROL_KEYS})
    m20 = saved[tuple(float(v).hex() for v in search["x"])]
    m25 = evaluator(search["x"], cutoff=25)
    if m25.get("cached", False) and not allow_resume:
        raise ValueError("Independent benchmark verification must be fresh")
    assessment = independent_assessment(m20, m25, target, tolerance)
    success = bool(search["matched"] and assessment["matches_at_M25"]
                   and assessment["passes_empirical_refinement_guard"])
    outcome = "success" if success else ("unresolved_local_search" if not search["matched"] else "independent_refinement_failed")
    return dict(search=search, assessment=assessment, success=success, outcome=outcome,
                evaluation_calls=calls, M20_result=m20, M25_result=m25,
                elapsed_seconds=time.perf_counter()-started,
                fresh_M20_calls=sum(not c.get("cached",False) for c in calls),
                cached_M20_calls=sum(c.get("cached",False) for c in calls),
                timing_is_uninterrupted_fresh_case=not allow_resume,
                physics_acceptance_unchanged=True)
