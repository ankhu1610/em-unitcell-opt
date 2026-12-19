"""Isolated bounded TRF with an analytic two-edge Jacobian and frozen FD fallback."""
import numpy as np
from scipy.optimize import least_squares

from invdes.inverse.edge_target import edges, target_edges


FALLBACK_REASONS = (
    "active edge modes are not demonstrably simple",
    "active sampled edges are not unique within tolerance",
)


def solve_edges_analytic(evaluate, jacobian, target, x, tolerance=.01, budget=36):
    target = target_edges(*target)
    x = np.asarray(x, dtype=float)
    if x.shape != (2,) or not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise ValueError("Initial coordinates must lie in [0,1]^2")
    if type(budget) is not int or not 1 <= budget <= 36:
        raise ValueError("Budget must be an integer from 1 through 36")
    trace, jacobian_trace, cache = [], [], {}
    best = None

    class Done(Exception):
        pass

    def residual(point):
        nonlocal best
        key = tuple(point)
        if key in cache:
            return cache[key][1]
        if len(trace) >= budget:
            raise Done()
        result = evaluate(point.copy())
        response = edges(result)
        r = response - target
        row = {"x": point.tolist(), "edges_GHz": response.tolist(),
               "edge_residuals_GHz": r.tolist(), "max_edge_error_GHz": float(np.max(abs(r))),
               "gap_GHz": float(response[1] - response[0]), "method": "bounded_two_edge_least_squares"}
        trace.append(row)
        cache[key] = (result, r)
        if best is None or row["max_edge_error_GHz"] < best["max_edge_error_GHz"]:
            best = row
        if best["max_edge_error_GHz"] <= tolerance:
            raise Done()
        return r

    def jac(point):
        base = residual(point)
        info = jacobian(cache[tuple(point)][0])
        matrix = np.asarray(info["jacobian_GHz_per_normalized_x"], dtype=float)
        if matrix.shape != (2, 2) or not np.isfinite(matrix).all() or type(info["reliable"]) is not bool:
            raise ValueError("Malformed or nonfinite analytic edge Jacobian")
        reasons = info["reasons"]
        if (not isinstance(reasons, list) or any(reason not in FALLBACK_REASONS for reason in reasons)
                or info["reliable"] == bool(reasons)):
            raise ValueError("Analytic Jacobian reported an invalid reliability decision")
        indices = info["edge_indices"]
        if not isinstance(indices, list) or len(indices) != 2 or any(type(i) is not int or i < 0 for i in indices):
            raise ValueError("Analytic Jacobian reported malformed active-edge indices")
        switched = bool(jacobian_trace and jacobian_trace[-1]["analytic_diagnostics"]["edge_indices"] != indices)
        fallback_reasons = [*reasons]
        if switched:
            fallback_reasons.append("active sampled edge changed since the previous Jacobian")
        row = {"x": point.tolist(), "first_full_path_call": len(trace),
               "method": "finite_difference_fallback" if fallback_reasons else "analytic",
               "analytic_diagnostics": info, "fallback_reasons": fallback_reasons, "fallback_full_path_calls": 0}
        jacobian_trace.append(row)
        if not fallback_reasons:
            return matrix
        matrix = np.empty((2, 2))
        try:
            for axis in range(2):
                probe = point.copy()
                step = .001 if point[axis] <= .999 else -.001
                probe[axis] += step
                matrix[:, axis] = (residual(probe) - base) / step
        finally:
            row["fallback_full_path_calls"] = len(trace) - row["first_full_path_call"]
        return matrix

    try:
        least_squares(residual, x, jac=jac, bounds=(0., 1.), method="trf",
                      max_nfev=budget, ftol=1e-10, xtol=1e-8, gtol=1e-8)
    except Done:
        pass
    if best is None:
        raise ValueError("No forward evaluation completed")
    matched = best["max_edge_error_GHz"] <= tolerance
    return {
        **best, "matched": matched, "status": "matched" if matched else "unresolved",
        "trace": trace, "trial_evaluations": len(trace) - 1, "total_evaluation_calls": len(trace),
        "global_feasibility_certified": False, "derivatives": "analytic_PWE_with_fixed_FD_fallback",
        "jacobian_trace": jacobian_trace,
    }
