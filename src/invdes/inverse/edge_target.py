"""Two-edge inverse proposals using fresh PWE and bounded finite differences.

Separate from the archived scalar-gradient optimizer. No ML or spectral fitting.
"""
import numpy as np
from scipy.optimize import least_squares


def target_edges(f1, f2):
    if any(isinstance(v, (bool, np.bool_)) for v in (f1, f2)):
        raise ValueError('Band edges must be numbers, not booleans')
    t = np.asarray([f1, f2], dtype=float)
    if not np.all(np.isfinite(t)) or not 0 < t[0] < t[1]:
        raise ValueError('Require finite 0 < f1 < f2 in GHz')
    return t


def edges(result):
    f = np.asarray(result['frequencies_GHz'], dtype=float)
    if f.ndim != 2 or f.shape[1] != 2 or len(f) < 2 or not np.isfinite(f).all():
        raise ValueError('Require a finite two-band spectrum')
    if np.any(f <= 0) or np.any(f[:, 1] < f[:, 0]):
        raise ValueError('Invalid frequency ordering')
    return np.array([f[:, 0].max(), f[:, 1].min()])


def solve_edges(evaluate, target, x, tolerance=.01, budget=36):
    target = target_edges(*target)
    x = np.asarray(x, dtype=float)
    if x.shape != (2,) or not np.isfinite(x).all() or np.any(x < 0) or np.any(x > 1):
        raise ValueError('Initial coordinates must lie in [0,1]^2')
    trace, cache = [], {}
    best = None
    class Done(Exception): pass
    def residual(point):
        nonlocal best
        key = tuple(point)
        if key in cache: return cache[key]
        if len(trace) >= budget: raise Done()
        value = evaluate(point.copy()); response = edges(value); r = response-target
        row = {'x': point.tolist(), 'edges_GHz': response.tolist(),
               'edge_residuals_GHz': r.tolist(), 'max_edge_error_GHz': float(np.max(abs(r))),
               'gap_GHz': float(response[1]-response[0]), 'method': 'bounded_two_edge_least_squares'}
        trace.append(row); cache[key] = r
        if best is None or row['max_edge_error_GHz'] < best['max_edge_error_GHz']: best = row
        if best['max_edge_error_GHz'] <= tolerance: raise Done()
        return r
    try:
        # Absolute normalized-coordinate perturbations avoid vanishing relative
        # steps at zero bounds. Each perturbation counts against the PWE budget.
        def jac(point):
            base = residual(point); j = np.empty((2,2))
            for axis in range(2):
                q = point.copy(); step = .001 if point[axis] <= .999 else -.001
                q[axis] += step; j[:,axis] = (residual(q)-base)/step
            return j
        least_squares(residual, x, jac=jac, bounds=(0.,1.), method='trf',
                      max_nfev=budget, ftol=1e-10, xtol=1e-8, gtol=1e-8)
    except Done: pass
    if best is None: raise ValueError('No forward evaluation completed')
    matched = best['max_edge_error_GHz'] <= tolerance
    return {**best, 'matched': matched, 'status': 'matched' if matched else 'unresolved',
            'trace': trace, 'trial_evaluations': len(trace)-1, 'total_evaluation_calls': len(trace),
            'global_feasibility_certified': False, 'derivatives': 'finite_difference_PWE'}


def assess_edges(m20, m25, target, tolerance=.05):
    if m20['cutoff'] != 20 or m25['cutoff'] != 25 or not np.array_equal(m20['sides_um'],m25['sides_um']) or not np.array_equal(m20['normalized_x'],m25['normalized_x']):
        raise ValueError('Require the unchanged geometry at M20 and M25')
    target = target_edges(*target); a,b = edges(m20),edges(m25)
    e20,e25,delta = abs(a-target),abs(b-target),abs(b-a)
    return {'target_edges_GHz': target.tolist(), 'edges_M20_GHz': a.tolist(), 'edges_M25_GHz': b.tolist(),
            'edge_errors_M25_GHz': e25.tolist(), 'edge_refinement_changes_GHz': delta.tolist(),
            'edge_empirical_guards_GHz': (e20+delta).tolist(),
            'error_M25_GHz': float(max(e25)), 'cutoff_gap_change_GHz': float(max(delta)),
            'error_plus_refinement_GHz': float(max(e20+delta)), 'existing_tolerance_GHz': tolerance,
            'matches_at_M25': bool(np.all(e25 <= tolerance)),
            'passes_empirical_refinement_guard': bool(np.all(e20+delta <= tolerance)),
            'continuum_accuracy_certified': False}
