"""Small CPU physics and optimizer regression checks for the isolated A1 branch."""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import audit_two_edge_jacobian_v1 as audit
from invdes.inverse import edge_target_analytic_v1 as optimizer
from invdes.inverse.edge_jacobian_v1 import EdgeJacobian


@pytest.fixture
def physics():
    with TemporaryDirectory(prefix="a1") as output:
        config = audit.frozen.read_json(audit.CONFIG)
        config.update(search_cutoff=2, independent_check_cutoff=3, full_path_start=.37,
                      full_path_step=.41, full_path_count=5, projector_quadrature_order=32)
        forward = audit.frozen.RecoveryQuadratureForward(config, output, "test")
        result = forward.evaluate([.47, .53])
        yield forward, result


def test_two_edge_rows_and_units_match_fixed_k_central(physics):
    forward, result = physics
    callback = EdgeJacobian(forward)
    info = callback(result)
    normalized = np.array(info["jacobian_GHz_per_normalized_x"])
    physical = np.array(info["jacobian_GHz_per_um"])
    np.testing.assert_allclose(normalized, physical * forward.width)
    np.testing.assert_allclose(physical[1] - physical[0], result["gradient_GHz_per_um"])
    x = np.array(result["normalized_x"])
    for axis, delta in enumerate(np.eye(2) * 1e-5):
        plus = callback.fixed_edges(x + delta, info["edge_indices"])["edges_GHz"]
        minus = callback.fixed_edges(x - delta, info["edge_indices"])["edges_GHz"]
        np.testing.assert_allclose(normalized[:, axis], (np.array(plus) - minus) / 2e-5, rtol=2e-5)


@pytest.mark.parametrize("bad", [0.1, [1, float("nan")], [-1, 1]])
def test_invalid_saved_mode_separations_stop(physics, bad):
    forward, result = physics
    altered = deepcopy(result)
    altered["checks"]["active_mode_relative_separations"] = bad
    with pytest.raises(ValueError, match="Malformed saved"):
        EdgeJacobian(forward)(altered)


def test_saved_near_degeneracy_can_fall_back_with_different_gap_gradient(physics):
    forward, result = physics
    altered = deepcopy(result)
    altered["checks"]["active_mode_relative_separations"][0] = 0
    altered["gradient_GHz_per_um"][0] += 100
    info = EdgeJacobian(forward)(altered)
    assert not info["reliable"]
    assert optimizer.FALLBACK_REASONS[0] in info["reasons"]


def result_at(x):
    return {"frequencies_GHz": [[10 + x[0], 20 + x[1]]], "x": x.copy()}


def evaluate(x):
    result = result_at(x)
    result["frequencies_GHz"].append([9., 22.])
    return result


def callback(result, reasons=None, indices=None, matrix=None):
    return {"jacobian_GHz_per_normalized_x": np.eye(2).tolist() if matrix is None else matrix,
            "reliable": not reasons, "reasons": reasons or [],
            "edge_indices": [0, 0] if indices is None else indices}


def test_callback_order_exact_cache_and_edge_row_order(monkeypatch):
    called = []

    def run(fun, x, jac, **kwargs):
        assert kwargs["method"] == "trf" and kwargs["max_nfev"] == 36
        np.testing.assert_allclose(fun(x), [-2.5, -3.5])
        np.testing.assert_allclose(jac(x), [[1, 0], [0, 1]])
        fun(x.copy())
        fun(np.nextafter(x, 1))

    def observe(x):
        called.append("forward")
        return evaluate(x)

    def analytic(result):
        called.append("jac")
        np.testing.assert_equal(result["x"], [.5, .5])
        return callback(result)

    monkeypatch.setattr(optimizer, "least_squares", run)
    result = optimizer.solve_edges_analytic(observe, analytic, [13, 24], [.5, .5])
    assert called == ["forward", "jac", "forward"]
    assert result["total_evaluation_calls"] == 2


@pytest.mark.parametrize("reason", optimizer.FALLBACK_REASONS)
def test_fallback_preserves_original_one_sided_steps_at_bounds(monkeypatch, reason):
    points = []

    def run(fun, x, jac, **kwargs):
        np.testing.assert_allclose(jac(x), np.eye(2), atol=1e-10)

    def observe(x):
        points.append(x)
        return evaluate(x)

    monkeypatch.setattr(optimizer, "least_squares", run)
    result = optimizer.solve_edges_analytic(observe, lambda r: callback(r, [reason]), [13, 24], [0, 1])
    np.testing.assert_equal(points, [[0, 1], [.001, 1], [0, .999]])
    assert result["jacobian_trace"][0]["fallback_full_path_calls"] == 2


def test_branch_switch_falls_back_and_stops_mid_jacobian_at_36_calls(monkeypatch):
    def run(fun, x, jac, **kwargs):
        for i in range(35):
            fun(np.array([i * .01, .5]))
            if i == 0:
                jac(np.array([0., .5]))
        jac(np.array([.34, .5]))

    def analytic(result):
        indices = [0, 0] if result["x"][0] == 0 else [1, 0]
        return callback(result, indices=indices)

    monkeypatch.setattr(optimizer, "least_squares", run)
    result = optimizer.solve_edges_analytic(evaluate, analytic, [13, 24], [0, .5])
    assert result["total_evaluation_calls"] == 36
    assert result["jacobian_trace"][1]["fallback_full_path_calls"] == 1
    assert "changed" in result["jacobian_trace"][1]["fallback_reasons"][0]


@pytest.mark.parametrize("override", [
    {"matrix": [[1, 0], [0, float("nan")]]},
    {"matrix": [1, 2]},
    {"reasons": ["checksum failure"]},
])
def test_bad_callback_never_triggers_forward_probe(override):
    calls = []
    def observe(x):
        calls.append(x)
        return evaluate(x)
    with pytest.raises(ValueError, match="Analytic Jacobian|analytic edge Jacobian"):
        optimizer.solve_edges_analytic(observe, lambda r: callback(r, **override), [13, 24], [.5, .5])
    assert len(calls) == 1


def test_forward_integrity_failure_is_fatal():
    def corrupt(x):
        raise ValueError("checkpoint payload checksum mismatch")
    with pytest.raises(ValueError, match="checksum"):
        optimizer.solve_edges_analytic(corrupt, callback, [13, 24], [.5, .5])
