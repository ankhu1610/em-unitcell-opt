"""Scientific protocol checks with analytic toy responses; no PWE execution."""
from __future__ import annotations

import copy
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from invdes.inverse import atlas_pilot_v1 as pilot
from invdes.inverse.quadrature_forward import QuadratureForward


@pytest.fixture(autouse=True)
def forbid_electromagnetic_calculation(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Pilot protocol tests must not execute electromagnetic physics")

    monkeypatch.setattr(QuadratureForward, "__call__", forbidden)
    monkeypatch.setattr(QuadratureForward, "evaluate", forbidden)
    monkeypatch.setattr(QuadratureForward, "_backend", forbidden)


def affine_rows():
    return [
        {
            "id": f"A{i:02d}",
            "split": "existing" if i < 5 else "development",
            "normalized_x": [float(x), float(y)],
            "gap_GHz": float(2 + 3 * x + 5 * y),
        }
        for i, (x, y) in enumerate((x, y) for x in (0, .5, 1) for y in (0, .5, 1))
    ]


class PoisonedTestRow(dict):
    """Reading a held-out response is itself a test failure."""
    def __getitem__(self, key):
        if key == "gap_GHz":
            raise AssertionError("Model selection read a reserved test label")
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key == "gap_GHz":
            raise AssertionError("Model selection read a reserved test label")
        return super().get(key, default)


def test_model_selection_rejects_test_rows_before_reading_their_labels():
    rows = affine_rows()
    poison = PoisonedTestRow(id="T01", split="test", normalized_x=[.23, .73], gap_GHz=999.)
    with pytest.raises(ValueError, match="(?i)test|holdout|reserved"):
        pilot.select_model(rows + [poison])


def test_linear_tail_recovers_affine_response_at_unseen_geometries():
    fit = pilot.fit_response("linear_tail_rbf", affine_rows())
    x = np.array([[.13, .77], [.72, .19], [.01, .99], [.91, .62]])
    predicted = np.asarray(fit(x)).reshape(-1)
    np.testing.assert_allclose(predicted, 2 + 3 * x[:, 0] + 5 * x[:, 1], rtol=0, atol=1e-11)


def test_model_selection_counts_abstentions_and_preserves_input():
    rows = affine_rows()
    before = copy.deepcopy(rows)
    result = pilot.select_model(rows)
    assert rows == before
    assert result == pilot.select_model(rows)
    assert {m["name"] for m in result["models"]} == set(pilot.MODEL_NAMES)
    models = {m["name"]: m for m in result["models"]}
    assert models["linear_tail_rbf"]["within_tolerance_count"] == len(rows)
    assert models["linear_tail_rbf"]["max_absolute_GHz"] < 1e-10
    assert models["piecewise_linear"]["abstention_count"] == 4  # Four hull corners.
    assert models["piecewise_linear"]["total_count"] == len(rows)
    assert result["selected_model"] == "linear_tail_rbf"
    for model in result["models"]:
        assert model["total_count"] == len(rows)
        assert model["within_tolerance_count"] + model["abstention_count"] <= len(rows)


def test_model_selection_refuses_near_duplicate_geometry_leakage():
    rows = affine_rows()
    duplicate = copy.deepcopy(rows[4])
    duplicate.update(id="D99", split="development")
    duplicate["normalized_x"][0] += 5e-9
    with pytest.raises(ValueError, match="(?i)group|duplicate"):
        pilot.select_model(rows + [duplicate])


def test_benchmark_schedule_is_deterministic_and_counterbalanced():
    targets = [7.5, 15., 22.5, 27.5]
    schedule = pilot.benchmark_schedule(targets)
    assert schedule == pilot.benchmark_schedule(targets)
    assert len(schedule) == 2 * len(targets)
    assert len({case["case_id"] for case in schedule}) == len(schedule)
    for i, target in enumerate(targets):
        pair = schedule[2 * i:2 * i + 2]
        expected_arms = ["baseline", "improved"] if i % 2 == 0 else ["improved", "baseline"]
        assert [case["arm"] for case in pair] == expected_arms
        assert all(case["target_index"] == i and case["target_gap_GHz"] == target for case in pair)
        assert {case["case_id"] for case in pair} == {
            f"target_{i:02d}_baseline", f"target_{i:02d}_improved"
        }
    assert sum(schedule[i]["arm"] == "baseline" for i in range(0, len(schedule), 2)) == 2


def test_case_fingerprints_separate_arms_targets_and_protocols():
    identities = {
        pilot.case_fingerprint(protocol, arm, index)
        for protocol in ("frozen-protocol-a", "frozen-protocol-b")
        for arm in ("baseline", "improved")
        for index in range(4)
    }
    assert len(identities) == 16
    assert pilot.case_fingerprint("frozen-protocol-a", "baseline", 0) == \
        pilot.case_fingerprint("frozen-protocol-a", "baseline", 0)


def controls(max_trials=12):
    return {
        "max_trial_evaluations": max_trials,
        "initial_radius": .1,
        "maximum_radius": .25,
        "minimum_radius": 1e-4,
        "acceptance_ratio": .1,
        "shrink_ratio": .25,
        "expand_ratio": .75,
        "gradient_norm_floor": 1e-8,
        "rejected_models_before_poll": 2,
    }


class ToyEvaluator:
    def __init__(self, g20=None, g25=None, *, initially_cached=False, cached_m25=False,
                 change_geometry=None):
        self.g20, self.g25 = g20, g25
        self.initially_cached = initially_cached
        self.cached_m25 = cached_m25
        self.change_geometry = change_geometry
        self.records = {}
        self.calls = []

    def __call__(self, x, cutoff=20):
        x = np.asarray(x, dtype=float)
        key = (tuple(float(v).hex() for v in x), cutoff)
        cached = (key in self.records or (not self.calls and self.initially_cached)
                  or (cutoff == 25 and self.cached_m25))
        gap = 10 + 20 * x[0] if self.g20 is None else self.g20
        if cutoff == 25:
            gap = gap + .002 if self.g25 is None else self.g25
        normalized = x.tolist()
        sides = [140 + 49 * x[0], 91 + 49 * x[1]]
        if cutoff == 25 and self.change_geometry == "normalized":
            normalized[0] += .001
        if cutoff == 25 and self.change_geometry == "physical":
            sides[0] += .001
        value = {
            "gap_GHz": float(gap),
            "gradient_normalized": [20., 0.] if self.g20 is None else [0., 0.],
            "gradient_reliable": self.g20 is None,
            "normalized_x": normalized,
            "sides_um": [float(v) for v in sides],
            "cutoff": cutoff,
            "evaluation_key": repr(key),
            "evaluation_path": "toy-only",
            "cached": cached,
            "call_elapsed_seconds": 0.001 if cached else 1.,
            "elapsed_seconds": 1.,
        }
        self.records[key] = copy.deepcopy(value)
        self.calls.append(copy.deepcopy(value))
        return value


def test_case_search_uses_fresh_physics_and_unchanged_geometry_refinement():
    evaluator = ToyEvaluator()
    result = pilot.run_benchmark_case(evaluator, 12., [.5, .5], controls())
    assert result["search"]["matched"] and result["success"]
    assert result["assessment"]["matches_at_M25"]
    assert result["assessment"]["passes_empirical_refinement_guard"]
    assert not result["assessment"]["continuum_accuracy_certified"]
    assert not evaluator.calls[0]["cached"]
    assert result["M20_result"]["normalized_x"] == result["M25_result"]["normalized_x"]
    assert result["M20_result"]["sides_um"] == result["M25_result"]["sides_um"]
    assert not result["M20_result"]["cached"]
    assert not result["M25_result"]["cached"]
    assert result["elapsed_seconds"] >= 0
    assert all(call["cutoff"] == 20 for call in result["evaluation_calls"])
    assert evaluator.calls[-1] == result["M25_result"]
    assert sum(call["evaluation_key"] == result["M20_result"]["evaluation_key"]
               for call in evaluator.calls) == 1  # Reuse the in-memory candidate, no duplicate call.


def test_case_refuses_cached_initial_response_in_fresh_timing_trial():
    evaluator = ToyEvaluator(initially_cached=True)
    with pytest.raises(ValueError, match="(?i)cache|fresh"):
        pilot.run_benchmark_case(evaluator, 12., [.5, .5], controls())
    assert not any(call["cutoff"] == 25 for call in evaluator.calls)


def test_case_refuses_cached_independent_refinement_in_fresh_timing_trial():
    evaluator = ToyEvaluator(cached_m25=True)
    with pytest.raises(ValueError, match="(?i)fresh|cache"):
        pilot.run_benchmark_case(evaluator, 12., [.5, .5], controls())


def test_case_refuses_unexpected_cached_later_trial_from_another_run():
    class UnexpectedCachedTrial(ToyEvaluator):
        def __call__(self, x, cutoff=20):
            value = super().__call__(x, cutoff=cutoff)
            if cutoff == 20 and len(self.calls) == 2:
                value["cached"] = True
                self.calls[-1]["cached"] = True
            return value

    evaluator = UnexpectedCachedTrial()
    with pytest.raises(ValueError, match="(?i)fresh|cache"):
        pilot.run_benchmark_case(evaluator, 12., [.5, .5], controls())
    assert evaluator.calls[0]["normalized_x"] != evaluator.calls[1]["normalized_x"]
    assert not any(call["cutoff"] == 25 for call in evaluator.calls)


def test_case_allows_cache_for_geometry_already_evaluated_in_same_case(monkeypatch):
    def repeat_same_geometry(evaluate, target, start, **kwargs):
        first = evaluate(np.asarray(start))
        second = evaluate(np.asarray(start))
        assert not first["cached"] and second["cached"]
        return {"matched": True, "status": "matched", "x": list(start)}

    monkeypatch.setattr(pilot, "solve_gap_target", repeat_same_geometry)
    result = pilot.run_benchmark_case(ToyEvaluator(10., 10.002), 10., [.5, .5], controls())
    assert result["success"]
    assert result["fresh_M20_calls"] == result["cached_M20_calls"] == 1
    assert result["timing_is_uninterrupted_fresh_case"]


@pytest.mark.parametrize("g20,g25,expected_m25_match", [
    (10.0, 10.06, False),
    (10.009, 9.951, True),  # Cancellation matches M25 but fails the conservative guard.
])
def test_case_keeps_refinement_rejections_despite_matched_search(g20, g25, expected_m25_match):
    result = pilot.run_benchmark_case(ToyEvaluator(g20, g25), 10., [.5, .5], controls())
    assert result["search"]["matched"]
    assert result["assessment"]["matches_at_M25"] is expected_m25_match
    assert not result["assessment"]["passes_empirical_refinement_guard"]
    assert not result["success"]


@pytest.mark.parametrize("change_geometry", ["normalized", "physical"])
def test_case_rejects_refinement_of_another_geometry(change_geometry):
    evaluator = ToyEvaluator(10., 10., change_geometry=change_geometry)
    with pytest.raises(ValueError, match="(?i)unchanged|identical|M20/M25"):
        pilot.run_benchmark_case(evaluator, 10., [.5, .5], controls())


def test_case_does_not_promote_unmatched_search_when_final_tolerance_passes():
    result = pilot.run_benchmark_case(ToyEvaluator(10.02, 10.02), 10., [.5, .5], controls(0))
    assert not result["search"]["matched"]
    assert result["assessment"]["matches_at_M25"]
    assert result["assessment"]["passes_empirical_refinement_guard"]
    assert not result["success"]
    assert result["search"]["global_feasibility_certified"] is False
