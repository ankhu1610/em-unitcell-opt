"""CPU-only transport/orchestration tests; fake spectra never enter user output."""
from copy import deepcopy
import http.client
import json
from pathlib import Path
import shutil
import sys
import threading
import time

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT/"src", ROOT/"scripts"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from invdes.studio.service import StudioService, summarize_spectrum, TERMINAL
from invdes.studio.server import make_server
from invdes.inverse.quadrature_forward import QuadratureForward


class FakeForward:
    """A linear CPU fixture, only injected explicitly in these unit tests."""
    _identity_hash = staticmethod(QuadratureForward._identity_hash)
    _identity = QuadratureForward._identity

    def __init__(self, config, output, fingerprint, device="cpu", deadline_check=None):
        self.config, self.fingerprint = config, fingerprint
        self.check = deadline_check

    def evaluate(self, x, cutoff=None):
        self.check()
        x = np.asarray(x)
        gap = float(10+20*x[0]+5*x[1]+(.001 if cutoff == 25 else 0))
        bounds = np.asarray(self.config["side_multiplier_bounds"])*self.config["a_um"]/np.sqrt(3)
        return {"cutoff": cutoff, "normalized_x": x.tolist(),
                "sides_um": (bounds[:, 0]+np.diff(bounds).ravel()*x).tolist(),
                "frequencies_GHz": [[80., 100.+gap], [100., 110.+gap]],
                "path_parameters": [.1, 2.9], "gap_GHz": gap,
                "gradient_normalized": [20., 5.], "gradient_reliable": True,
                "elapsed_seconds": 0.001}


@pytest.fixture
def service(tmp_path):
    service = StudioService(ROOT, evaluator_factory=FakeForward, gate=lambda: {"passed": True})
    # Only the temporary fixture root is writable by submitted test jobs.
    service.root = tmp_path
    (tmp_path/"configs").mkdir()
    for name in ("geometry_spec.yaml", "pure_pwe_math_inverse_v1.json", "pure_pwe_inverse.json"):
        shutil.copyfile(ROOT/"configs"/name, tmp_path/"configs"/name)
    yield service
    service.close()


def request(service, mode="forward", solver="pwe", **changes):
    value = {"mode": mode, "solver": solver, "sides_um": service.bounds.mean(axis=1).tolist(),
             "device": "cpu", "runtime_minutes": 5, "acknowledge": True}
    if mode == "inverse":
        value.update(target_gap_GHz=22.5, start="manual")
    value.update(changes)
    return value


def completed(service, job):
    until = time.monotonic()+10
    while time.monotonic() < until:
        snapshot = service.snapshot(job["id"])
        if snapshot["status"] in TERMINAL:
            return snapshot
        time.sleep(.01)
    pytest.fail("Fixture job did not finish")


def test_saved_catalog_is_real_refined_evidence(service):
    assert len(service.catalog) == 4
    for case in service.catalog:
        assert case["origin"] == "saved" and case["success"]
        assert case["spectrum"]["cutoff"] == 25
        assert len(case["spectrum"]["frequencies_GHz"]) == 281
        assert case["assessment"]["unchanged_candidate_independently_checked"]
        assert not case["assessment"]["continuum_accuracy_certified"]
        assert "evaluation_path" not in case["spectrum"]
    assert len(service.atlas["observations"]) == 58
    assert len(service.atlas["gaps_GHz"]) == 81**2


@pytest.mark.parametrize("changes", [
    {"acknowledge": False}, {"acknowledge": 1}, {"mode": "training"}, {"solver": "comsol"},
    {"device": "shell"}, {"runtime_minutes": 0}, {"runtime_minutes": 121},
    {"runtime_minutes": True}, {"runtime_minutes": float("nan")},
    {"sides_um": [1, 2]}, {"sides_um": [150]},
    {"sides_um": [150, float("nan")]}, {"sides_um": [[150, 100]]},
    {"output_path": "../frozen_evidence"},
])
def test_invalid_requests_rejected(service, changes):
    with pytest.raises(ValueError):
        service.submit(request(service, **changes))
    assert not (service.root/"results").exists()


@pytest.mark.parametrize("target", [None, True, 0, -1, 101, float("inf"), "22.5"])
def test_invalid_inverse_target_rejected(service, target):
    with pytest.raises(ValueError):
        service.validate_request(request(service, "inverse", target_gap_GHz=target))


def test_forward_has_no_false_refinement_claim(service):
    job = completed(service, service.submit(request(service)))
    assert job["status"] == "complete", job["error"]
    result = job["result"]
    assert result["spectrum"]["cutoff"] == 20
    assert result["assessment"] is None and result["success"] is None
    folder = service.root/result["source"]
    assert (folder/"manifest.json").is_file()
    assert json.loads((folder/"result.json").read_text())["scientific_fingerprint"]
    assert not (service.root/"results/pure_pwe_atlas_validation_v1").exists()


def test_inverse_checks_unchanged_candidate(service):
    job = completed(service, service.submit(request(service, "inverse")))
    assert job["status"] == "complete", job["error"]
    result = job["result"]
    assert result["success"]
    assert result["spectrum"]["normalized_x"] == result["search_spectrum"]["normalized_x"]
    assert result["assessment"]["passes_empirical_refinement_guard"]
    assert result["assessment"]["matches_at_M25"]


def test_atlas_only_selects_start_not_result(service):
    job = completed(service, service.submit(request(service, "inverse", start="atlas")))
    result = job["result"]
    index = np.argmin(abs(service.proposal_gaps-22.5))
    assert result["proposal_normalized_x"] == service.proposals[index].tolist()
    assert result["origin"] == "fresh"
    assert job["evaluations"] and result["spectrum"]["cutoff"] == 25


def test_failed_gate_never_evaluates(service):
    service.gate = lambda: {"passed": False}
    job = completed(service, service.submit(request(service)))
    assert job["status"] == "failed"
    assert not job["evaluations"] and job["result"] is None


def test_single_worker_and_cooperative_cancel(service):
    entered, release = threading.Event(), threading.Event()
    class WaitingForward(FakeForward):
        def evaluate(self, x, cutoff=None):
            entered.set()
            assert release.wait(5)
            return super().evaluate(x, cutoff)
    service.evaluator_factory = WaitingForward
    job = service.submit(request(service))
    assert entered.wait(5)
    try:
        with pytest.raises(RuntimeError, match="already running"):
            service.submit(request(service))
        service.cancel(job["id"])
    finally:
        release.set()
    final = completed(service, job)
    assert final["status"] == "cancelled" and final["result"] is None


def test_runtime_timeout_not_reported_as_success(service):
    def expire_gate():
        service.jobs[service.active_id]["started"] -= 10000
        return {"passed": True}
    service.gate = expire_gate
    job = completed(service, service.submit(request(service)))
    assert job["status"] == "timed_out"
    assert job["result"] is None


def test_negative_gap_is_signed_and_not_shaded_as_positive():
    result = summarize_spectrum({"frequencies_GHz": [[100, 110], [120, 130]],
                                 "path_parameters": [.1, 2.9], "gap_GHz": -10})
    assert result["gap_GHz"] == -10 and not result["positive_gap"]
    assert result["lower_edge_GHz"] == 120 and result["upper_edge_GHz"] == 110


def test_changed_spectrum_metadata_rejected(service):
    result = deepcopy(service.catalog[0]["spectrum"])
    result["gap_GHz"] += 1
    with pytest.raises(ValueError, match="does not agree"):
        summarize_spectrum(result)


def test_http_security_and_job_contract(service):
    server = make_server(service, port=0)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    def call(method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        conn.request(method, path, json.dumps(body) if body is not None else None, headers or {})
        response = conn.getresponse()
        status, data, response_headers = response.status, response.read(), dict(response.getheaders())
        conn.close()
        return status, data, response_headers
    try:
        status, body, headers = call("GET", "/api/bootstrap")
        assert status == 200
        bootstrap = json.loads(body)
        assert "csrf_token" in bootstrap and headers["Cache-Control"] == "no-store"
        assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
        assert call("GET", "/api/bootstrap", headers={"Host":"evil.example"})[0] == 403
        assert call("GET", "/api/bootstrap", headers={"Origin":"https://evil.example"})[0] == 403
        assert call("GET", "/../../configs/geometry_spec.yaml")[0] == 404
        assert call("GET", "/api/jobs/not-real")[0] == 404
        assert call("POST", "/api/jobs", request(service), {"Content-Type":"application/json"})[0] == 403
        secure = {"Content-Type":"application/json", "X-Studio-Token":bootstrap["csrf_token"]}
        assert call("POST", "/api/jobs", request(service, acknowledge=False), secure)[0] == 400
        status, body, _ = call("POST", "/api/jobs", {"mode": "forward", "sides_um": service.bounds.mean(axis=1).tolist(), "acknowledge": True}, secure)
        assert status == 202
        gp_job = completed(service, json.loads(body))
        assert gp_job["status"] == "complete" and gp_job["result"]["solver"] == "gp"
        status, body, _ = call("POST", "/api/jobs", request(service, solver="pwe"), secure)
        assert status == 202
        job = completed(service, json.loads(body))
        assert job["status"] == "complete" and job["result"]["solver"] == "pwe"
        assert call("GET", "/api/jobs/"+job["id"])[0] == 200
        assert call("POST", "/api/jobs/nope/cancel", {}, secure)[0] == 404
    finally:
        server.shutdown(); server.server_close(); worker.join(timeout=5)


def test_default_solver_is_gp_for_forward_and_inverse_without_running_pwe(service):
    def forbid_pwe(*_args, **_kwargs):
        raise AssertionError("PWE evaluator must not be invoked when default GP solver is used")

    service.evaluator_factory = forbid_pwe

    # Forward request omitting 'solver' and 'device' must default to GP
    fwd_req = {"mode": "forward", "sides_um": [168.0, 126.0], "acknowledge": True}
    fwd_job = completed(service, service.submit(fwd_req))
    assert fwd_job["status"] == "complete", fwd_job["error"]
    assert fwd_job["request"]["solver"] == "gp"
    fwd_res = fwd_job["result"]
    assert fwd_res["solver"] == "gp" and fwd_res["origin"] == "gp"
    assert fwd_res["spectrum"]["is_surrogate"] is True
    assert fwd_res["spectrum"]["frequencies_GHz"] is None
    assert len(fwd_res["spectrum"]["std_GHz"]) == 2
    assert fwd_res["spectrum"]["gap_GHz"] > 0.0

    # Inverse request omitting 'solver' must also optimize purely with GP
    inv_req = {
        "mode": "inverse",
        "sides_um": [165.0, 120.0],
        "target_edges_GHz": [306.488870, 328.995687],
        "start": "atlas",
        "acknowledge": True,
    }
    inv_job = completed(service, service.submit(inv_req))
    assert inv_job["status"] == "complete", inv_job["error"]
    assert inv_job["request"]["solver"] == "gp"
    inv_res = inv_job["result"]
    assert inv_res["solver"] == "gp"
    assert inv_res["assessment"]["pwe_verified"] is False
    assert inv_res["assessment"]["error_GP_GHz"] < 0.05
    assert inv_res["success"] is True
