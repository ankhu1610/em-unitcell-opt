"""Studio data contracts and single-worker exploratory physics jobs.

Historical evidence is read only. Every live request receives a new UUID output
directory, a bounded runtime, and an explicit exploratory acknowledgement.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import threading
import time
import traceback
import uuid

import numpy as np


from .gp_surrogate import StudioGP

CONTROL_KEYS = (
    "initial_radius", "maximum_radius", "minimum_radius", "acceptance_ratio",
    "shrink_ratio", "expand_ratio", "gradient_norm_floor",
    "rejected_models_before_poll", "max_trial_evaluations",
)
TERMINAL = {"complete", "cancelled", "timed_out", "failed"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def checksum(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    """Atomic writes are restricted to the newly allocated run directory."""
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def summarize_spectrum(result):
    """Recompute chart metrics from frequencies, never from rounded labels."""
    result = deepcopy(result)
    f = np.asarray(result["frequencies_GHz"], dtype=float)
    k = np.asarray(result["path_parameters"], dtype=float)
    if (f.shape != (len(k), 2) or len(k) < 2 or not np.isfinite(f).all()
            or not np.isfinite(k).all() or np.any(np.diff(k) <= 0)
            or np.any(f <= 0) or np.any(f[:, 1] < f[:, 0])):
        raise ValueError("Malformed band spectrum")
    lower, upper = float(f[:, 0].max()), float(f[:, 1].min())
    gap = upper-lower
    if not math.isclose(gap, result["gap_GHz"], abs_tol=1e-9, rel_tol=0):
        raise ValueError("Saved gap does not agree with its spectrum")
    mid = (upper+lower)/2
    result.update(lower_edge_GHz=lower, upper_edge_GHz=upper, midgap_GHz=mid,
                  relative_gap_percent=100*gap/mid, positive_gap=gap > 0)
    # Absolute workstation paths are not part of the browser contract.
    result.pop("evaluation_path", None)
    return result


class StudioService:
    def __init__(self, root, *, executor=None, evaluator_factory=None, gate=None):
        self.root = Path(root).resolve()
        self.config = read_json(self.root/"configs/pure_pwe_math_inverse_v1.json")
        self.tolerance = read_json(self.root/self.config["final_tolerance_source"])[
            self.config["final_tolerance_key"]]
        self.bounds = np.asarray(self.config["side_multiplier_bounds"])*self.config["a_um"]/np.sqrt(3)
        self.lock = threading.RLock()
        self.executor = executor or ThreadPoolExecutor(max_workers=1, thread_name_prefix="pwe-studio")
        self.evaluator_factory = evaluator_factory
        self.gate = gate
        self.jobs = {}
        self.active_id = None
        self.closed = False
        self.catalog = self._load_catalog()
        self.atlas = self._load_atlas()
        self.gp = self._load_gp()

    def _load_gp(self):
        freeze_path = self.root/"results/gp_inverse_v1/model_freeze.json"
        if not freeze_path.is_file():
            return None
        return StudioGP(freeze_path)

    def _load_catalog(self):
        source = self.root/"results/pure_pwe_atlas_validation_v1"
        cases = read_json(source/"results.json")["cases"]
        from invdes.inverse.math_inverse_experiment import independent_assessment
        catalog = []
        for case in cases:
            pair = []
            for key in ("candidate_search_evaluation", "independent_refinement_evaluation"):
                record = read_json(source/"evaluations"/(case[key]+".json"))
                if record["payload_sha256"] != checksum({k: v for k, v in record.items() if k != "payload_sha256"}):
                    raise ValueError("Saved spectrum checksum mismatch")
                pair.append(summarize_spectrum(record["result"]))
            assessment = independent_assessment(*pair, case["target_gap_GHz"], self.tolerance)
            if assessment != case["assessment"]:
                raise ValueError("Saved independent assessment mismatch")
            catalog.append({"id": case["case_id"], "origin": "saved",
                            "source": "results/pure_pwe_atlas_validation_v1",
                            "target_gap_GHz": case["target_gap_GHz"],
                            "spectrum": pair[1], "search_spectrum": pair[0],
                            "assessment": assessment, "search": case["search"],
                            "success": bool(case["search"]["matched"] and assessment["matches_at_M25"]
                                            and assessment["passes_empirical_refinement_guard"])})
        return catalog

    def _load_atlas(self):
        from invdes.inverse.response_atlas_v1 import candidate_grid, fit_pwe_surface
        audit_path = self.root/"results/pure_pwe_atlas_validation_v1/final/audit_summary.json"
        audit = read_json(audit_path)
        observations = audit["source_observations"]
        grid = candidate_grid(81)
        values = fit_pwe_surface(observations, smoothing=.02)(grid)
        self.proposals = grid
        self.proposal_gaps = np.asarray(values)
        return {"size": 81, "points": grid.tolist(), "gaps_GHz": values.tolist(),
                "observations": observations, "smoothing": .02,
                "source_sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
                "scope": "PWE-only RBF interpolation; proposals, not validated spectra."}

    def bootstrap(self):
        import torch
        cuda = torch.cuda.is_available()
        return {"name": "PWE Studio", "config": deepcopy(self.config),
                "bounds_um": self.bounds.tolist(), "tolerance_GHz": self.tolerance,
                "default_solver": "gp",
                "solvers": ["gp", "pwe"] if self.gp is not None else ["pwe"],
                "gp_available": self.gp is not None,
                "gp_training_count": int(len(self.gp.x)) if self.gp is not None else 0,
                "devices": ["cpu", "cuda"] if cuda else ["cpu"],
                "device_label": torch.cuda.get_device_name(0) if cuda else "CPU numerical backend",
                "catalog": self.catalog, "atlas": self.atlas,
                "active_job": self.snapshot(self.active_id) if self.active_id else None}

    def validate_request(self, request):
        if not isinstance(request, dict):
            raise ValueError("Request must be an object")
        allowed = {"mode", "solver", "sides_um", "target_gap_GHz", "target_edges_GHz", "start", "device", "runtime_minutes", "acknowledge"}
        if set(request)-allowed:
            raise ValueError("Unknown request fields")
        if request.get("acknowledge") is not True:
            raise ValueError("Acknowledge the exploratory, sampled-path scope before running")
        mode = request.get("mode")
        if mode not in ("forward", "inverse"):
            raise ValueError("Choose forward or inverse")
        solver = request.get("solver", "gp")
        if solver not in ("gp", "pwe"):
            raise ValueError("Choose GP surrogate or PWE physics solver")
        device = request.get("device", "cpu" if solver == "gp" else None)
        if device not in ("cpu", "cuda"):
            raise ValueError("Choose CPU or CUDA")
        budget = request.get("runtime_minutes", 30)
        if isinstance(budget, bool) or not isinstance(budget, (int, float)) or not math.isfinite(budget) or not 1 <= budget <= 120:
            raise ValueError("Runtime must be between 1 and 120 minutes")
        try:
            sides = np.asarray(request.get("sides_um"), dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("Provide two finite side lengths") from exc
        if (sides.shape != (2,) or not np.isfinite(sides).all()
                or np.any(sides < self.bounds[:, 0]) or np.any(sides > self.bounds[:, 1])):
            raise ValueError("Side lengths must stay inside the documented geometry bounds")
        clean = {"mode": mode, "solver": solver, "sides_um": sides.tolist(), "device": device,
                 "runtime_minutes": float(budget), "acknowledge": True}
        if mode == "inverse":
            from invdes.inverse.edge_target import target_edges
            requested_edges = request.get("target_edges_GHz")
            if requested_edges is not None:
                if not isinstance(requested_edges, list) or len(requested_edges) != 2:
                    raise ValueError("Provide f1 and f2 in GHz")
                requested_edges = target_edges(*requested_edges).tolist()
                clean["target_edges_GHz"] = requested_edges
            target = (requested_edges[1]-requested_edges[0] if requested_edges is not None
                      else request.get("target_gap_GHz"))
            if isinstance(target, bool) or not isinstance(target, (float, int)) or not math.isfinite(target) or not 0 < target <= 100:
                raise ValueError("Target gap must be positive and at most 100 GHz (not a feasibility guarantee)")
            if request.get("start") not in ("atlas", "manual"):
                raise ValueError("Choose atlas or manual starting geometry")
            clean.update(target_gap_GHz=float(target), start=request["start"])
        return clean

    def submit(self, request):
        clean = self.validate_request(request)
        with self.lock:
            if self.closed:
                raise RuntimeError("Studio is shutting down")
            if self.active_id and self.jobs[self.active_id]["status"] not in TERMINAL:
                raise RuntimeError("A physics job is already running; finish or cancel it first")
            job_id = uuid.uuid4().hex
            out = self.root/"results/studio_runs"/job_id
            out.mkdir(parents=True, exist_ok=False)
            job = {"id": job_id, "status": "queued", "phase": "Checking scientific evidence",
                   "request": clean, "created_at": datetime.now(timezone.utc).isoformat(),
                   "started": time.monotonic(), "out": out, "cancel": threading.Event(),
                   "evaluations": [], "current_cutoff": None, "current_evaluation": None,
                   "result": None, "error": None}
            self.jobs[job_id] = job
            self.active_id = job_id
            write_json(out/"request.json", clean)
            self.executor.submit(self._run, job_id)
            return self.snapshot(job_id)

    def _update(self, job, **fields):
        with self.lock:
            job.update(fields)

    def _check_gate(self):
        if self.gate is not None:
            return self.gate()
        from invdes.inverse.quadrature_launch_gate import check_quadrature_launch_gate
        from invdes.inverse.angular_result_guard import validate_angular_evidence
        numerical = check_quadrature_launch_gate(self.root)
        angular = validate_angular_evidence(self.root)
        if not numerical["passed"] or not angular["passed"]:
            raise ValueError("Scientific readiness checks failed; no physics job was launched")
        return {"numerical": numerical, "angular": angular,
                "passed": True, "exploratory_only": True}

    def _manifest(self, job, evidence):
        paths = [self.root/"configs/geometry_spec.yaml",
                 self.root/"configs/pure_pwe_math_inverse_v1.json",
                 self.root/self.config["final_tolerance_source"]]
        # Record the full current numerical implementation, not only the wrapper.
        paths += sorted((self.root/"src/invdes").rglob("*.py"))
        paths += sorted((self.root/"scripts").glob("*.py"))
        return {"request": job["request"], "config": self.config, "gate": evidence,
                "created_at": job["created_at"], "seed": 0,
                "atlas_source_sha256": self.atlas["source_sha256"],
                "source_hashes": {str(p.relative_to(self.root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                "exploratory_review_acknowledged": True,
                "scope": "Local parameter search; no full-zone, continuum, unique inverse or COMSOL certificate."}

    def _run(self, job_id):
        job = self.jobs[job_id]
        request, out = job["request"], job["out"]

        def check_deadline():
            if job["cancel"].is_set():
                raise InterruptedError("Cancellation requested; completed checkpoints retained")
            if time.monotonic()-job["started"] >= request["runtime_minutes"]*60:
                raise TimeoutError("Runtime budget reached; completed checkpoints retained")

        try:
            self._update(job, status="running")
            check_deadline()
            evidence = self._check_gate()
            if not evidence.get("passed"):
                raise ValueError("Scientific readiness checks did not pass")
            manifest = self._manifest(job, evidence)
            write_json(out/"manifest.json", manifest)
            fingerprint = checksum(manifest)
            solver_kind = request.get("solver", "gp")
            if solver_kind == "gp":
                if self.gp is None:
                    raise ValueError("Frozen GP surrogate is unavailable in this environment")
                t_gp = time.perf_counter()
                self._update(job, phase="Evaluating GP surrogate")
                check_deadline()
                if request["mode"] == "forward":
                    result = self.gp.evaluate_forward(request["sides_um"], self.bounds, fingerprint)
                else:
                    result = self.gp.solve_inverse(
                        self.bounds,
                        fingerprint,
                        initial_sides_um=request["sides_um"],
                        target_edges_GHz=request.get("target_edges_GHz"),
                        target_gap_GHz=request.get("target_gap_GHz"),
                        start=request["start"],
                        tolerance_ghz=self.tolerance,
                    )
                with self.lock:
                    job["evaluations"].append({
                        "cutoff": "GP",
                        "sides_um": result["spectrum"]["sides_um"],
                        "gap_GHz": result["spectrum"]["gap_GHz"],
                        "elapsed_seconds": time.perf_counter() - t_gp,
                        "cached": False,
                    })
            else:
                from invdes.inverse.quadrature_forward import QuadratureForward
                from invdes.inverse.physics_trust_region import solve_gap_target
                from invdes.inverse.math_inverse_experiment import independent_assessment
                from invdes.utils import set_seed
                import torch
                if request["device"] == "cuda" and not torch.cuda.is_available():
                    raise ValueError("CUDA is not available; choose CPU")
                set_seed(0)
                factory = self.evaluator_factory or QuadratureForward
                forward = factory(self.config, out, fingerprint, device=request["device"], deadline_check=check_deadline)

                def evaluate(x, cutoff=20):
                    check_deadline()
                    # Expose the exact current checkpoint, not an arbitrary latest file.
                    identity = forward._identity_hash(forward._identity(x, cutoff))
                    self._update(job, phase=f"Computing M{cutoff} spectrum", current_cutoff=cutoff,
                                 current_evaluation=identity)
                    result = forward.evaluate(x, cutoff=cutoff)
                    with self.lock:
                        job["evaluations"].append({"cutoff": cutoff, "sides_um": result["sides_um"],
                                                   "gap_GHz": result["gap_GHz"],
                                                   "elapsed_seconds": result.get("call_elapsed_seconds", result["elapsed_seconds"]),
                                                   "cached": result.get("cached", False)})
                    return result

                x = (np.asarray(request["sides_um"])-self.bounds[:, 0])/np.diff(self.bounds).ravel()
                if request["mode"] == "forward":
                    result = {"origin": "fresh", "solver": "pwe", "mode": "forward", "spectrum": summarize_spectrum(evaluate(x)),
                              "assessment": None, "success": None}
                else:
                    target = request["target_gap_GHz"]
                    if "target_edges_GHz" in request and request["start"] == "atlas":
                        from invdes.inverse.edge_target import edges
                        chosen = min(self.catalog, key=lambda c: float(np.linalg.norm(
                            edges(c["search_spectrum"])-request["target_edges_GHz"])))
                        x = np.asarray(chosen["search_spectrum"]["normalized_x"]).copy()
                    elif request["start"] == "atlas":
                        x = self.proposals[int(np.argmin(abs(self.proposal_gaps-target)))].copy()
                    proposal = x.tolist()
                    controls = {k: self.config["trust_region"][k] for k in CONTROL_KEYS}
                    if "target_edges_GHz" in request:
                        from invdes.inverse.edge_target import solve_edges
                        search = solve_edges(evaluate, request["target_edges_GHz"], x,
                                             tolerance=self.config["internal_tolerance_GHz"])
                    else:
                        search = solve_gap_target(evaluate, target, x,
                                                  tolerance_ghz=self.config["internal_tolerance_GHz"], **controls)
                    m20 = evaluate(search["x"])
                    m25 = evaluate(search["x"], cutoff=25)
                    if "target_edges_GHz" in request:
                        from invdes.inverse.edge_target import assess_edges
                        assessment = assess_edges(m20, m25, request["target_edges_GHz"], self.tolerance)
                    else:
                        assessment = independent_assessment(m20, m25, target, self.tolerance)
                    result = {"origin": "fresh", "solver": "pwe", "mode": "inverse", "target_gap_GHz": target,
                              "proposal_normalized_x": proposal, "start_method": request["start"],
                              "spectrum": summarize_spectrum(m25), "search_spectrum": summarize_spectrum(m20),
                              "assessment": assessment, "search": search,
                              "success": bool(search["matched"] and assessment["matches_at_M25"]
                                              and assessment["passes_empirical_refinement_guard"])}
                if "target_edges_GHz" in request:
                    result["target_edges_GHz"] = request["target_edges_GHz"]
                    sides = result["spectrum"]["sides_um"]
                    result["vpc_pair"] = {"VPC1_sides_um": sides, "VPC2_sides_um": sides[::-1]}
                    result["topology"] = {"status": "not_evaluated", "topological_protection": "not_established"}
                    result["start_method"] = "nearest_saved_edge_pair" if request["start"] == "atlas" else "manual"
            result.update(id=job_id, source=f"results/studio_runs/{job_id}",
                          scientific_fingerprint=fingerprint, request=request)
            write_json(out/"result.json", result)
            self._update(job, status="complete", phase="Complete", result=result)
        except InterruptedError as exc:
            self._update(job, status="cancelled", phase="Cancelled at a safe checkpoint", error=str(exc))
        except TimeoutError as exc:
            self._update(job, status="timed_out", phase="Runtime budget reached", error=str(exc))
        except Exception as exc:
            write_json(out/"failure.json", {"type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc()})
            self._update(job, status="failed", phase="Stopped: computation or evidence check failed", error=str(exc))
        finally:
            self._update(job, finished=time.monotonic())
            write_json(out/"status.json", self.snapshot(job_id))

    def snapshot(self, job_id):
        with self.lock:
            if job_id not in self.jobs:
                raise KeyError("Unknown job")
            job = self.jobs[job_id]
            result = deepcopy({k: v for k, v in job.items() if k not in ("out", "cancel", "started", "finished")})
            result["elapsed_seconds"] = (job.get("finished", time.monotonic())-job["started"])
            out, current = job["out"], job["current_evaluation"]
        result["path_points_done"] = 0
        result["path_points_total"] = self.config["full_path_count"]
        if current:
            try:
                record = read_json(out/"evaluations"/(current+".json"))
                result["path_points_done"] = len(record["frequencies_GHz"])
            except (OSError, ValueError, KeyError):
                pass  # Atomic checkpoint may not yet exist during matrix assembly.
        return result

    def cancel(self, job_id):
        with self.lock:
            if job_id not in self.jobs:
                raise KeyError("Unknown job")
            job = self.jobs[job_id]
            if job["status"] not in TERMINAL:
                job["cancel"].set()
                job["phase"] = "Cancellation requested; waiting for a safe checkpoint"
        return self.snapshot(job_id)

    def close(self):
        with self.lock:
            self.closed = True
            for job in self.jobs.values():
                if job["status"] not in TERMINAL:
                    job["cancel"].set()
        self.executor.shutdown(wait=True, cancel_futures=False)
