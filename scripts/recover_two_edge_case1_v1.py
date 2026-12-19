"""Isolated Case1 continuation. The default preflight reads historical evidence only."""
import argparse
from contextlib import contextmanager, nullcontext
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

THREAD_ENV = {
    "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
    "MKL_THREADING_LAYER": "SEQUENTIAL",
}
os.environ.update(THREAD_ENV)

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from invdes.inverse.edge_target import edges, solve_edges, assess_edges
from invdes.inverse import recovery_forward, recovery_io
from invdes.inverse.recovery_forward import RecoveryQuadratureForward
from invdes.inverse.recovery_io import atomic_json_retry, checkpoint_candidates, checkpoint_sources
from invdes.studio.service import StudioService, checksum, summarize_spectrum

ORIGINAL = ROOT / "results/two_edge_validation_20261113_094209"
CASE = "atlas_target_00"
SEED = "atlas_target_02"
ORIGINAL_PID = 15156
LOCK_PATH = ROOT / "results/two_edge_recovery_locks" / f"{ORIGINAL.name}_{CASE}.lock"
PROTOCOL = {
    "internal_tolerance_GHz": .01, "final_per_edge_tolerance_GHz": .05,
    "search_budget": 36, "case_deadline_minutes": 60,
    "initialization": "nearest other saved geometry in edge space; exclude target",
    "ml": False, "comsol_fitting": False,
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def tree_hashes(directory):
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    return {str(path): digest(path) for path in sorted(directory.rglob("*")) if path.is_file()}


def changed_files(hashes):
    changed = []
    for name, expected in hashes.items():
        try:
            actual = digest(name)
        except OSError:
            actual = None
        if actual != expected:
            changed.append(name)
    return changed


@contextmanager
def case_lock(path):
    """Hold a nonblocking OS lock on a shared file for the lifetime of the run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the lock file in place. The OS releases its lock when the handle closes.
    with path.open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Case1 recovery worker lock unavailable at {path}") from exc
        yield


def require_original_worker_finished():
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL

    synchronize = 0x00100000
    handle = kernel.OpenProcess(synchronize, False, ORIGINAL_PID)
    if not handle:
        error = ctypes.get_last_error()
        if error == 87:  # The process ID is no longer present.
            return
        raise ctypes.WinError(error)
    try:
        status = kernel.WaitForSingleObject(handle, 0)
        if status == 258:  # WAIT_TIMEOUT: the process is still running.
            raise RuntimeError(f"Historical worker PID {ORIGINAL_PID} is still active")
        if status != 0:  # WAIT_OBJECT_0: the process has exited.
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel.CloseHandle(handle)


def validate_record(forward, record, path):
    supplied = record["identity"]
    x = np.asarray([float.fromhex(v) for v in supplied["normalized_x_hex"]], dtype=float)
    cutoff = supplied["cutoff"]
    if type(cutoff) is not int or cutoff not in (
        forward.config["search_cutoff"], forward.config["independent_check_cutoff"],
    ):
        raise ValueError("Unexpected checkpoint cutoff")
    sides = forward.sides_from_x(x)
    identity = forward._identity(x, cutoff)
    identity_hash = forward._identity_hash(identity)
    if path.name != f"{identity_hash}.json":
        raise ValueError("Canonical filename disagrees with the frozen checkpoint identity")
    if checksum(supplied) != identity_hash:
        raise ValueError("Historical scientific fingerprint or exact configuration/identity differs")
    forward._validate_checkpoint(record, identity, identity_hash, x, sides, cutoff, path)


def select_checkpoints(forward, directory, evidence):
    """Choose a validated record per canonical checkpoint for preflight and for launch."""
    selected, unresolved = [], []
    for canonical in checkpoint_sources(directory):
        decoded = dict(checkpoint_candidates(canonical))
        candidates = []
        for source in (canonical, canonical.with_suffix(".json.tmp")):
            if source not in decoded and not source.is_file():
                continue
            metadata = {"source": str(source), "canonical_source": str(canonical),
                        "source_sha256": digest(source)}
            try:
                if source not in decoded:
                    raise ValueError("Unreadable or malformed JSON checkpoint")
                record = decoded[source]
                validate_record(forward, record, canonical)
                metadata.update(identity_hash=record["identity_hash"],
                                completed_path_points=len(record["frequencies_GHz"]),
                                finalized="result" in record, disposition="valid")
                candidates.append((source, record, metadata))
            except (AttributeError, KeyError, OverflowError, TypeError, ValueError) as exc:
                metadata.update(disposition="rejected", reason=str(exc))
            evidence.append(metadata)
        if not candidates:
            unresolved.append(str(canonical))
            continue
        _, record, metadata = max(
            candidates, key=lambda candidate: (candidate[2]["completed_path_points"], candidate[2]["finalized"]),
        )
        metadata["disposition"] = "selected"
        destination = forward.output / canonical.name
        moved = deepcopy(record)
        changed_fields = []
        if "result" in moved:
            moved["result"]["evaluation_path"] = str(destination.resolve())
            moved["payload_sha256"] = forward._payload_hash(moved)
            changed_fields = ["result.evaluation_path", "payload_sha256"]
        validate_record(forward, moved, destination)
        metadata.update(recovery_path=str(destination), changed_fields=changed_fields,
                        historical_payload_sha256=record["payload_sha256"],
                        recovery_payload_sha256=moved["payload_sha256"])
        selected.append((destination, moved, metadata))
    if unresolved or not selected:
        raise RuntimeError(f"No usable checkpoint for the historical replay: {unresolved or directory}")
    return selected


def validate_seed_replay(forward, seed_x, selected):
    """The exact start and both finite-difference probes were already attempted."""
    # SciPy TRF nudges exact bounds inward. This archived seed is interior.
    if np.any(seed_x <= 0) or np.any(seed_x >= 1):
        raise ValueError("Archived Case1 seed must be interior")
    probes = [seed_x]
    for axis in range(2):
        point = seed_x.copy()
        point[axis] += .001 if point[axis] <= .999 else -.001
        probes.append(point)
    expected = [forward._identity_hash(forward._identity(point, 20)) for point in probes]
    by_identity = {record["identity_hash"]: record for _, record, _ in selected}
    if set(by_identity) != set(expected):
        raise ValueError("Historical checkpoints differ from the exact seed and its two search probes")
    if any("result" not in by_identity[key] for key in expected[:2]):
        raise ValueError("Historical seed and first probe must both have finalized spectra")
    if not by_identity[expected[2]]["frequencies_GHz"]:
        raise ValueError("The interrupted probe has no completed path points")


def prepare(output, manifest, deadline_check=None):
    source_manifest = ORIGINAL / "manifest.json"
    original_hashes = tree_hashes(ORIGINAL)
    fingerprint = original_hashes[str(source_manifest)]
    old = read_json(source_manifest)
    summary = read_json(ORIGINAL / "summary.json")
    if old["protocol"] != "two_edge_validation_v1" or any(
        old[key] != value for key, value in PROTOCOL.items()
    ):
        raise ValueError("Historical protocol or acceptance thresholds differ")
    if (summary["status"] != "complete" or not summary["protected_hashes_unchanged"]
            or Path(summary["output"]).resolve() != ORIGINAL):
        raise ValueError("Historical worker summary does not certify the original run complete")
    require_original_worker_finished()
    row, = (entry for entry in summary["cases"] if entry["id"] == CASE)
    failed = read_json(ORIGINAL / CASE / "failure.json")
    if (row["success"] is not False or row["seed_id"] != SEED
            or "[WinError 5]" not in row["error"] or "_save_checkpoint" not in row["traceback"]
            or any(row[key] != value for key, value in failed.items())):
        raise ValueError("Historical Case1 failure differs from the interrupted checkpoint write")
    berry_path = Path(summary["berry"]["directory"]).resolve()
    check_output(output, berry_path, allow_existing=True)
    berry_hashes = tree_hashes(berry_path)

    protected_hashes = {str(ROOT / name): sha for name, sha in old["protected"].items()}
    frozen_code_hashes = {str(ROOT / name): sha for name, sha in old["code_hashes"].items()}
    gate_hashes = old["gate"]["angular"]["evidence_hashes"]
    recovery_code_hashes = {
        str(Path(name).resolve()): digest(name)
        for name in (__file__, recovery_forward.__file__, recovery_io.__file__)
    }
    manifest.update(
        historical_manifest=str(source_manifest), historical_manifest_sha256=fingerprint,
        original_worker_pid=ORIGINAL_PID, historical_case=CASE,
        historical_case_elapsed_seconds=row["elapsed_seconds"],
        historical_run_hashes=original_hashes, historical_berry_directory=str(berry_path),
        historical_berry_hashes=berry_hashes, historical_protected_hashes=protected_hashes,
        historical_protocol_code_hashes=frozen_code_hashes, historical_gate_hashes=gate_hashes,
        recovery_code_hashes=recovery_code_hashes, checkpoint_evidence=[],
    )
    verify_sources(manifest)

    service = StudioService(ROOT)
    try:
        gate = service._check_gate()
        if not gate["passed"] or gate != old["gate"]:
            raise ValueError("Current scientific readiness evidence differs from the historical gate")
        case, = (entry for entry in service.catalog if entry["id"] == CASE)
        target = edges(case["spectrum"])
        archived_target, = (entry for entry in old["targets"] if entry["id"] == CASE)
        if target.tolist() != row["target_edges_GHz"] or target.tolist() != archived_target["target_edges_GHz"]:
            raise ValueError("Case1 target differs from the historical summary or manifest")
        others = [entry for entry in service.catalog if entry["id"] != CASE]
        seed = min(others, key=lambda entry: np.linalg.norm(edges(entry["search_spectrum"]) - target))
        if seed["id"] != row["seed_id"]:
            raise ValueError("The nearest-other seed differs from the historical summary")
        seed_x = np.asarray(seed["spectrum"]["normalized_x"], dtype=float)

        config = service.config
        if (config["search_cutoff"], config["independent_check_cutoff"], config["full_path_count"],
                config["internal_tolerance_GHz"], service.tolerance) != (20, 25, 281, .01, .05):
            raise ValueError("Current configuration differs from the frozen Case1 controls")
        forward = RecoveryQuadratureForward(config, output, fingerprint, device="cuda",
                                            deadline_check=deadline_check)
        selected = select_checkpoints(forward, ORIGINAL / CASE / "evaluations", manifest["checkpoint_evidence"])
        validate_seed_replay(forward, seed_x, selected)
        manifest.update(
            scientific_fingerprint=fingerprint, gate_passed=True, target_edges_GHz=target.tolist(),
            seed_id=seed["id"], seed_normalized_x=seed_x.tolist(), recovery_config=config,
            recovery_config_sha256=checksum(config), search_cutoff_M=config["search_cutoff"],
            independent_check_cutoff_M=config["independent_check_cutoff"],
        )
        verify_sources(manifest)
        return forward, target, seed_x, selected
    finally:
        service.close()


def source_changes(manifest):
    changes = {}
    for label in ("historical_run_hashes", "historical_berry_hashes", "historical_protected_hashes",
                  "historical_protocol_code_hashes", "historical_gate_hashes", "recovery_code_hashes"):
        hashes = manifest[label]
        changed = set(changed_files(hashes))
        if label in ("historical_run_hashes", "historical_berry_hashes"):
            directory = ORIGINAL if label == "historical_run_hashes" else Path(manifest["historical_berry_directory"])
            current = {str(path) for path in directory.rglob("*") if path.is_file()}
            changed.update(current.difference(hashes))
        changes[label] = sorted(changed)
    return changes


def verify_sources(manifest):
    changes = source_changes(manifest)
    manifest["changed_sources"] = changes
    manifest["source_hashes_unchanged"] = not any(changes.values())
    if not manifest["source_hashes_unchanged"]:
        raise RuntimeError(f"Recovery source integrity failed: {changes}")


def check_output(output, *additional_protected, allow_existing=False):
    protected = (
        ORIGINAL, LOCK_PATH.parent,
        *(ROOT / "results" / name for name in (
            "pure_pwe_atlas_validation_v1", "pure_pwe_multistart_v1",
            "energy_pwe_full_validation", "valley_waveguide_feasibility_v1", "predicted_valleys",
        )),
        *additional_protected,
    )
    if (output.exists() and not allow_existing) or any(output.is_relative_to(path) for path in protected):
        raise ValueError(f"Recovery output must be a new folder outside historical evidence: {output}")


def new_manifest():
    return {
        "protocol": "two_edge_case1_recovery_v1", "status": "preflight_only", "success": False,
        **PROTOCOL, "device": "cuda", "float_dtype": "float64", "complex_dtype": "complex128",
        "thread_environment": THREAD_ENV,
    }


def recover(output, manifest):
    start = time.monotonic()

    def deadline():
        if time.monotonic() - start >= PROTOCOL["case_deadline_minutes"] * 60:
            raise TimeoutError("Case1 recovery deadline reached; saved checkpoints retained")

    try:
        forward, target, seed_x, selected = prepare(output, manifest, deadline)
        manifest["status"] = "running"
        atomic_json_retry(output / "manifest.json", manifest)
        for path, record, metadata in selected:
            atomic_json_retry(path, record)
            metadata["recovery_file_sha256_at_import"] = digest(path)
        atomic_json_retry(output / "manifest.json", manifest)

        def evaluate(x):
            deadline()
            result = forward.evaluate(x, cutoff=20)
            response = edges(result)
            atomic_json_retry(output / "progress.json", {
                "x": x.tolist(), "edges_GHz": response.tolist(), "error_GHz": (response-target).tolist(),
                "recovery_elapsed_seconds": time.monotonic()-start,
                "cached": result["cached"], "resumed_point_count": result["resumed_point_count"],
            })
            return result

        search = solve_edges(evaluate, target, seed_x, tolerance=PROTOCOL["internal_tolerance_GHz"],
                             budget=PROTOCOL["search_budget"])
        deadline()
        m20 = forward.evaluate(search["x"], cutoff=20)
        deadline()
        m25 = forward.evaluate(search["x"], cutoff=25)
        deadline()
        assessment = assess_edges(m20, m25, target, tolerance=PROTOCOL["final_per_edge_tolerance_GHz"])
        success = bool(search["matched"] and assessment["matches_at_M25"]
                       and assessment["passes_empirical_refinement_guard"])
        result = {
            "id": CASE, "target_edges_GHz": target.tolist(), "seed_id": SEED,
            "success": success, "search": search, "assessment": assessment,
            "spectrum": summarize_spectrum(m25), "search_spectrum": summarize_spectrum(m20),
            "historical_case_elapsed_seconds": manifest["historical_case_elapsed_seconds"],
            "recovery_elapsed_seconds": time.monotonic()-start,
        }
        verify_sources(manifest)
        atomic_json_retry(output / "result.json", result)
        manifest.update(status="complete", success=success)
    except Exception as exc:
        manifest.update(status="failed", success=False, error=str(exc), traceback=traceback.format_exc())
        if getattr(exc, "recovery_temp_path", None):
            manifest["recovery_temp_path"] = exc.recovery_temp_path
        if "historical_run_hashes" in manifest:
            try:
                verify_sources(manifest)
            except RuntimeError:
                pass  # The manifest already records the exact changed paths.
        atomic_json_retry(output / "failure.json", manifest)
        raise
    finally:
        manifest["recovery_elapsed_seconds"] = time.monotonic() - start
        atomic_json_retry(output / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="perform PWE recovery; default only preflights")
    parser.add_argument("--output", type=Path, help="new recovery folder (must not already exist)")
    args = parser.parse_args()
    output = (args.output or ROOT / "results/two_edge_case1_recovery_20261113_v1").resolve()
    check_output(output)
    manifest = new_manifest()
    with case_lock(LOCK_PATH) if args.run else nullcontext():
        if args.run:
            output.mkdir(parents=True, exist_ok=False)
            recover(output, manifest)
        else:
            prepare(output, manifest)
            report_keys = ("historical_manifest_sha256", "target_edges_GHz", "seed_id", "seed_normalized_x",
                           "checkpoint_evidence", "recovery_config_sha256", "recovery_code_hashes",
                           "source_hashes_unchanged")
            print(json.dumps({"preflight": "passed", "output_if_run": str(output),
                              **{key: manifest[key] for key in report_keys}}, indent=2))


if __name__ == "__main__":
    main()
