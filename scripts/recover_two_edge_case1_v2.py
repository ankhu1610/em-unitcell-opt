"""Isolated Case1 continuation using checkpoints from both historical attempts."""
import argparse
from pathlib import Path
import json
import sys
import time
import traceback

import recover_two_edge_case1_v1 as first
import two_edge_recovery_awake as awake

PRIOR = first.ROOT / "results/two_edge_case1_recovery_20261113_v1"
OUTPUT = first.ROOT / "results/two_edge_case1_recovery_20261113_v2"
PRIOR_TIMEOUT = "Case1 recovery deadline reached; saved checkpoints retained"


def merge_checkpoints(original, prior):
    """Preserve consistent prefixes and use the most complete record per identity."""
    winners = {}
    for path, record, metadata in [*original, *prior]:
        existing = winners.get(path)
        if existing is not None:
            old = existing[1]
            shared = min(len(old["frequencies_GHz"]), len(record["frequencies_GHz"]))
            for field in ("frequencies_GHz", "point_diagnostics"):
                if old[field][:shared] != record[field][:shared]:
                    raise ValueError(f"Checkpoint prefix disagrees across attempts: {path.name} ({field})")
            if "result" in old and "result" in record and old != record:
                raise ValueError(f"Finalized checkpoint payload disagrees across attempts: {path.name}")
        rank = (len(record["frequencies_GHz"]), "result" in record)
        if existing is None or rank > (len(old["frequencies_GHz"]), "result" in old):
            if existing is not None:
                existing[2]["merge_disposition"] = "superseded"
            metadata["merge_disposition"] = "selected"
            winners[path] = (path, record, metadata)
        else:
            metadata["merge_disposition"] = "superseded"
    return list(winners.values())


def verify_sources(manifest):
    changes = first.source_changes(manifest)
    current_paths = {str(path) for path in PRIOR.rglob("*") if path.is_file()}
    hashes = manifest["prior_recovery_run_hashes"]
    changes["prior_recovery_run_hashes"] = sorted(current_paths.difference(hashes) | set(first.changed_files(hashes)))
    for key in ("prior_recovery_code_hashes", "continuation_code_hashes"):
        changes[key] = first.changed_files(manifest[key])
    manifest["changed_sources"] = changes
    manifest["source_hashes_unchanged"] = not any(changes.values())
    if not manifest["source_hashes_unchanged"]:
        raise RuntimeError(f"Recovery source integrity failed: {changes}")


def prepare(output, manifest, deadline=None):
    first.check_output(output, PRIOR, allow_existing=True)
    forward, target, seed_x, original = first.prepare(output, manifest, deadline)
    hashes = first.tree_hashes(PRIOR)
    previous_manifest = PRIOR / "manifest.json"
    saved = first.read_json(previous_manifest)
    failure = first.read_json(PRIOR / "failure.json")
    for key in (*first.PROTOCOL, "historical_manifest_sha256", "scientific_fingerprint",
                "historical_case", "target_edges_GHz", "seed_id", "seed_normalized_x",
                "recovery_config_sha256", "search_cutoff_M", "independent_check_cutoff_M",
                "thread_environment", "device", "float_dtype", "complex_dtype", "gate_passed",
                "historical_run_hashes", "historical_berry_hashes", "historical_protected_hashes",
                "historical_protocol_code_hashes", "historical_gate_hashes"):
        if first.checksum(saved[key]) != first.checksum(manifest[key]):
            raise ValueError(f"Prior recovery identity differs at {key}")
    if first.checksum(saved["recovery_config"]) != manifest["recovery_config_sha256"]:
        raise ValueError("Prior recovery config differs from its recorded hash")
    if (saved["protocol"] != "two_edge_case1_recovery_v1" or saved["status"] != "failed"
            or saved["success"] is not False or not saved["source_hashes_unchanged"]
            or saved["error"] != PRIOR_TIMEOUT or "TimeoutError" not in saved["traceback"]
            or any(saved[key] != value for key, value in failure.items())
            or (PRIOR / "result.json").exists()):
        raise ValueError("Prior recovery must remain the recorded deadline failure")
    if saved["recovery_elapsed_seconds"] < first.PROTOCOL["case_deadline_minutes"] * 60:
        raise ValueError("Prior deadline failure elapsed time is inconsistent")
    if saved["recovery_code_hashes"] != manifest["recovery_code_hashes"]:
        raise ValueError("Prior recovery code has changed since its launch")

    evidence = []
    manifest.update(
        prior_recovery_manifest=str(previous_manifest),
        prior_recovery_manifest_sha256=hashes[str(previous_manifest)],
        prior_recovery_status=saved["status"], prior_recovery_error=saved["error"],
        prior_recovery_elapsed_seconds=saved["recovery_elapsed_seconds"],
        prior_recovery_run_hashes=hashes, prior_recovery_code_hashes=saved["recovery_code_hashes"],
        continuation_code_hashes={str(Path(path).resolve()): first.digest(path)
                                  for path in (__file__, awake.__file__)},
        prior_recovery_checkpoint_evidence=evidence,
    )
    prior = first.select_checkpoints(forward, PRIOR / "evaluations", evidence)
    if any(row["disposition"] == "rejected" for row in [*manifest["checkpoint_evidence"], *evidence]):
        raise ValueError("One or more archived checkpoint candidates failed strict validation")
    prior_ids = {path for path, _, _ in prior}
    original_ids = {path for path, _, _ in original}
    if not original_ids.issubset(prior_ids):
        raise ValueError("Prior recovery is missing an imported historical identity")
    selected = merge_checkpoints(original, prior)
    manifest["imported_checkpoints"] = [meta for _, _, meta in selected]
    manifest["prior_recovery_additional_checkpoints"] = [
        meta for path, _, meta in prior if path not in original_ids
    ]
    verify_sources(manifest)
    return forward, target, seed_x, selected


def new_manifest():
    manifest = first.new_manifest()
    manifest.update(
        protocol="two_edge_case1_recovery_v2", recovery_attempt=2,
        deadline_policy="Fresh 60-minute monotonic deadline for attempt 2. Historical wall times are separate.",
        awake_policy="Windows system and display execution request for up to the same 60-minute attempt window.",
    )
    return manifest


def recover(output, manifest):
    start = time.monotonic()
    seconds = first.PROTOCOL["case_deadline_minutes"] * 60

    def deadline():
        if time.monotonic() - start >= seconds:
            raise TimeoutError("Case1 recovery attempt 2 deadline reached; saved checkpoints retained")

    manifest["awake_execution_state"] = {}
    try:
        with awake.keep_awake(seconds, state=manifest["awake_execution_state"]):
            forward, target, seed_x, selected = prepare(output, manifest, deadline)
            manifest["status"] = "running"
            first.atomic_json_retry(output / "manifest.json", manifest)
            for path, record, metadata in selected:
                first.atomic_json_retry(path, record)
                metadata["recovery_file_sha256_at_import"] = first.digest(path)
            first.atomic_json_retry(output / "manifest.json", manifest)

            def evaluate(x):
                deadline()
                result = forward.evaluate(x, cutoff=20)
                response = first.edges(result)
                first.atomic_json_retry(output / "progress.json", {
                    "x": x.tolist(), "edges_GHz": response.tolist(),
                    "error_GHz": (response - target).tolist(),
                    "recovery_elapsed_seconds": time.monotonic() - start,
                    "cached": result["cached"], "resumed_point_count": result["resumed_point_count"],
                })
                return result

            search = first.solve_edges(evaluate, target, seed_x, tolerance=first.PROTOCOL["internal_tolerance_GHz"],
                                       budget=first.PROTOCOL["search_budget"])
            deadline()
            m20 = forward.evaluate(search["x"], cutoff=20)
            deadline()
            m25 = forward.evaluate(search["x"], cutoff=25)
            deadline()
            assessment = first.assess_edges(m20, m25, target,
                                            tolerance=first.PROTOCOL["final_per_edge_tolerance_GHz"])
            success = bool(search["matched"] and assessment["matches_at_M25"]
                           and assessment["passes_empirical_refinement_guard"])
            result = {
                "id": first.CASE, "target_edges_GHz": target.tolist(), "seed_id": first.SEED,
                "success": success, "search": search, "assessment": assessment,
                "spectrum": first.summarize_spectrum(m25), "search_spectrum": first.summarize_spectrum(m20),
                "historical_case_elapsed_seconds": manifest["historical_case_elapsed_seconds"],
                "prior_recovery_elapsed_seconds": manifest["prior_recovery_elapsed_seconds"],
                "recovery_elapsed_seconds": time.monotonic() - start,
            }
        manifest["recovery_output_checkpoint_hashes"] = first.tree_hashes(output / "evaluations")
        verify_sources(manifest)
        first.atomic_json_retry(output / "result.json", result)
        manifest.update(status="complete", success=success)
    except Exception as exc:
        manifest.update(status="failed", success=False, error=str(exc), traceback=traceback.format_exc())
        if getattr(exc, "recovery_temp_path", None):
            manifest["recovery_temp_path"] = exc.recovery_temp_path
        if "prior_recovery_run_hashes" in manifest:
            try:
                verify_sources(manifest)
            except RuntimeError:
                pass  # The manifest already contains the exact paths that changed.
        evaluation_dir = output / "evaluations"
        try:
            if evaluation_dir.is_dir():
                manifest["recovery_output_checkpoint_hashes"] = first.tree_hashes(evaluation_dir)
        except OSError as hash_error:
            manifest["checkpoint_hash_error"] = repr(hash_error)
        try:
            first.atomic_json_retry(output / "failure.json", manifest)
        except OSError as write_error:
            exc.add_note(f"Could not persist the recovery failure record: {write_error!r}")
        raise
    finally:
        manifest["recovery_elapsed_seconds"] = time.monotonic() - start
        active_error = sys.exc_info()[1]
        try:
            first.atomic_json_retry(output / "manifest.json", manifest)
        except OSError as write_error:
            if active_error is None:
                raise
            active_error.add_note(f"Could not persist the recovery manifest: {write_error!r}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="run the recovery; default is read-only preflight")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="new recovery folder")
    args = parser.parse_args()
    output = args.output.resolve()
    first.check_output(output, PRIOR)
    manifest = new_manifest()
    if args.run:
        with first.case_lock(first.LOCK_PATH):
            output.mkdir(parents=True, exist_ok=False)
            recover(output, manifest)
    else:
        prepare(output, manifest)
        keys = ("historical_manifest_sha256", "prior_recovery_manifest_sha256", "prior_recovery_status",
                "target_edges_GHz", "seed_id", "seed_normalized_x", "source_hashes_unchanged",
                "imported_checkpoints")
        print(json.dumps({"preflight": "passed", "output_if_run": str(output),
                          **{key: manifest[key] for key in keys}}, indent=2))


if __name__ == "__main__":
    main()
