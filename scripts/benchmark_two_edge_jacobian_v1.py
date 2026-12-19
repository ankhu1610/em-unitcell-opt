"""First isolated Case2 comparison of the A1 optimizer and frozen FD control."""
import argparse
from pathlib import Path
from time import monotonic

import audit_two_edge_jacobian_v1 as audit

frozen = audit.frozen

from invdes.inverse.edge_jacobian_v1 import EdgeJacobian
from invdes.inverse.edge_target_analytic_v1 import solve_edges_analytic


def benchmark(output, manifest, config, target, seed, method, deadline):
    forward = frozen.RecoveryQuadratureForward(
        config, output, manifest["checkpoint_fingerprint"], device="cuda", deadline_check=deadline,
    )
    callback = EdgeJacobian(forward) if method == "analytic" else None
    calls = []

    def evaluate(x, cutoff=20, phase="search"):
        deadline()
        start = monotonic()
        result = forward.evaluate(x, cutoff=cutoff)
        calls.append({
            "phase": phase, "cutoff": cutoff, "x": result["normalized_x"],
            "identity_hash": result["identity_hash"], "cached": result["cached"],
            "resumed_point_count": result["resumed_point_count"], "wall_seconds": monotonic() - start,
        })
        frozen.atomic_json_retry(output / "progress.json", {"calls": calls})
        return result

    started = monotonic()
    if callback is None:
        search = frozen.solve_edges(evaluate, target, seed, tolerance=.01, budget=36)
    else:
        search = solve_edges_analytic(evaluate, callback, target, seed, tolerance=.01, budget=36)
    search_seconds = monotonic() - started
    started = monotonic()
    m20 = evaluate(search["x"], phase="final_M20")
    m25 = evaluate(search["x"], cutoff=25, phase="final_M25")
    deadline()
    assessment = frozen.assess_edges(m20, m25, target, tolerance=.05)
    passed = bool(search["matched"] and assessment["matches_at_M25"]
                  and assessment["passes_empirical_refinement_guard"])
    return {
        "id": "atlas_target_01", "passed": passed, "method": method, "target_edges_GHz": target,
        "seed_x": seed, "search": search, "assessment": assessment,
        "spectrum": frozen.summarize_spectrum(m25), "search_spectrum": frozen.summarize_spectrum(m20),
        "search_wall_seconds": search_seconds, "verification_wall_seconds": monotonic() - started,
        "calls": calls, "fresh_search_full_paths": sum(row["phase"] == "search" and not row["cached"]
                                                      and not row["resumed_point_count"] for row in calls),
        "cached_search_paths": sum(row["phase"] == "search" and row["cached"] for row in calls),
        "resumed_search_paths": sum(row["phase"] == "search" and not row["cached"]
                                    and row["resumed_point_count"] > 0 for row in calls),
        "scope": "One Case2 experiment. Resumed attempts and historical timings are unsuitable for a controlled speedup.",
    }


def audited_evidence(config, hashes, implementation):
    manifest_path = audit.OUTPUT / "manifest.json"
    result_path = audit.OUTPUT / "result.json"
    prior = frozen.read_json(manifest_path)
    expected = audit.make_manifest(config, hashes, implementation)
    if (prior["status"] != "complete" or prior["passed"] is not True
            or prior["checkpoint_fingerprint"] != expected["checkpoint_fingerprint"]
            or prior["result_sha256"] != frozen.digest(result_path)):
        raise ValueError("Case2 benchmark requires the passing A1 audit with unchanged provenance")
    result = frozen.read_json(result_path)
    negatives = result["first_base_global_central"]["negative_full_paths"]
    if (result["passed"] is not True or result["first_base_global_central"]["comparison"]["passes"] is not True
            or len(negatives) != 2 or not all(row["reliable"] for row in negatives)):
        raise ValueError("A1 global derivative audit did not pass")
    validator = frozen.RecoveryQuadratureForward(config, audit.OUTPUT, prior["checkpoint_fingerprint"])
    for row in negatives:
        path = Path(row["path"]).resolve()
        if path.parent != validator.output or frozen.digest(path) != row["sha256"]:
            raise ValueError("Audited negative full path changed")
        record = frozen.read_json(path)
        frozen.validate_record(validator, record, path)
        if (record["result"]["normalized_x"] != row["x"]
                or record["result"]["cutoff"] != 20
                or not audit.branch_reliable(record["result"], config)):
            raise ValueError("Audited negative full path no longer matches the frozen branch")
    return {str(manifest_path): frozen.digest(manifest_path), str(result_path): prior["result_sha256"],
            **{row["path"]: row["sha256"] for row in negatives}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("analytic", "fd"), default="analytic")
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--run", action="store_true")
    operation.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config, groups, verified, hashes, implementation = audit.preflight()
    historical = frozen.read_json(frozen.ORIGINAL / "atlas_target_01/result.json")
    target = historical["target_edges_GHz"]
    seed = verified[groups[0]["base"]["path"]]["normalized_x"]
    if seed != historical["search"]["trace"][0]["x"] or historical["seed_id"] == historical["id"]:
        raise ValueError("Case2 benchmark seed disagrees with the historical start")
    hashes.update(audited_evidence(config, hashes, implementation))
    implementation[str(Path(__file__).resolve())] = frozen.digest(__file__)
    audit.check_sources({**hashes, **implementation})
    identity = {"protocol": "case2_two_edge_jacobian_benchmark_v1", "method": args.method,
                "config": config, "source_hashes": hashes, "implementation_hashes": implementation}
    manifest = {**identity, "checkpoint_fingerprint": frozen.checksum(identity), "status": "running", "passed": False}
    output = audit.ROOT / f"results/two_edge_jacobian_case2_{args.method}_20261113_v1"
    if not args.run and not args.resume:
        print(f"Case2 {args.method} benchmark preflight passed. Output: {output}")
        return
    with frozen.case_lock(audit.LOCK):
        def work(deadline):
            return benchmark(output, manifest, config, target, seed, args.method, deadline)
        if not audit.execute(output, manifest, work, resume=args.resume):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
