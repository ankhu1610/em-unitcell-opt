"""Case2 A1 benchmark gated by the passing v2 derivative audit."""
import argparse
from pathlib import Path

import audit_two_edge_jacobian_v2 as audit
from benchmark_two_edge_jacobian_v1 import benchmark

frozen = audit.frozen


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
                or not audit.v1.branch_reliable(record["result"], config)):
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
    audit.v1.check_sources({**hashes, **implementation})
    identity = {"protocol": "case2_two_edge_jacobian_benchmark_v2", "method": args.method,
                "config": config, "source_hashes": hashes, "implementation_hashes": implementation}
    manifest = {**identity, "checkpoint_fingerprint": frozen.checksum(identity), "status": "running", "passed": False}
    output = audit.ROOT / f"results/two_edge_jacobian_case2_{args.method}_20261113_v2"
    if not args.run and not args.resume:
        print(f"Case2 {args.method} benchmark preflight passed. Output: {output}")
        return
    with frozen.case_lock(audit.v1.LOCK):
        def work(deadline):
            return audit.json_payload(benchmark(output, manifest, config, target, seed, args.method, deadline))
        if not audit.v1.execute(output, manifest, work, resume=args.resume):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
