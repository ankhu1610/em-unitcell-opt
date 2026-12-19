"""Case2 A1 derivative audit with durable, strict JSON stage evidence."""
import argparse
from pathlib import Path

import audit_two_edge_jacobian_v1 as v1

frozen = v1.frozen
np = v1.np
ROOT = v1.ROOT
OUTPUT = ROOT / "results/two_edge_jacobian_audit_20261113_v2"
FAILED_MANIFEST = v1.OUTPUT / "manifest.json"
FAILED_MANIFEST_SHA256 = "1b30fd135011b3a219d7893767052c5851d3f532550c305ed9fd486b4a0c61b0"
V1_BENCHMARK = ROOT / "scripts/benchmark_two_edge_jacobian_v1.py"
V1_BENCHMARK_SHA256 = "e76c41ca8bbdb5461ad7b5415972546fabcd1f929f4d40180d54ddd6ad8e2818"


def json_payload(value):
    """Convert supported numerical values while preserving strict JSON types."""
    if type(value) in (str, bool, int) or value is None:
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if type(value) is float or isinstance(value, np.floating):
        value = float(value)
        if not np.isfinite(value):
            raise ValueError("Nonfinite value in A1 JSON evidence")
        return value
    if type(value) in (list, tuple):
        return [json_payload(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_payload(value.tolist())
    if type(value) is dict and all(type(key) is str for key in value):
        return {key: json_payload(item) for key, item in value.items()}
    raise TypeError(f"Unsupported A1 JSON evidence type: {type(value).__name__}")


def save_evidence(path, value):
    frozen.atomic_json_retry(path, json_payload(value))


def preflight():
    config, groups, verified, hashes, implementation = v1.preflight()
    v1.check_sources({str(FAILED_MANIFEST): FAILED_MANIFEST_SHA256,
                      str(V1_BENCHMARK): V1_BENCHMARK_SHA256})
    previous = frozen.read_json(FAILED_MANIFEST)
    if (previous["status"] != "failed" or previous["passed"] is not False
            or previous["error"] != "Object of type bool is not JSON serializable"
            or previous["source_hashes"] != hashes or previous["implementation_hashes"] != implementation):
        raise ValueError("Failed A1 v1 attempt does not match frozen provenance")
    hashes[str(FAILED_MANIFEST)] = FAILED_MANIFEST_SHA256
    implementation[str(V1_BENCHMARK)] = V1_BENCHMARK_SHA256
    implementation[str(Path(__file__).resolve())] = frozen.digest(__file__)
    v1.check_sources({**hashes, **implementation})
    return config, groups, verified, hashes, implementation


def make_manifest(config, hashes, implementation):
    identity = {"protocol": "case2_two_edge_jacobian_audit_v2", "config": config, "source_hashes": hashes,
                "implementation_hashes": implementation}
    return {**identity, "checkpoint_fingerprint": frozen.checksum(identity), "status": "running", "passed": False,
            "prior_failed_manifest": str(FAILED_MANIFEST), "prior_failed_manifest_sha256": FAILED_MANIFEST_SHA256,
            "resume_policy": "Recompute fixed-k audit stages. Reuse exact, validated full-path checkpoints."}


def audit(output, manifest, config, groups, verified, deadline):
    archive_fingerprint = next(iter(verified.values()))["scientific_fingerprint"]
    archived_forward = frozen.RecoveryQuadratureForward(config, output, archive_fingerprint, deadline_check=deadline)
    forward = frozen.RecoveryQuadratureForward(config, output, manifest["checkpoint_fingerprint"],
                                                device="cuda", deadline_check=deadline)
    callback = v1.EdgeJacobian(archived_forward)
    all_fixed, derivative, negatives = [], [], []
    fixed_path = output / "fixed_k.json"

    for group in groups:
        base = v1.fixed_comparison(callback, verified[group["base"]["path"]], config)
        probes = []
        for probe in group["probes"]:
            row = v1.fixed_comparison(callback, verified[probe["record"]["path"]], config)
            secant = (np.asarray(row["global_edges_GHz"]) - base["global_edges_GHz"]) / v1.STEPS[0]
            probes.append({**row, "axis": probe["axis"], "archived_forward_secant": secant.tolist()})
        all_fixed.append({"base": base, "probes": probes})
        save_evidence(fixed_path, {"archived": all_fixed, "derivative": derivative})
    if not all(group["base"]["passes"] and all(row["passes"] for row in group["probes"]) for group in all_fixed):
        raise ValueError("Archived fixed-k versus global comparison or branch check failed")

    for group in (groups[0], groups[-1]):
        base = verified[group["base"]["path"]]
        info = callback(base)
        checked = v1.central_checks(callback, base, info["jacobian_GHz_per_normalized_x"], config)
        derivative.append({"x": base["normalized_x"], "analytic": info, "fixed_k_central": checked})
        save_evidence(fixed_path, {"archived": all_fixed, "derivative": derivative})
    if not all(row["analytic"]["reliable"] and row["fixed_k_central"]["passes"] for row in derivative):
        raise ValueError("Predeclared fixed-k derivative check failed")

    group = groups[0]
    base = verified[group["base"]["path"]]
    x = np.asarray(base["normalized_x"])
    matrix = np.empty((2, 2))
    for probe in group["probes"]:
        axis = probe["axis"]
        point = x.copy()
        point[axis] -= v1.STEPS[0]
        deadline()
        negative = forward.evaluate(point, cutoff=config["search_cutoff"])
        positive = verified[probe["record"]["path"]]
        matrix[:, axis] = (frozen.edges(positive) - frozen.edges(negative)) / (2 * v1.STEPS[0])
        negatives.append({
            "axis": axis, "x": point.tolist(), "path": negative["evaluation_path"],
            "sha256": frozen.digest(negative["evaluation_path"]), "edges_GHz": frozen.edges(negative).tolist(),
            "active_indices": negative["checks"]["edge_indices"], "reliable": v1.branch_reliable(negative, config),
            "cached": negative["cached"], "resumed_point_count": negative["resumed_point_count"],
        })
        save_evidence(output / "negative_full_paths.json", {"negative_full_paths": negatives})
    comparison = v1.component_gate(derivative[0]["analytic"]["jacobian_GHz_per_normalized_x"], matrix)
    passed = comparison["passes"] and all(row["reliable"] for row in negatives)
    return json_payload({
        "passed": passed, "fixed_k": all_fixed, "derivative": derivative,
        "first_base_global_central": {"central": matrix.tolist(), "comparison": comparison,
                                      "negative_full_paths": negatives},
    })


def main():
    parser = argparse.ArgumentParser()
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--run", action="store_true")
    operation.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config, groups, verified, hashes, implementation = preflight()
    if not args.run and not args.resume:
        print(f"A1 v2 preflight passed: {len(verified)} Case2 M20 records and {len(hashes)} source hashes verified.")
        return
    with frozen.case_lock(v1.LOCK):
        manifest = make_manifest(config, hashes, implementation)

        def work(deadline):
            return audit(OUTPUT, manifest, config, groups, verified, deadline)

        if not v1.execute(OUTPUT, manifest, work, resume=args.resume):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
