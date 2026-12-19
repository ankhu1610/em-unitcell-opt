"""Read-only verification of completed Studio smoke runs; optional new report."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT/"scripts"))
from invdes.studio.service import checksum, read_json, summarize_spectrum
from invdes.inverse.math_inverse_experiment import independent_assessment
from invdes.inverse.quadrature_forward import QuadratureForward


def verify_run(job_id):
    if len(job_id) != 32 or any(c not in "0123456789abcdef" for c in job_id):
        raise ValueError("A Studio job ID must be 32 lowercase hexadecimal characters")
    out = ROOT/"results/studio_runs"/job_id
    result, manifest, status = (read_json(out/name) for name in ("result.json", "manifest.json", "status.json"))
    if status["status"] != "complete" or not manifest["gate"]["passed"]:
        raise ValueError("Smoke run is incomplete or did not pass its launch guard")
    if result["scientific_fingerprint"] != checksum(manifest):
        raise ValueError("Manifest fingerprint mismatch")
    evaluator = QuadratureForward(manifest["config"], out, checksum(manifest), device="cpu")
    checkpoints = []
    for path in sorted((out/"evaluations").glob("*.json")):
        record = read_json(path)
        stored = record["result"]
        x, cutoff = stored["normalized_x"], stored["cutoff"]
        identity = evaluator._identity(x, cutoff)
        key = evaluator._identity_hash(identity)
        evaluator._validate_checkpoint(record, identity, key, np.asarray(x),
                                       evaluator.sides_from_x(x), cutoff, path)
        checkpoints.append({"key": key, "cutoff": cutoff, "gap_GHz": stored["gap_GHz"],
                            "path_point_count": len(stored["frequencies_GHz"]),
                            "elapsed_seconds": stored["elapsed_seconds"],
                            "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    spectrum = summarize_spectrum(result["spectrum"])
    if result["mode"] == "inverse":
        assessment = independent_assessment(result["search_spectrum"], spectrum,
                                           result["target_gap_GHz"], result["assessment"]["existing_tolerance_GHz"])
        if result["assessment"] != assessment:
            raise ValueError("Recomputed independent assessment mismatch")
        expected = bool(result["search"]["matched"] and assessment["matches_at_M25"]
                        and assessment["passes_empirical_refinement_guard"])
        if result["success"] != expected:
            raise ValueError("Success label does not agree with independent checks")
    return {"id": job_id, "mode": result["mode"], "device": result["request"]["device"],
            "source": str(out.relative_to(ROOT)), "result_sha256": hashlib.sha256((out/"result.json").read_bytes()).hexdigest(),
            "elapsed_seconds": status["elapsed_seconds"], "sides_um": spectrum["sides_um"],
            "gap_GHz": spectrum["gap_GHz"], "cutoff": spectrum["cutoff"],
            "assessment": result["assessment"], "success": result["success"],
            "checkpoints": checkpoints, "checks": spectrum["checks"],
            "scope": "UI/backend smoke verification; no new full-zone or continuum certificate."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_ids", nargs="+")
    parser.add_argument("--test-report", default="results/studio_verification_v1/pytest.xml")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    rows = [verify_run(job_id) for job_id in args.job_ids]
    suites = ET.parse(ROOT/args.test_report).getroot().findall("testsuite")
    tests = {key: sum(int(s.attrib[key]) for s in suites) for key in ("tests", "failures", "errors", "skipped")}
    report = {"status": "verified" if tests["tests"] and not any(tests[k] for k in ("failures", "errors", "skipped")) else "test_suite_not_clear",
              "test_report": args.test_report, "tests": tests, "runs": rows,
              "fresh_physics_during_this_verification": False,
              "note": "Source run directories are local-only by default; report values are recomputed from their saved JSON."}
    if args.save:
        out = ROOT/"results/studio_verification_v1"
        out.mkdir(exist_ok=True)
        # These are the verifier's own derived reports, not frozen evidence.
        (out/"verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        lines = ["# PWE Studio verification", "", f"Status: {report['status']}.", "",
                 f"JUnit: {tests['tests']} tests, {tests['failures']} failures, {tests['errors']} errors, {tests['skipped']} skipped.", "",
                 "|Mode|Device|Seconds|Cutoff|Gap (GHz)|M25 match and empirical guard|", "|---|---|---:|---:|---:|---|"]
        for row in rows:
            lines.append(f"|{row['mode']}|{row['device']}|{row['elapsed_seconds']:.2f}|{row['cutoff']}|{row['gap_GHz']:.9f}|{row['success'] if row['assessment'] else 'Not requested'}|")
        lines += ["", "Numbers above are generated from saved run JSON, not transcribed from the UI.",
                  "The verifier checks checkpoint identities, payloads and derived spectral fields without running new physics.",
                  "Local run directories are excluded from Git by default; verification.json records IDs, source hashes and numerical checks.",
                  "This is application smoke verification, not additional continuum, full-zone, COMSOL or global-inverse validation.",
                  "", "The initial full test attempt encountered Windows path-length errors in temporary fixture directories.",
                  "Using a shorter disposable scratch path resolved them without changing scientific code or Windows security settings."]
        (out/"VERIFICATION.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "tests": tests,
                      "runs": [{k: row[k] for k in ("id", "mode", "elapsed_seconds", "gap_GHz", "success")} for row in rows]}, indent=2))


if __name__ == "__main__":
    main()
