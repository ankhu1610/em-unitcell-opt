"""Read-only verification of saved v2 coverage, provenance and test evidence."""
from pathlib import Path
import hashlib
import json
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/valley_interface_convergence_v2"


def main():
    data=json.loads((OUT/"results.json").read_text())
    rows=[row for run in data["runs"] for row in run["rows"]]
    margins=[row["all_frequencies_GHz"][-1]-row["projected_bulk"]["upper_GHz"] for row in rows]
    expected=len(data["config"]["runs"])*len(data["config"]["kx_fraction"])
    mismatches=[p for p,digest in data["manifest_sha256"].items()
                if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=digest]
    test_evidence=[]
    for name in ("tests_full_workspace_tmp.xml","tests_http.xml"):
        tree=ET.parse(OUT/name).getroot();cases=list(tree.iter("testcase"));suites=list(tree.iter("testsuite"))
        test_evidence.append({"file":name,"testcase_records":len(cases),
                              "additional_subtest_records":sum(int(s.attrib["tests"]) for s in suites)-len(cases),
                              "errors":sum(int(s.attrib["errors"]) for s in suites),
                              "failures":sum(int(s.attrib["failures"]) for s in suites),
                              "sha256":hashlib.sha256((OUT/name).read_bytes()).hexdigest()})
    result={"study_status":data["status"],"completed_k_cases":len(rows),"expected_k_cases":expected,
            "every_spectrum_reaches_above_projected_gap":all(x>0 for x in margins),
            "minimum_extra_spectrum_coverage_GHz":min(margins) if margins else None,
            "maximum_interface_relative_residual":max((r["solver"]["max_relative_eigenpair_residual"] for r in rows),default=None),
            "maximum_projected_bulk_relative_residual":max((r["projected_bulk"]["max_relative_eigenpair_residual"] for r in rows),default=None),
            "source_hash_mismatches":mismatches,"software_checks":test_evidence,
            "tests_passed":sum(x["testcase_records"] for x in test_evidence),
            "subtests_passed":sum(x["additional_subtest_records"] for x in test_evidence),
            "results_sha256":hashlib.sha256((OUT/"results.json").read_bytes()).hexdigest(),
            "scope":"Evidence validation only; it does not change the frozen physical acceptance assessment."}
    result["complete_and_verified"]=(data["status"]=="complete" and len(rows)==expected and not mismatches
         and all(x>0 for x in margins) and all(not x["errors"] and not x["failures"] for x in test_evidence))
    (OUT/"coverage.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
