"""Run the user-authorized40-geometry pilot with frozen tests and physics checks."""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT/"scripts"))
from invdes.inverse.atlas_pilot_v1 import (MODEL_NAMES, json_hash, fit_response, select_model,
    benchmark_schedule, case_fingerprint, choose_start, run_benchmark_case)
from invdes.inverse.quadrature_forward import QuadratureForward
from invdes.inverse.physics_trust_region import solve_gap_target
from invdes.inverse.math_inverse_experiment import independent_assessment
from invdes.inverse.atlas_pilot_v1 import CONTROL_KEYS
from invdes.projector_experiment import DeadlineReached
from invdes.utils import set_seed
from validate_energy_pwe_full import atomic_json
from summarize_math_inverse_v2 import verify_hashes, file_hash


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def utc():
    return datetime.now(timezone.utc).isoformat()


def label_row(row, value):
    f = np.asarray(value["frequencies_GHz"])
    lower,upper = float(f[:,0].max()),float(f[:,1].min())
    return dict(id=row["id"], split=row["split"], normalized_x=value["normalized_x"],
                sides_um=value["sides_um"], gap_GHz=value["gap_GHz"], lower_edge_GHz=lower,
                upper_edge_GHz=upper, mid_GHz=(lower+upper)/2,
                evaluation_path=value["evaluation_path"], evaluation_key=value["evaluation_key"],
                elapsed_seconds=value["elapsed_seconds"], cutoff=value["cutoff"])


class Pilot:
    def __init__(self, *, hours, device, preflight):
        self.config_path=ROOT/"configs/atlas_pilot_40_v1.json"
        self.config=read(self.config_path)
        if not 0 < hours <= self.config["max_runtime_hours"]:
            raise ValueError("Runtime exceeds frozen maximum")
        self.deadline=time.time()+hours*3600
        self.device=device
        self.out=ROOT/self.config["output_directory"]
        self.analysis=read(ROOT/self.config["analysis_source"])
        self.plan=read(ROOT/self.config["sampling_plan"])
        self.old=read(ROOT/self.config["baseline_source"])
        self.forward=read(ROOT/self.config["base_config"])
        self.tolerance=float(read(ROOT/self.forward["final_tolerance_source"])[self.forward["final_tolerance_key"]])
        if self.tolerance != .05 or self.forward["internal_tolerance_GHz"] != .01:
            raise ValueError("Existing tolerances changed")
        hashes=dict(self.analysis["source_snapshot_hashes"])
        paths=[self.config_path,ROOT/self.config["analysis_source"],ROOT/self.config["sampling_plan"],
               ROOT/self.config["baseline_source"], ROOT/self.config["base_config"],
               Path(__file__).resolve(),ROOT/"src/invdes/inverse/atlas_pilot_v1.py",
               ROOT/"tests/test_atlas_pilot_v1.py",preflight]
        hashes.update({str(p.resolve()):file_hash(p) for p in paths})
        verify_hashes(hashes)
        import xml.etree.ElementTree as ET
        suites=ET.parse(preflight).getroot()
        if not list(suites.iter("testsuite")) or sum(int(s.attrib.get("tests","0")) for s in suites.iter("testsuite"))<=0:
            raise ValueError("Preflight report contains no tests")
        if any(int(s.attrib.get(k,"0")) for s in suites.iter("testsuite") for k in ("failures","errors")):
            raise ValueError("Preflight tests failed")
        import torch,scipy
        if device=="cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA required for the planned timing experiment")
        self.protocol=dict(version=self.config["experiment_version"],config=self.config,
            effective_forward_config=self.forward,source_hashes=hashes,
            benchmark_schedule=benchmark_schedule(self.config["benchmark_targets_GHz"]),
            acceptance_tolerance_GHz=self.tolerance,
            runtime=dict(device=device,numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__,
                         GPU=torch.cuda.get_device_name(0) if device=="cuda" else None,dtype="float64/complex128"))
        self.fingerprint=json_hash(self.protocol)
        self.state=dict(status="prepared",phase="prepared",started_utc=utc(),completed_development=0,
                        completed_test=0,completed_spot_checks=0,completed_benchmark_cases=0,
                        current=None, scientific_fingerprint=self.fingerprint)

    def check_deadline(self):
        if time.time()>=self.deadline:
            raise DeadlineReached("Pilot deadline reached; checkpoints preserved")

    def status(self,phase,**details):
        self.state.update(phase=phase,updated_utc=utc(),**details)
        atomic_json(self.out/"status.json",self.state)

    def verify(self):
        verify_hashes(self.protocol["source_hashes"])

    def tracked(self, evaluator, label, phase):
        def run(x,*,cutoff):
            key=evaluator._identity_hash(evaluator._identity(np.asarray(x),cutoff))
            self.status(phase,current=dict(label=label,cutoff=cutoff,normalized_x=list(x),
                         checkpoint=str((evaluator.output/(key+".json")).resolve())))
            return evaluator(x,cutoff=cutoff)
        return run

    def dataset(self,evaluator,split):
        rows=[]
        chosen=sorted((r for r in self.plan["rows"] if r["split"]==split),key=lambda r:r["id"])
        if len(chosen)!=20:
            raise ValueError("Frozen split count changed")
        for index,row in enumerate(chosen):
            self.check_deadline()
            x=[float.fromhex(row["x1_hex"]),float.fromhex(row["x2_hex"])]
            value=self.tracked(evaluator,row["id"],split)(x,cutoff=20)
            rows.append(label_row(row,value))
            atomic_json(self.out/(split+"_labels.json"),dict(rows=rows,complete=len(rows)==20,
                        model_freeze_sha256=file_hash(self.out/"model_freeze.json") if split=="test" else None))
            count_key="completed_development" if split=="development" else "completed_test"
            self.status(split,**{count_key:index+1})
            print(json.dumps(dict(event="geometry_complete",split=split,id=row["id"],
                             count=index+1,gap_GHz=value["gap_GHz"],seconds=value["call_elapsed_seconds"],cached=value["cached"])),flush=True)
        self.verify()
        return rows

    def freeze_models(self,development):
        self.status("model_selection",current=None)
        existing=[dict(id=r["id"],split="existing",normalized_x=[r["x1"],r["x2"]],gap_GHz=r["gap_GHz"])
                  for r in self.analysis["datasets"]["pwe"]["rows"]]
        training=existing+[dict(id=r["id"],split="development",normalized_x=r["normalized_x"],gap_GHz=r["gap_GHz"]) for r in development]
        selected=select_model(training)
        baseline=[dict(id=f"B{i:03d}",split="existing",**r) for i,r in enumerate(self.old["source_observations"])]
        fits={"baseline":fit_response("frozen_rbf",baseline),
              "improved":fit_response(selected["selected_model"],training),
              "existing64_linear_tail":fit_response("linear_tail_rbf",existing),
              "augmented84_frozen_rbf":fit_response("frozen_rbf",training)}
        test_points=[dict(id=r["id"],normalized_x=[r["x1"],r["x2"]]) for r in self.plan["rows"] if r["split"]=="test"]
        forecasts={name:[dict(id=r["id"],prediction_GHz=float(model([r["normalized_x"]])[0])) for r in test_points] for name,model in fits.items()}
        starts=[]
        for case in self.protocol["benchmark_schedule"]:
            started=time.perf_counter()
            proposal=choose_start(fits[case["arm"]],case["target_gap_GHz"],self.config["selection_grid_size"])
            starts.append(dict(**case,proposal=proposal,proposal_seconds=time.perf_counter()-started))
        freeze=dict(protocol_fingerprint=self.fingerprint,selected=selected,training_rows=training,
                    baseline_rows=baseline,test_predictions=forecasts,benchmark_starts=starts,
                    test_labels_used=False,scope="Combined data+interpolant comparison; test labels excluded from fitting and choice.")
        path=self.out/"model_freeze.json"
        if path.exists():
            prior=read(path)
            # Wall-clock proposal timing is observational, not part of replay choice.
            for before,after in zip(prior["benchmark_starts"],freeze["benchmark_starts"]):
                after["proposal_seconds"]=before["proposal_seconds"]
            if prior!=freeze:
                raise ValueError("Frozen model/proposals changed on resume")
        else:
            atomic_json(path,freeze)
        self.verify()
        print(json.dumps(dict(event="model_frozen",selected=selected["selected_model"],training_count=len(training))),flush=True)
        return freeze

    def spot_checks(self,evaluator,labels):
        rows=[]
        lookup={r["id"]:r for r in labels}
        for row in sorted((r for r in self.plan["rows"] if r["proposed_M25_spot_check"]),key=lambda r:r["id"]):
            value=self.tracked(evaluator,row["id"],"refinement_spot_checks")([row["x1"],row["x2"]],cutoff=25)
            base=lookup[row["id"]]
            rows.append(dict(id=row["id"],split=row["split"],M20_gap_GHz=base["gap_GHz"],M25_gap_GHz=value["gap_GHz"],
                             cutoff_change_GHz=abs(base["gap_GHz"]-value["gap_GHz"]),M25_evaluation_path=value["evaluation_path"],
                             M20_evaluation_path=base["evaluation_path"],elapsed_seconds=value["elapsed_seconds"]))
            atomic_json(self.out/"spot_checks.json",dict(rows=rows,complete=len(rows)==8))
            self.status("refinement_spot_checks",completed_spot_checks=len(rows))
            print(json.dumps(dict(event="spot_check_complete",id=row["id"],count=len(rows),change_GHz=rows[-1]["cutoff_change_GHz"])),flush=True)
        self.verify()

    def benchmarks(self,freeze):
        for spec in freeze["benchmark_starts"]:
            self.check_deadline()
            case_out=self.out/"benchmark"/spec["case_id"]
            result_path=case_out/"result.json"
            fingerprint=case_fingerprint(self.fingerprint,spec["arm"],spec["target_index"])
            evaluator=QuadratureForward(self.forward,case_out,fingerprint,self.device,self.check_deadline)
            expected_manifest=dict(protocol_fingerprint=self.fingerprint,case_fingerprint=fingerprint,
                effective_forward_config=self.forward,spec=spec,model_freeze_sha256=file_hash(self.out/"model_freeze.json"))
            case_manifest=case_out/"manifest.json"
            if case_manifest.exists() and read(case_manifest)!=expected_manifest:
                raise ValueError("Existing case manifest differs from frozen benchmark")
            if not case_manifest.exists():
                atomic_json(case_manifest,expected_manifest)
            if result_path.exists():
                value=read(result_path)
            else:
                prior_records=list((case_out/"evaluations").glob("*.json"))
                result=run_benchmark_case(self.tracked(evaluator,spec["case_id"],"inverse_benchmark"),
                    spec["target_gap_GHz"],spec["proposal"]["normalized_x"],self.forward["trust_region"],
                    self.tolerance,allow_resume=bool(prior_records))
                value=dict(**spec,**result,model_freeze_sha256=file_hash(self.out/"model_freeze.json"),
                           total_latency_seconds=result["elapsed_seconds"]+spec["proposal_seconds"])
                unique={r["evaluation_path"]:r["elapsed_seconds"] for r in result["evaluation_calls"]+[result["M25_result"]]}
                value["recorded_unique_solver_seconds"]=sum(unique.values())
                value["timing_note"]=("Uninterrupted fresh case latency including proposal and M25." if not prior_records else
                    "Latency is this resume attempt only, not cumulative job time; excluded from speed ratios. Use recorded_unique_solver_seconds for checkpointed physics work.")
                value["payload_sha256"]=json_hash(value)
                atomic_json(result_path,value)
            self.validate_case(value,spec,evaluator)
            self.state["completed_benchmark_cases"]+=1
            self.status("inverse_benchmark")
            print(json.dumps(dict(event="benchmark_complete",case=spec["case_id"],target=spec["target_gap_GHz"],success=value["success"],
                                  calls=value["search"]["total_evaluation_calls"],minutes=value["total_latency_seconds"]/60)),flush=True)
            self.verify()

    def validate_case(self,value,spec,evaluator):
        if value.get("payload_sha256")!=json_hash({k:v for k,v in value.items() if k!="payload_sha256"}):
            raise ValueError("Benchmark result checksum differs")
        if any(value.get(k)!=v for k,v in spec.items()) or value["model_freeze_sha256"]!=file_hash(self.out/"model_freeze.json"):
            raise ValueError("Completed benchmark belongs to different spec/model")
        for stored in value["evaluation_calls"]+[value["M20_result"],value["M25_result"]]:
            x=np.asarray(stored["normalized_x"])
            identity=evaluator._identity(x,stored["cutoff"])
            key=evaluator._identity_hash(identity)
            path=evaluator.output/(key+".json")
            record=read(path)
            evaluator._validate_checkpoint(record,identity,key,x,evaluator.sides_from_x(x),stored["cutoff"],path)
            if any(stored.get(k)!=v for k,v in record["result"].items() if k!="cached"):
                raise ValueError("Benchmark trace differs from validated checkpoint")
        cursor=0
        def replay(x):
            nonlocal cursor
            if cursor>=len(value["evaluation_calls"]):
                raise ValueError("Missing search evidence")
            row=value["evaluation_calls"][cursor]
            if not np.array_equal(x,row["normalized_x"]):
                raise ValueError("Stored search requested different coordinates")
            cursor+=1
            return row
        search=solve_gap_target(replay,spec["target_gap_GHz"],spec["proposal"]["normalized_x"],tolerance_ghz=.01,
                               **{k:self.forward["trust_region"][k] for k in CONTROL_KEYS})
        if search!=value["search"] or cursor!=len(value["evaluation_calls"]):
            raise ValueError("Benchmark search replay mismatch")
        if not np.array_equal(search["x"],value["M20_result"]["normalized_x"]):
            raise ValueError("Final verification does not belong to returned candidate")
        assessment=independent_assessment(value["M20_result"],value["M25_result"],spec["target_gap_GHz"],self.tolerance)
        success=bool(search["matched"] and assessment["matches_at_M25"] and assessment["passes_empirical_refinement_guard"])
        if assessment!=value["assessment"] or success!=value["success"]:
            raise ValueError("Benchmark physics acceptance mismatch")
        if not np.isfinite(value["elapsed_seconds"]) or value["elapsed_seconds"]<0 or value["total_latency_seconds"]!=value["elapsed_seconds"]+spec["proposal_seconds"]:
            raise ValueError("Invalid recorded benchmark timing")

    def run(self):
        self.out.mkdir(parents=True,exist_ok=True)
        lock=self.out/"run.lock"
        with lock.open("x") as stream:
            stream.write(str(os.getpid()))
        try:
            manifest=self.out/"manifest.json"
            if manifest.exists() and read(manifest)!=self.protocol:
                raise ValueError("Immutable pilot protocol changed")
            atomic_json(manifest,self.protocol)
            self.status("starting",status="running",deadline_utc=datetime.fromtimestamp(self.deadline,timezone.utc).isoformat())
            evaluator=QuadratureForward(self.forward,self.out/"dataset",json_hash(dict(pilot=self.fingerprint,scope="dataset")),self.device,self.check_deadline)
            development=self.dataset(evaluator,"development")
            freeze=self.freeze_models(development)
            test=self.dataset(evaluator,"test")
            self.spot_checks(evaluator,development+test)
            # Free dataset projectors before per-case benchmark allocations.
            del evaluator
            self.benchmarks(freeze)
            self.verify()
            self.status("complete",status="complete",current=None,finished_utc=utc())
        except DeadlineReached:
            self.status("checkpointed",status="deadline_checkpointed")
            raise
        except Exception as exc:
            atomic_json(self.out/"failure.json",dict(type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),utc=utc()))
            self.status("stopped",status="failed",error=str(exc))
            raise
        finally:
            lock.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",action="store_true")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--hours",type=float,default=6.)
    parser.add_argument("--preflight",type=Path,required=True)
    args=parser.parse_args()
    if not args.run:
        print("No physics launched; supply --run for the authorized pilot.")
        return
    set_seed(0)
    Pilot(hours=args.hours,device=args.device,preflight=args.preflight.resolve()).run()


if __name__=="__main__":
    main()
