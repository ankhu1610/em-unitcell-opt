"""Run the frozen, independent scalar-Hz PWE straight-interface experiment.

No COMSOL, atlas generation, fitting, security changes, or historical edits.
Checkpoints are bound to exact source/config bytes. Run from the repository.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime,timezone

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(key,"1")
os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import numpy as np
from invdes.valley_interface import basis,coefficients,material_matrix,projected_bulk,solve,field_map


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def source_evidence(cfg):
    source=ROOT/cfg["source_results"]
    cases=json.loads(source.read_text())["cases"]
    case=next(c for c in cases if c["case_id"]==cfg["source_case_id"])
    checkpoint=source.parent/"evaluations"/(case["independent_refinement_evaluation"]+".json")
    payload=json.loads(checkpoint.read_text())
    f=np.array(payload["frequencies_GHz"])
    low,high=float(max(f[:,0])),float(min(f[:,1]))
    return {"case_id":case["case_id"],"checkpoint":str(checkpoint.relative_to(ROOT)),
            "sha256":sha(checkpoint),"lower_GHz":low,"upper_GHz":high,"gap_GHz":high-low}


def candidates(row,cfg):
    bulk=row["projected_bulk"]
    output=[]
    for i,m in enumerate(row["modes"]):
        clearance=min(m["frequency_GHz"]-bulk["lower_GHz"],bulk["upper_GHz"]-m["frequency_GHz"])
        m["projected_bulk_clearance_GHz"]=clearance
        m["dominant_wall"]=int(m["wall1_magnetic_fraction"]>m["wall0_magnetic_fraction"])
        if (clearance>=cfg["bulk_gap_clearance_GHz"]
                and m["combined_wall_fraction"]>=cfg["localized_total_fraction_min"]
                and max(m["wall0_magnetic_fraction"],m["wall1_magnetic_fraction"])>=cfg["localized_single_wall_fraction_min"]):
            output.append(i)
    return output


def assess(data):
    cfg=data["config"]
    runs={(r["N"],r["cutoff"]):r for r in data["runs"]}
    needed=[(4,9),(4,12),(6,12)]
    if any(key not in runs for key in needed):
        return {"status":"incomplete","matched_branches":[],"reason":"Planned refinement is incomplete."}
    matched=[]
    for k in cfg["refinement_kx_fraction"]:
        triplet=[]
        for key in needed:
            row=next((r for r in runs[key]["rows"] if abs(r["kx_fraction"]-k)<1e-12),None)
            if row is None:
                return {"status":"incomplete","matched_branches":matched,"reason":"A planned k point is missing."}
            triplet.append(row)
        coarse,fine,wide=triplet
        for wi in wide["candidates"]:
            target=wide["modes"][wi];wall=target["dominant_wall"]
            picked=[];distances=[];ambiguities=[]
            for row in (coarse,fine):
                options=[row["modes"][i] for i in row["candidates"] if row["modes"][i]["dominant_wall"]==wall]
                options.sort(key=lambda m:abs(m["frequency_GHz"]-target["frequency_GHz"]))
                if not options:break
                picked.append(options[0])
                distances.append(abs(options[0]["frequency_GHz"]-target["frequency_GHz"]))
                ambiguities.append(None if len(options)<2 else abs(options[1]["frequency_GHz"]-target["frequency_GHz"]))
            if len(picked)!=2:continue
            cm,fm=picked
            cutshift=abs(cm["frequency_GHz"]-fm["frequency_GHz"])
            widthshift=abs(fm["frequency_GHz"]-target["frequency_GHz"])
            kyshift=max(r["projected_bulk_refinement_shift_GHz"] for r in triplet)
            clearance=target["projected_bulk_clearance_GHz"]
            if (max(cutshift,widthshift)>cfg["frequency_refinement_tolerance_GHz"]
                    or kyshift>cfg["projected_bulk_refinement_tolerance_GHz"]
                    or clearance<=cutshift+widthshift+kyshift):continue
            matched.append({"kx_fraction":k,"wall":wall,"coarse_frequency_GHz":cm["frequency_GHz"],
                            "fine_frequency_GHz":fm["frequency_GHz"],"wide_frequency_GHz":target["frequency_GHz"],
                            "cutoff_shift_GHz":cutshift,"width_shift_GHz":widthshift,
                            "wall_fraction":max(target["wall0_magnetic_fraction"],target["wall1_magnetic_fraction"]),
                            "combined_wall_fraction":target["combined_wall_fraction"],"clearance_GHz":clearance,
                            "projected_bulk_refinement_shift_GHz":kyshift,"runner_up_distances_GHz":ambiguities,
                            "matching":"nearest frequency on same dominant wall at fixed k; not proof of global band connectivity"})
    supported=[w for w in (0,1) if len({m["kx_fraction"] for m in matched if m["wall"]==w})>=cfg["minimum_refined_k_points"]]
    return {"status":"localized_modes_supported" if supported else "inconclusive",
            "supported_walls":supported,"matched_branches":matched,
            "reason":"Refined localized modes persist at the prescribed k points in sampled projected bulk gaps." if supported else
                     "The fixed localization, separation or refinement criteria were not met at every prescribed k point; no interface certificate.",
            "limits":"Finite transverse samples, finite Fourier basis and periodic two-wall geometry. No full-zone/continuum, transmission, bend, 3D or fabrication certificate."}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",default="configs/valley_interface_v1.json")
    parser.add_argument("--output",default="results/valley_waveguide_feasibility_v1/interface")
    args=parser.parse_args()
    cfgpath=ROOT/args.config;cfg=json.loads(cfgpath.read_text());out=ROOT/args.output
    out.mkdir(parents=True,exist_ok=True)
    protected=[cfgpath,ROOT/"src/invdes/valley_interface.py",Path(__file__).resolve(),
               ROOT/"scripts/audit_pure_pwe.py",ROOT/"src/invdes/interface_pwe.py",
               ROOT/"configs/geometry_spec.yaml",ROOT/cfg["source_results"]]
    hashes={str(p.relative_to(ROOT)):sha(p) for p in protected}
    identity=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    source=source_evidence(cfg)
    path=out/"results.json"
    if path.exists():
        data=json.loads(path.read_text())
        if data["identity"]!=identity or data["source"]!=source:
            raise RuntimeError("Checkpoint source/config mismatch; use a new experiment directory")
    else:
        data={"status":"running","identity":identity,"protected_sha256":hashes,"config":cfg,"source":source,
              "started_utc":datetime.now(timezone.utc).isoformat(),"backend":"NumPy/SciPy CPU complex128",
              "runs":[],"elapsed_seconds":0.,"assessment":{"status":"incomplete"}}
        save(path,data)
    start=time.monotonic();previous=data["elapsed_seconds"]
    def checkpoint():
        data["elapsed_seconds"]=previous+time.monotonic()-start
        save(path,data)
    def check_time():
        if previous+time.monotonic()-start>cfg["runtime_minutes"]*60:
            raise TimeoutError("Frozen study runtime budget reached")
    try:
        for spec in cfg["runs"]:
            N,R=spec["N"],spec["cutoff"]
            check_time()
            run=next((r for r in data["runs"] if r["N"]==N and r["cutoff"]==R),None)
            points=cfg["kx_fraction"] if R==6 else cfg["refinement_kx_fraction"]
            if run is not None and len(run["rows"])==len(points) and run.get("complete"):continue
            ids=basis(N,R);a=cfg["a_um"];sides=cfg["sides_um"]
            print(f"N={N}, cutoff={R}, {len(ids)} plane waves: material assembly",flush=True)
            # Refine ALL material coefficients used by this finite basis.
            mx,ny=np.max(abs(ids),axis=0)*2
            xx,yy=np.meshgrid(np.arange(-mx,mx+1),np.arange(-ny,ny+1),indexing="ij")
            diffs=np.column_stack((xx.ravel(),yy.ravel()))
            diff=float(max(abs(coefficients(diffs,N,a,sides,cfg["arc_order"])-coefficients(diffs,N,a,sides,cfg["arc_check_order"]))))
            if diff>cfg["coefficient_refinement_max"]:raise RuntimeError("Material quadrature gate failed")
            eta=material_matrix(ids,N,a,sides,cfg["arc_order"])
            uniform=material_matrix(ids,N,a,sides,cfg["arc_order"],domain_wall=False)
            if run is None:
                run={"N":N,"cutoff":R,"nplanes":len(ids),"rows":[],"controls":{"coefficient_refinement_max":diff}}
                data["runs"].append(run);checkpoint()
            for k in points:
                if any(abs(r["kx_fraction"]-k)<1e-12 for r in run["rows"]):continue
                check_time();pointstart=time.monotonic()
                bulkcoarse=projected_bulk(ids,uniform,N,a,k,cfg["projected_bulk_twist_samples"][0])
                bulk=projected_bulk(ids,uniform,N,a,k,cfg["projected_bulk_twist_samples"][1])
                shift=max(abs(bulk[key]-bulkcoarse[key]) for key in ("lower_GHz","upper_GHz"))
                if shift>cfg["projected_bulk_refinement_tolerance_GHz"]:
                    raise RuntimeError("Projected-bulk transverse sampling refinement gate failed")
                row,v=solve(ids,eta,N,a,k,cfg["frequency_window_GHz"],cfg["profile_grid"],cfg["wall_halfwidth_a"])
                row.update(projected_bulk=bulk,projected_bulk_coarse=bulkcoarse,
                           projected_bulk_refinement_shift_GHz=shift,elapsed_seconds=time.monotonic()-pointstart)
                row["candidates"]=candidates(row,cfg)
                run["rows"].append(row);checkpoint()
                print(f"  k={k:.6f}: {len(row['modes'])} modes, {len(row['candidates'])} candidates, projected gap {bulk['lower_GHz']:.4f}..{bulk['upper_GHz']:.4f} GHz; {row['elapsed_seconds']:.1f}s",flush=True)
                if N==6 and R==12 and abs(k-1/3)<1e-12 and row["candidates"]:
                    i=max(row["candidates"],key=lambda j:row["modes"][j]["combined_wall_fraction"])
                    example=field_map(ids,v[:,i],N)
                    example.update(N=N,cutoff=R,kx_fraction=k,frequency_GHz=row["modes"][i]["frequency_GHz"],mode=row["modes"][i])
                    save(out/"example_field.json",example)
                del v
            if N==4 and R==6 and "time_reversal_max_GHz" not in run["controls"]:
                k=1/3
                plus=next(r for r in run["rows"] if abs(r["kx_fraction"]-k)<1e-12)
                minus,_=solve(ids,eta,N,a,-k,cfg["frequency_window_GHz"],cfg["profile_grid"],cfg["wall_halfwidth_a"])
                if len(plus["frequencies_GHz"])!=len(minus["frequencies_GHz"]):raise RuntimeError("TR mode count failed")
                error=float(max(abs(np.array(plus["frequencies_GHz"])-minus["frequencies_GHz"]),default=0.))
                if error>cfg["time_reversal_frequency_tolerance_GHz"]:raise RuntimeError("TR frequency gate failed")
                control,_=solve(ids,uniform,N,a,k,cfg["frequency_window_GHz"],cfg["profile_grid"],cfg["wall_halfwidth_a"])
                control["projected_bulk"]=plus["projected_bulk"]
                control["candidates"]=candidates(control,cfg)
                if control["candidates"]:raise RuntimeError("Unexpected uniform-domain in-gap localized mode")
                run["controls"].update(time_reversal_max_GHz=error,uniform_domain=control)
            run["complete"]=True;checkpoint()
            del eta,uniform
        data["assessment"]=assess(data)
        data["protected_sources_unchanged"]=all(sha(ROOT/p)==digest for p,digest in hashes.items())
        if not data["protected_sources_unchanged"]:raise RuntimeError("Protected source changed during experiment")
        data["status"]="complete";checkpoint()
        print(json.dumps(data["assessment"],indent=2),flush=True)
    except Exception as exc:
        data["status"]="stopped";data["error"]=repr(exc);data["assessment"]=assess(data);checkpoint()
        raise


if __name__=="__main__":main()
