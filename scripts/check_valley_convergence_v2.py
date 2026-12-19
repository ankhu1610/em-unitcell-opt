"""Frozen same-pair PWE confinement/convergence experiment, with checkpoints.

Exact Fourier material coefficients; GPU FFT products; checked LOBPCG modes.
All historical evidence stays intact. No COMSOL, fitting or atlas expansion.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime,timezone

for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"
os.environ["MKL_THREADING_LAYER"]="SEQUENTIAL"
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import numpy as np
from scipy.fft import ifftn
from scipy.optimize import linear_sum_assignment
from invdes.interface_pwe import C
from invdes.valley_interface import basis,field_map
from invdes.valley_interface_iterative import FFTMaterial,solve_lowest
from invdes.valley_projected_bulk_iterative import projected_bulk_iterative
from invdes.valley_interface_diagnostics import profile_diagnostics
from assess_valley_convergence_v2 import assess


def write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    temp.replace(path)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def velocity(material,k,frequencies,vectors):
    """Hellmann-Feynman longitudinal group velocity divided by c."""
    qx=material.indices[:,0]+k
    eta_v=material.multiply(vectors)
    derivative=2*np.real(np.sum(np.conj(vectors)*qx[:,None]*eta_v,axis=0))
    scale=C/(material.a*1e-6)/1e9
    lam=(np.asarray(frequencies)/scale)**2
    return derivative/(2*np.sqrt(lam))


def solve(material,k,cfg,count=None,seed=None,initial=None):
    return solve_lowest(material,k,count=count,initial=initial,
                        seed=cfg["seed"] if seed is None else seed,
                        tol=cfg["solver_relative_residual_max"],maxiter=cfg["solver_maxiter"])


def derivative_control(material,cfg):
    spec=cfg["derivative_check"];k=spec["kx_fraction"];delta=spec["delta"]
    f,v,d=solve(material,k,cfg)
    hf=velocity(material,k,f,v)
    lows=[];highs=[];overlaps=[]
    for kk,target in ((k-delta,lows),(k+delta,highs)):
        ff,vv,dd=solve(material,kk,cfg,initial=v)
        ov=abs(v.conj().T@vv)**2
        ii,jj=linear_sum_assignment(-ov)
        ordered=np.empty_like(ff);ordered[ii]=ff[jj]
        target.extend(ordered.tolist());overlaps.append(ov[ii,jj].tolist())
    fd=(np.asarray(highs)-lows)/(2*delta)*(material.a*1e-6*1e9/C)
    # The two domain-wall modes are between the 2N folded first-band modes.
    selected=[2*material.N-1,2*material.N]
    error=abs(fd[selected]-hf[selected])/np.maximum(abs(hf[selected]),1e-12)
    return {"passed":bool(max(error)<=spec["relative_error_max"]),"N":material.N,
            "kx_fraction":k,"delta":delta,"eigen_indices":selected,
            "frequencies_GHz":f[selected].tolist(),"HF_group_velocity_over_c":hf[selected].tolist(),
            "finite_difference_group_velocity_over_c":fd[selected].tolist(),
            "relative_errors":error.tolist(),"minimum_matched_overlap_squared":float(np.min(np.asarray(overlaps)[:,selected]))}


def reversal_control(material,cfg):
    spec=cfg["time_reversal_check"];k=spec["kx_fraction"]
    fp,vp,dp=solve(material,k,cfg);fm,vm,dm=solve(material,-k,cfg)
    vp_speed=velocity(material,k,fp,vp);vm_speed=velocity(material,-k,fm,vm)
    error=float(max(abs(fp-fm)));speederror=float(max(abs(vp_speed+vm_speed)))
    return {"passed":error<=spec["frequency_difference_max_GHz"] and speederror<=spec["velocity_sum_max_over_c"],
            "max_frequency_difference_GHz":error,"max_velocity_sum_over_c":speederror,
            "positive_frequencies_GHz":fp.tolist(),"negative_frequencies_GHz":fm.tolist(),
            "positive_group_velocity_over_c":vp_speed.tolist(),"negative_group_velocity_over_c":vm_speed.tolist()}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",default="configs/valley_interface_convergence_v2.json")
    parser.add_argument("--output",default="results/valley_interface_convergence_v2")
    args=parser.parse_args()
    cfgpath=ROOT/args.config;cfg=json.loads(cfgpath.read_text());out=ROOT/args.output
    if (cfg["eps_background"],cfg["eps_hole"])!=(9.,1.):raise ValueError("Material is fixed at epsilon9/1")
    prior=json.loads((ROOT/cfg["prior_study"]).read_text())
    if cfg["sides_um"]!=prior["config"]["sides_um"] or cfg["a_um"]!=prior["config"]["a_um"]:
        raise ValueError("This study must keep the validated geometry unchanged")
    files=[cfgpath,Path(__file__).resolve(),ROOT/"scripts/assess_valley_convergence_v2.py",
           ROOT/"src/invdes/valley_interface.py",ROOT/"src/invdes/valley_interface_iterative.py",
           ROOT/"src/invdes/valley_projected_bulk_iterative.py",ROOT/"src/invdes/valley_interface_diagnostics.py",
           ROOT/"scripts/audit_pure_pwe.py",ROOT/cfg["prior_study"],ROOT/cfg["bulk_evidence"]]
    hashes={str(p.relative_to(ROOT)):sha(p) for p in files}
    identity=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    path=out/"results.json"
    if path.exists():
        data=json.loads(path.read_text())
        if identity!=data["identity"]:raise RuntimeError("Frozen source/config mismatch; do not overwrite existing study")
    else:
        data={"status":"running","identity":identity,"manifest_sha256":hashes,"config":cfg,
              "started_utc":datetime.now(timezone.utc).isoformat(),"runs":[],"controls":{},
              "elapsed_seconds":0.,"assessment":{"status":"incomplete"},"prior_status":prior["assessment"]["status"]}
        write(path,data)
    previous=data["elapsed_seconds"];start=time.perf_counter()
    def checkpoint():
        data["elapsed_seconds"]=previous+time.perf_counter()-start
        write(path,data)
    def checktime():
        if previous+time.perf_counter()-start>60*cfg["maximum_runtime_minutes"]:
            raise TimeoutError("Frozen 90-minute scientific run budget reached")
    from invdes.utils import set_seed
    set_seed(cfg["seed"])
    # Keep the running computation awake; release this per-thread request on exit.
    if os.name=="nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        for setting in cfg["runs"]:
            N,R=setting["N"],setting["cutoff"]
            run=next((r for r in data["runs"] if r["N"]==N and r["cutoff"]==R),None)
            if run is not None and run.get("complete"):continue
            checktime();ids=basis(N,R)
            print(f"N={N}, R={R}: {len(ids)} plane waves, exact FFT PWE",flush=True)
            material=FFTMaterial(ids,N,cfg["a_um"],cfg["sides_um"],order=cfg["arc_order"],backend=cfg["backend"])
            checkmaterial=FFTMaterial(ids,N,cfg["a_um"],cfg["sides_um"],order=cfg["arc_check_order"],backend="cpu")
            quad=float(np.max(abs(ifftn(material.kernel_transform-checkmaterial.kernel_transform))))
            del checkmaterial
            if quad>cfg["material_coefficient_refinement_max"]:raise RuntimeError("Fourier material quadrature refinement failed")
            rng=np.random.default_rng(cfg["seed"])
            x=rng.standard_normal(len(ids))+1j*rng.standard_normal(len(ids))
            y=rng.standard_normal(len(ids))+1j*rng.standard_normal(len(ids))
            operator,_=material.operator(1/3)
            ax,ay=operator@x,operator@y
            adjoint=float(abs(np.vdot(x,ay)-np.vdot(ax,y))/(np.linalg.norm(x)*np.linalg.norm(ay)+np.linalg.norm(ax)*np.linalg.norm(y)))
            if adjoint>cfg["operator_adjoint_relative_max"]:raise RuntimeError("Matrix-free adjoint guard failed")
            if run is None:
                run={"N":N,"cutoff":R,"nplanes":len(ids),"rows":[],"material_quadrature_difference":quad,"operator_adjoint_relative":adjoint}
                data["runs"].append(run);checkpoint()
            warm=None
            for k in cfg["kx_fraction"]:
                if any(abs(row["kx_fraction"]-k)<1e-12 for row in run["rows"]):continue
                checktime();pointstart=time.perf_counter()
                f,v,diagnostics=solve(material,k,cfg,initial=warm);warm=v
                print(f"  k={k:.6f}: eigenpairs converged ({diagnostics['iterations']} iterations, {diagnostics['elapsed_seconds']:.1f}s); projected bulk next",flush=True)
                bulk=projected_bulk_iterative(ids,N,cfg["a_um"],cfg["sides_um"],k,
                     twists=max(cfg["projected_bulk_twist_samples"]),nested_coarse_twists=min(cfg["projected_bulk_twist_samples"]),
                     order=cfg["arc_order"],tol=cfg["solver_relative_residual_max"],maxiter=cfg["solver_maxiter"],backend=cfg["bulk_backend"])
                shift=bulk["nested_refinement_shift_GHz"]
                if shift>cfg["bulk_sampling_shift_max_GHz"]:raise RuntimeError("Projected-bulk sampling guard failed")
                selected=np.flatnonzero((f>bulk["lower_GHz"])&(f<bulk["upper_GHz"]))
                vectors=v[:,selected]
                profiles=profile_diagnostics(ids,vectors,N,grid=cfg["profile_grid"]) if len(selected) else []
                vg=velocity(material,k,f[selected],vectors) if len(selected) else []
                for j,(index,mode) in enumerate(zip(selected,profiles)):
                    mode.update(frequency_GHz=float(f[index]),eigen_index=int(index),group_velocity_over_c=float(vg[j]),
                                projected_bulk_clearance_GHz=float(min(f[index]-bulk["lower_GHz"],bulk["upper_GHz"]-f[index])))
                filename=f"eigenvectors/N{N}_R{R}_k{k:.9f}.npz"
                (out/"eigenvectors").mkdir(parents=True,exist_ok=True)
                np.savez_compressed(out/filename,indices=ids,vectors=vectors)
                row={"kx_fraction":k,"all_frequencies_GHz":f.tolist(),"solver":diagnostics,
                     "projected_bulk":bulk,"bulk_sampling_shift_GHz":float(shift),"modes":profiles,
                     "vectors_file":filename,"elapsed_seconds":time.perf_counter()-pointstart}
                run["rows"].append(row);checkpoint()
                print(f"  {len(profiles)} in-gap modes {[round(m['frequency_GHz'],5) for m in profiles]}, {row['elapsed_seconds']:.1f}s total",flush=True)
                repeat=cfg["independent_repeat"]
                if (N,R)==(repeat["N"],repeat["cutoff"]) and abs(k-repeat["kx_fraction"])<1e-12 and "independent_repeat" not in data["controls"]:
                    checktime()
                    cpu=FFTMaterial(ids,N,cfg["a_um"],cfg["sides_um"],order=cfg["arc_order"],backend=repeat["backend"])
                    ff,vv,dd=solve(cpu,k,cfg,count=2*N+4+repeat["count_extra"],seed=repeat["seed"])
                    error=float(max(abs(f-ff[:len(f)])))
                    overlap=abs(v.conj().T@vv[:,:len(f)])**2
                    data["controls"]["independent_repeat"]={"passed":error<=repeat["frequency_difference_max_GHz"],
                         "max_frequency_difference_GHz":error,"count_original":len(f),"count_repeat":len(ff),
                         "backend_repeat":repeat["backend"],"seed_repeat":repeat["seed"],"solver":dd,
                         "minimum_same_rank_overlap_squared":float(np.min(np.diag(overlap))),
                         "note":"Independent larger-block/different-seed CPU repeat checks completeness and CPU/GPU agreement; degenerate eigenvectors may rotate."}
                    checkpoint();del cpu,vv
                    if not data["controls"]["independent_repeat"]["passed"]:raise RuntimeError("Independent spectrum repeat failed")
                    for j,mode in enumerate(profiles):
                        field=field_map(ids,vectors[:,j],N,nx=96,ny=2048)
                        field.update(N=N,cutoff=R,kx_fraction=k,frequency_GHz=mode["frequency_GHz"],mode=mode)
                        write(out/f"example_field_wall{mode['dominant_wall']}.json",field)
            if (N,R)==(cfg["derivative_check"]["N"],cfg["derivative_check"]["cutoff"]):
                if "derivative_check" not in data["controls"]:
                    data["controls"]["derivative_check"]=derivative_control(material,cfg);checkpoint()
                if "time_reversal" not in data["controls"]:
                    data["controls"]["time_reversal"]=reversal_control(material,cfg);checkpoint()
                if not all(data["controls"][name]["passed"] for name in ("derivative_check","time_reversal")):
                    raise RuntimeError("Dispersion derivative or time-reversal guard failed")
            run["complete"]=True;checkpoint()
            del material,operator,warm
            if cfg["backend"]=="cuda":
                import torch
                torch.cuda.empty_cache()
        if any(sha(ROOT/p)!=h for p,h in hashes.items()):raise RuntimeError("Frozen source/config changed during run")
        data["protected_sources_unchanged"]=True
        data["assessment"]=assess(data,out)
        data["status"]="complete";checkpoint()
        print(json.dumps(data["assessment"],indent=2),flush=True)
    except Exception as exc:
        data["status"]="stopped";data["error"]=repr(exc)
        if hasattr(exc,"diagnostics"):data["failure_diagnostics"]=exc.diagnostics
        data["assessment"]=assess(data,out);checkpoint()
        raise
    finally:
        if os.name=="nt":ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__=="__main__":main()
