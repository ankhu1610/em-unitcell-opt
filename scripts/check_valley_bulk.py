"""Run one frozen bulk valley feasibility study; never invoke COMSOL.

Each independently solved patch is checkpointed. All report values are read
back from JSON. Existing experimental files are only read and hashed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from audit_pure_pwe import eta_matrix, reciprocal_basis, reciprocal_indices
from invdes.interface_pwe import energy_factorized_impermittivity, hz_operator
from invdes.radial_projector_quadrature import projector_matrices
from invdes.valley_bulk import BlochSolver, plaquette_flux, relative_difference


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assemble(ids, config, sides, projectors):
    eta = eta_matrix(ids, config["a_um"], sides, config["material_quadrature_order"])
    tensor = energy_factorized_impermittivity(eta, 10*np.eye(len(ids))-9*eta, projectors)
    return eta, tensor


def measure_patch(solver, config, cutoff, domain, valley, output):
    filename = output / f"M{cutoff}_{domain}_{valley}.json"
    if filename.exists():
        return read_json(filename)
    n = max(config["mesh_sizes"])
    axis = np.linspace(-config["patch_half_width_in_2pi_over_a"], config["patch_half_width_in_2pi_over_a"], n)
    center = np.asarray(config["valley_centers_in_2pi_over_a"][valley])
    scale = 2*np.pi/(config["a_um"]*1e-6)
    vectors = np.empty((n,n,len(solver.g)), dtype=np.complex128)
    frequencies = np.empty((n,n,3), dtype=np.float64)
    diagnostics = []
    started = time.perf_counter()
    for i,x in enumerate(axis):
        for j,y in enumerate(axis):
            f, v, d = solver.solve((center + [x,y])*scale)
            if d["band_1_relative_eigenvalue_separation"] < config["thresholds"]["isolated_band_relative_eigenvalue_gap_min"]:
                raise ValueError("First band not isolated on Berry patch")
            frequencies[i,j], vectors[i,j] = f, v[:,0]
            diagnostics.append(d)
        write_json(output/"progress.json", {"status":"running", "cutoff":cutoff, "domain":domain,
                   "valley":valley, "completed_points":(i+1)*n, "total_points":n*n,
                   "patch_elapsed_seconds":time.perf_counter()-started})
        print(f"M{cutoff} {domain} {valley}: {(i+1)*n}/{n*n}, {time.perf_counter()-started:.1f}s", flush=True)
    meshes = {}
    for size in config["mesh_sizes"]:
        if (n-1) % (size-1):
            raise ValueError("Mesh refinement requires nested grids")
        step = (n-1)//(size-1)
        meshes[str(size)] = plaquette_flux(vectors[::step, ::step],
            min_overlap=config["thresholds"]["neighbor_overlap_magnitude_min"],
            max_phase=config["thresholds"]["plaquette_phase_abs_max_radians"])
    result = {
        "cutoff":cutoff, "domain":domain, "valley":valley,
        "independently_solved":True, "backend":solver.backend,
        "offset_axis_in_2pi_over_a":axis.tolist(), "center_in_2pi_over_a":center.tolist(),
        "frequencies_GHz":frequencies.tolist(), "meshes":meshes,
        "max_hermitian_relative":max(d["hermitian_relative"] for d in diagnostics),
        "max_eigenpair_relative_residual":max(d["eigenpair_relative_residual"] for d in diagnostics),
        "minimum_relative_band_separation":min(d["band_1_relative_eigenvalue_separation"] for d in diagnostics),
        "minimum_direct_band_gap_GHz":float(np.min(frequencies[:,:,1]-frequencies[:,:,0])),
        "elapsed_seconds":time.perf_counter()-started,
    }
    write_json(filename, result)
    return result


def summarize(config, output):
    patches = {(m,d,v):read_json(output/f"M{m}_{d}_{v}.json") for m in config["cutoffs"]
               for d in ("A","B") for v in ("K","Kprime")}
    assembly = {m:read_json(output/f"M{m}_assembly.json") for m in config["cutoffs"]}
    small, fine = map(str, config["mesh_sizes"])
    t = config["thresholds"]
    def flux(m,d,v,mesh=fine):
        return patches[m,d,v]["meshes"][mesh]["signed_flux_over_2pi"]
    metrics = {
        "max_inversion_relative":max(a["max_inversion_relative"] for a in assembly.values()),
        "max_same_k_domain_spectrum_difference_GHz":max(float(np.max(np.abs(
            np.asarray(patches[m,"A",v]["frequencies_GHz"])-np.asarray(patches[m,"B",v]["frequencies_GHz"]))))
            for m in config["cutoffs"] for v in ("K","Kprime")),
        "max_time_reversal_spectrum_difference_GHz":max(float(np.max(np.abs(
            np.asarray(patches[m,d,"K"]["frequencies_GHz"])-np.asarray(patches[m,d,"Kprime"]["frequencies_GHz"])[::-1,::-1])))
            for m in config["cutoffs"] for d in ("A","B")),
        "max_inversion_flux_sum_abs":max(abs(flux(m,"A",v)+flux(m,"B",v))
            for m in config["cutoffs"] for v in ("K","Kprime")),
        "max_time_reversal_flux_sum_abs":max(abs(flux(m,d,"K")+flux(m,d,"Kprime"))
            for m in config["cutoffs"] for d in ("A","B")),
        "minimum_abs_patch_flux":min(abs(flux(m,d,v)) for m,d,v in patches),
        "max_mesh_flux_difference_abs":max(abs(flux(m,d,v,fine)-flux(m,d,v,small)) for m,d,v in patches),
        "max_fourier_flux_difference_abs":max(abs(flux(config["cutoffs"][1],d,v)-flux(config["cutoffs"][0],d,v))
            for d in ("A","B") for v in ("K","Kprime")),
        "max_fourier_frequency_difference_GHz":max(float(np.max(np.abs(
            np.asarray(patches[config["cutoffs"][1],d,v]["frequencies_GHz"])
            -np.asarray(patches[config["cutoffs"][0],d,v]["frequencies_GHz"]))))
            for d in ("A","B") for v in ("K","Kprime")),
        "maximum_eigenpair_relative_residual":max(p["max_eigenpair_relative_residual"] for p in patches.values()),
        "minimum_neighbor_overlap":min(p["meshes"][mesh]["minimum_neighbor_overlap"] for p in patches.values() for mesh in (small,fine)),
        "maximum_plaquette_phase_radians":max(p["meshes"][mesh]["maximum_abs_plaquette_phase_radians"] for p in patches.values() for mesh in (small,fine)),
        "minimum_relative_band_separation":min(p["minimum_relative_band_separation"] for p in patches.values()),
    }
    gpu_errors = [a["max_cpu_gpu_frequency_difference_GHz"] for a in assembly.values()
                  if a["max_cpu_gpu_frequency_difference_GHz"] is not None]
    if gpu_errors:
        metrics["max_cpu_gpu_frequency_difference_GHz"] = max(gpu_errors)
    limits = {
        "max_inversion_relative":"inversion_relative_max",
        "max_cpu_gpu_frequency_difference_GHz":"cpu_gpu_frequency_difference_max_GHz",
        "max_same_k_domain_spectrum_difference_GHz":"same_k_domain_spectrum_difference_max_GHz",
        "max_time_reversal_spectrum_difference_GHz":"time_reversal_spectrum_difference_max_GHz",
        "max_inversion_flux_sum_abs":"opposite_patch_flux_sum_abs_max",
        "max_time_reversal_flux_sum_abs":"opposite_patch_flux_sum_abs_max",
        "max_mesh_flux_difference_abs":"mesh_patch_flux_difference_abs_max",
        "max_fourier_flux_difference_abs":"fourier_patch_flux_difference_abs_max",
        "max_fourier_frequency_difference_GHz":"fourier_frequency_difference_max_GHz",
        "maximum_eigenpair_relative_residual":"eigenpair_relative_residual_max",
        "maximum_plaquette_phase_radians":"plaquette_phase_abs_max_radians",
    }
    gates = {key:metrics[key] <= t[limit] for key,limit in limits.items() if key in metrics}
    for key,limit in (("minimum_abs_patch_flux","nonzero_patch_flux_abs_min"),
                      ("minimum_neighbor_overlap","neighbor_overlap_magnitude_min"),
                      ("minimum_relative_band_separation","isolated_band_relative_eigenvalue_gap_min")):
        gates[key] = metrics[key] >= t[limit]
    summary = {
        "status":"bulk_valley_screen_pass" if all(gates.values()) else "inconclusive_failed_frozen_gate",
        "config":config, "metrics":metrics, "gates":gates,
        "cpu_gpu_cross_check_performed":bool(gpu_errors),
        "fluxes":[{"cutoff":m,"domain":d,"valley":v,"coarse_flux":flux(m,d,v,small),"fine_flux":flux(m,d,v)}
                  for m,d,v in patches],
        "assembly_diagnostics":list(assembly.values()),
        "interpretation":"Evidence for opposite finite-patch valley character only; interface localization/dispersion must be checked independently.",
        "not_established":["quantized valley Chern number","global Chern number","complete Brillouin-zone gap",
                           "continuum convergence","3D slab guidance","bend transmission","fabrication robustness"],
    }
    write_json(output/"summary.json", summary)
    write_json(output/"progress.json", {"status":summary["status"],"summary":"summary.json"})
    return summary


def render_report(output):
    s = read_json(output/"summary.json")
    c = s["config"]
    lines = ["# Bulk valley feasibility: one complementary pair", "", f"Status: **{s['status']}**.", "",
        f"Domain A down/up clipped-triangle sides: {c['domain_A_sides_um']} µm. Domain B swaps those sides. "
        f"Lattice constant {c['a_um']} µm, ε={c['epsilon_background']}/{c['epsilon_hole']}, scalar Hz, lossless 2D model.", "",
        "The centers sum to a1+a2. Inversion therefore swaps the oppositely oriented holes modulo a lattice translation. "
        "Both material Fourier coefficients and the full energy-factorized tensors were independently assembled and checked. "
        "The fixed normal dyad is inversion even. No inverse-wrapper bounds were changed.", "",
        "## Signed finite-patch flux", "", "| Cutoff | Domain | Valley | 7×7 mesh | 13×13 mesh |", "|---|---|---|---:|---:|"]
    for row in s["fluxes"]:
        lines.append(f"| {row['cutoff']} | {row['domain']} | {row['valley']} | {row['coarse_flux']:.9f} | {row['fine_flux']:.9f} |")
    lines.extend(["", "Each entry comes from an independent eigensolve patch. The coarse mesh is nested in the fine mesh. "
        "All states use the same Fourier basis and standard L2-normalized periodic Bloch Hz coefficients (uniform permeability). "
        "Links never cross a Brillouin-zone identification. Cartesian x then y fixes the sign convention.", "",
        "## Frozen checks", "", "| Metric | Value | Passed |", "|---|---:|---|"])
    for key,value in s["metrics"].items():
        lines.append(f"| {key} | {value:.10g} | {s['gates'].get(key, 'diagnostic')} |")
    lines.extend(["", "## Equal-hole diagnostic", "", "| Cutoff | Equal sides (µm) | K direct gap (GHz) | A K direct gap (GHz) |", "|---|---:|---:|---:|"])
    for a in s["assembly_diagnostics"]:
        lines.append(f"| {a['cutoff']} | {a['equal_hole_side_um']:.9f} | {a['equal_hole_K_direct_gap_GHz']:.9g} | {a['domain_A_K_direct_gap_GHz']:.9g} |")
    lines.extend(["", "A small residual equal-hole gap is a finite-basis diagnostic, not an exact Dirac proof. "
        "The square reciprocal-index truncation is not invariant under every hexagonal rotation.", "",
        "## Interpretation and limits", "", s["interpretation"], "",
        "The saved inverse candidate previously passed an M20→M25 sampled Γ–M–K–Γ gap check. "
        "This new calculation concerns local valley character. The patch flux is not quantized; it depends on the specified open patch. "
        "Opposite local Berry flux does not itself show a guided interface state or low-loss transport.", "",
        "Not established: " + "; ".join(s["not_established"]) + ".", "",
        "Method: gauge-invariant plaquette products following [Fukui, Hatsugai and Suzuki (2005)](https://arxiv.org/abs/cond-mat/0503172). "
        "The existing Hermitian energy factorization is a distinct finite discretization inspired by "
        "[Antos and Veis (2010)](https://arxiv.org/abs/1005.4219), not an assertion that their equation is implemented unchanged.", "",
        "Reproduction: `python scripts/check_valley_bulk.py --config configs/valley_bulk_v1.json`. "
        "Source/config hashes are in manifest.json; each patch retains frequencies, plaquette phases and diagnostics. "
        "This document is generated exclusively from summary.json."])
    (output/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def run(config_path, output):
    config = read_json(config_path)
    if (config["epsilon_background"],config["epsilon_hole"]) != (9,1):
        raise ValueError("Reused Fourier material assembler is explicitly restricted to epsilon 9/1")
    if config["berry_band_zero_based"] != 0:
        raise ValueError("This isolated-band study is restricted to band 1")
    sides = np.asarray(config["domain_A_sides_um"])
    if np.min(sides) <= 0 or np.max(sides)/(1.5*np.sqrt(3)) > .3*config["a_um"]:
        raise ValueError("Study geometry outside the established radial-projector size envelope")
    evidence = read_json(ROOT/config["validated_evidence"])
    case = next(x for x in evidence["cases"] if x["case_id"] == config["validated_case_id"])
    if not case["success"] or not np.array_equal(case["assessment"]["sides_um"],sides):
        raise ValueError("Selected geometry does not match saved validated candidate")
    files = [config_path, Path(__file__), ROOT/"src/invdes/valley_bulk.py", ROOT/"src/invdes/interface_pwe.py",
             ROOT/"src/invdes/radial_projector_quadrature.py", ROOT/"scripts/audit_pure_pwe.py",
             ROOT/config["validated_evidence"]]
    manifest = {"study":config["study"], "sha256":{str(p.relative_to(ROOT)):digest(p) for p in files}}
    output.mkdir(parents=True,exist_ok=True)
    if (output/"manifest.json").exists() and read_json(output/"manifest.json") != manifest:
        raise ValueError("Frozen source/config identity changed; choose a new output directory")
    write_json(output/"manifest.json", manifest)
    write_json(output/"config_frozen.json",config)
    if config["backend"] == "cuda":
        from invdes.utils import set_seed
        set_seed(config["seed"])
    else:
        # The shared seed helper imports Torch eagerly, and WDAC blocks that
        # import on this host. This deterministic CPU branch has no sampling.
        # Preserve its Python/NumPy seed conventions without loading Torch.
        import random
        random.seed(config["seed"])
        np.random.seed(config["seed"])
        os.environ["PYTHONHASHSEED"] = str(config["seed"])
    scale = 2*np.pi/(config["a_um"]*1e-6)
    for cutoff in config["cutoffs"]:
        print(f"Assembling cutoff M={cutoff}",flush=True)
        ids = reciprocal_indices(cutoff)
        g = ids @ reciprocal_basis(config["a_um"]*1e-6)
        p = projector_matrices(ids,config["a_um"],config["projector_quadrature_order"])
        eta_a,tensor_a = assemble(ids,config,sides,p)
        eta_b,tensor_b = assemble(ids,config,sides[::-1],p)
        inversion = {"eta_relative":relative_difference(eta_b,eta_a.conj()),
                     "projector_inversion_relative":max(relative_difference(t,t.conj()) for t in p),
                     "tensor_relative":max(relative_difference(b,a.conj()) for a,b in zip(tensor_a,tensor_b))}
        k = np.asarray(config["valley_centers_in_2pi_over_a"]["K"])*scale
        operator = hz_operator(g,k,tensor_a)
        inversion["operator_relative"] = relative_difference(hz_operator(g,k,tensor_b),operator.conj())
        inversion["time_reversal_operator_relative"] = relative_difference(hz_operator(g,-k,tensor_a),operator[::-1,::-1].conj())
        maximum = max(inversion.values())
        if maximum > config["thresholds"]["inversion_relative_max"]:
            raise ValueError(f"Inversion/reciprocity identity failed: {inversion}")
        del operator
        cpu_gpu = []
        spectra_k = {}
        for domain,tensor in (("A",tensor_a),("B",tensor_b)):
            solver = BlochSolver(g,tensor,config["thresholds"],config["backend"])
            fg,_,_ = solver.solve(k)
            if config["backend"] == "cuda":
                fc,_,_ = BlochSolver(g,tensor,config["thresholds"],"cpu").solve(k)
                cpu_gpu.append(float(np.max(np.abs(fc-fg))))
            spectra_k[domain] = fg.tolist()
            if cpu_gpu and cpu_gpu[-1] > config["thresholds"]["cpu_gpu_frequency_difference_max_GHz"]:
                raise ValueError("CPU/GPU cross-check failed")
            for valley in ("K","Kprime"):
                measure_patch(solver,config,cutoff,domain,valley,output)
            del solver
        _,equal_tensor = assemble(ids,config,[float(np.mean(sides))]*2,p)
        equal_f,_,equal_d = BlochSolver(g,equal_tensor,config["thresholds"],config["backend"]).solve(k)
        write_json(output/f"M{cutoff}_assembly.json", {
            "cutoff":cutoff,"inversion_checks":inversion,"max_inversion_relative":maximum,
            "max_cpu_gpu_frequency_difference_GHz":max(cpu_gpu) if cpu_gpu else None,"domain_K_frequencies_GHz":spectra_k,
            "domain_A_K_direct_gap_GHz":spectra_k["A"][1]-spectra_k["A"][0],
            "equal_hole_side_um":float(np.mean(sides)),"equal_hole_K_frequencies_GHz":equal_f.tolist(),
            "equal_hole_K_direct_gap_GHz":float(equal_f[1]-equal_f[0]),"equal_hole_diagnostics":equal_d,
        })
        del eta_a,eta_b,tensor_a,tensor_b,equal_tensor,p
    summary = summarize(config,output)
    render_report(output)
    print(json.dumps({"status":summary["status"],"metrics":summary["metrics"]},indent=2),flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=ROOT/"configs/valley_bulk_v1.json")
    parser.add_argument("--output",type=Path,default=ROOT/"results/valley_waveguide_feasibility_v1/bulk")
    parser.add_argument("--report-only",action="store_true")
    args = parser.parse_args()
    if args.report_only:
        render_report(args.output)
        return
    try:
        run(args.config.resolve(),args.output.resolve())
    except Exception as exc:
        args.output.mkdir(parents=True,exist_ok=True)
        write_json(args.output/"failure.json", {"status":"stopped", "exception_type":type(exc).__name__,"message":str(exc)})
        raise


if __name__ == "__main__":
    main()
