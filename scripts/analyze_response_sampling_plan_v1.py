"""Audit saved data, describe response maps, and freeze 40 unevaluated geometries.

No forward solver is called. No COMSOL execution or ML training is performed.
Uses the existing NumPy/SciPy environment; plotting is a separate script.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import LinearNDInterpolator, RBFInterpolator
from scipy.spatial import Delaunay, cKDTree
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from audit_atlas_validation_v1 import (audit, Evidence, coordinate_groups,
                                     verified_evaluations, verify_hashes)

VERSION = "response_sampling_plan_v1"
SOURCE_RUNS = ("pure_pwe_multistart_v1", "pure_pwe_response_atlas_v1",
               "pure_pwe_response_atlas_v2", "pure_pwe_atlas_validation_v1")
FIELDS = ("lower_edge_GHz", "upper_edge_GHz", "gap_GHz", "mid_GHz")
GROUP_TOL = 1e-8
SEPARATION = 0.045
GRID_SIZE = 101


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_csv(path, rows, keys):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def describe_bands(f):
    f = np.asarray(f, dtype=np.float64)
    if f.shape != (281, 2) or not np.isfinite(f).all() or (np.diff(f, axis=1) < 0).any():
        raise ValueError("Malformed saved bands")
    lower, upper = float(f[:, 0].max()), float(f[:, 1].min())
    return dict(lower_edge_GHz=lower, upper_edge_GHz=upper,
                gap_GHz=upper-lower, mid_GHz=(upper+lower)/2,
                lower_edge_k_index=int(f[:, 0].argmax()),
                upper_edge_k_index=int(f[:, 1].argmin()), positive_path_gap=upper > lower)


def correlations(rows):
    x = np.array([[r["x1"], r["x2"]] for r in rows])
    return {kind: {field: [float(np.corrcoef(x[:, j], [r[field] for r in rows])[0, 1])
                           if kind == "pearson" else
                           float(spearmanr(x[:, j], [r[field] for r in rows]).statistic)
                           for j in range(2)] for field in FIELDS}
            for kind in ("pearson", "spearman")}


def metric(errors):
    e = np.asarray(errors, dtype=float)
    if not len(e):
        return None
    return dict(count=len(e), MAE_GHz=float(np.abs(e).mean()),
                RMSE_GHz=float(np.sqrt(np.mean(e**2))),
                max_absolute_GHz=float(np.abs(e).max()),
                fraction_within_0_05_GHz=float(np.mean(np.abs(e) <= .05)))


def compare_interpolants(rows):
    x = np.array([[r["x1"], r["x2"]] for r in rows])
    y = np.array([[r[f] for f in FIELDS] for r in rows])
    models = []
    for name in ("frozen_RBF_no_polynomial", "RBF_linear_polynomial", "piecewise_linear"):
        detail, errors_inside, errors_outside = [], [], []
        for i in range(len(x)):
            keep = np.arange(len(x)) != i
            inside = bool(Delaunay(x[keep]).find_simplex(x[i]) >= 0)
            if name == "piecewise_linear":
                fit = LinearNDInterpolator(x[keep], y[keep])
            else:
                fit = RBFInterpolator(x[keep], y[keep], kernel="thin_plate_spline",
                                      smoothing=.02,
                                      degree=-1 if name == "frozen_RBF_no_polynomial" else 1)
            prediction = np.asarray(fit(x[i:i+1])).reshape(-1)
            error = prediction-y[i]
            finite = bool(np.isfinite(error).all())
            if inside and not finite:
                raise ValueError("Interpolation failed inside hull")
            if finite:
                (errors_inside if inside else errors_outside).append(error)
            detail.append(dict(id=rows[i]["id"], x1=float(x[i, 0]), x2=float(x[i, 1]),
                               inside_hull=inside, error_GHz=float(error[2]) if finite else None,
                               errors={f:float(error[j]) if finite else None for j,f in enumerate(FIELDS)}))
        models.append(dict(name=name, rows=detail,
                           interior=metric([e[2] for e in errors_inside]),
                           boundary=metric([e[2] for e in errors_outside]),
                           by_response={f:{"interior":metric([e[j] for e in errors_inside]),
                                           "boundary":metric([e[j] for e in errors_outside])}
                                        for j,f in enumerate(FIELDS)}))
    return dict(models=models, hyperparameter_search=False,
                scope="Descriptive leave-one-geometry-group-out diagnostics; not independent test performance.")


def collect_data():
    source_audit = audit(ROOT)
    evidence = Evidence()
    evidence.hashes.update(source_audit["source_snapshot_hashes"])
    raw, m25, config = [], [], None
    for name in SOURCE_RUNS:
        out = ROOT / "results" / name
        manifest = evidence.read(out / "manifest.json")
        candidate = manifest["effective_forward_config"]
        if config is None:
            config = candidate
        elif candidate != config:
            raise ValueError("Source formulations differ")
        _, values = verified_evaluations(out, manifest, evidence)
        for value in values.values():
            x = value["normalized_x"]
            row = dict(x1=x[0], x2=x[1], L1_um=value["sides_um"][0], L2_um=value["sides_um"][1],
                       source_run=name, evaluation_path=value["evaluation_path"],
                       evaluation_key=value["evaluation_key"], scientific_fingerprint=value["scientific_fingerprint"],
                       cutoff=value["cutoff"], elapsed_seconds=value["elapsed_seconds"],
                       point_backends=sorted(set(value["checks"]["point_backends"])),
                       frequencies_GHz=value["frequencies_GHz"],
                       gradient_reliable=value["gradient_reliable"],
                       gradient_GHz_per_um=value["gradient_GHz_per_um"],
                       **describe_bands(value["frequencies_GHz"]))
            if row["gap_GHz"] != value["gap_GHz"]:
                raise ValueError("Recomputed signed gap differs")
            (raw if value["cutoff"] == 20 else m25).append(row)
    raw.sort(key=lambda r:(r["x1"], r["x2"], r["evaluation_path"]))
    groups = coordinate_groups([[r["x1"],r["x2"]] for r in raw], GROUP_TOL)
    rows = []
    for i, group in enumerate(groups):
        row = dict(raw[group[0]])
        spread = max(abs(raw[j]["gap_GHz"]-row["gap_GHz"]) for j in group)
        band_spread = max(float(np.max(np.abs(np.asarray(raw[j]["frequencies_GHz"])-np.asarray(row["frequencies_GHz"])))) for j in group)
        if max(spread, band_spread) > 1e-5:
            raise ValueError("Near-duplicate geometry labels conflict")
        row.update(id=f"P{i+1:03d}", group_size=len(group), group_gap_spread_GHz=spread,
                   group_full_band_spread_GHz=band_spread,
                   group_sources=[raw[j]["evaluation_path"] for j in group])
        rows.append(row)
    reference_path = ROOT / "data/processed/bands.npz"
    evidence.hashes[str(reference_path.resolve())] = sha(reference_path)
    bounds = np.asarray(config["side_multiplier_bounds"])*config["a_um"]/np.sqrt(3)
    lower, width = bounds[:, 0], np.diff(bounds, axis=1).ravel()
    reference = []
    with np.load(reference_path, allow_pickle=False) as data:
        if data["F"].shape != (2,8,8,281,2):
            raise ValueError("Unexpected reference shape")
        expected_k=config["full_path_start"]+config["full_path_step"]*np.arange(config["full_path_count"])
        if not np.allclose(data["k"],expected_k,rtol=0,atol=1e-12):
            raise ValueError("Reference sampled path differs")
        for i, l1 in enumerate(data["L1_um"]):
            for j, l2 in enumerate(data["L2_um"]):
                x = (np.array([l1,l2])-lower)/width
                reference.append(dict(id=f"R{i*8+j+1:03d}", x1=float(x[0]), x2=float(x[1]),
                                      L1_um=float(l1), L2_um=float(l2),
                                      source="bands.npz; structure index0 para",
                                      **describe_bands(data["F"][0,i,j])))
    for rel in ("configs/geometry_spec.yaml", "configs/pure_pwe_math_inverse_v1.json"):
        evidence.hashes[str((ROOT/rel).resolve())] = sha(ROOT/rel)
    evidence.recheck()
    return source_audit, evidence, config, bounds, rows, raw, m25, reference


def inventory_and_exclusions(config, evidence):
    """Inventory other experiments without treating their labels as validated data."""
    inventory, coordinates = [], []
    for folder in sorted((ROOT / "results").iterdir()):
        if not folder.is_dir() or folder.name == VERSION:
            continue
        paths = sorted(folder.rglob("evaluations/*.json"))
        matches, complete = 0, 0
        for path in paths:
            obj = json.loads(path.read_text())
            ident = obj.get("identity", {})
            if ident.get("evaluator") != "fixed-radial-direct-quadrature-v1":
                continue
            source_config = ident.get("config", {})
            physical_keys = ("a_um","eps_background","eps_hole","geometry","side_multiplier_bounds")
            if any(source_config.get(k) != config.get(k) for k in physical_keys):
                continue
            x = [float.fromhex(v) for v in ident["normalized_x_hex"]]
            if len(x) != 2 or not np.isfinite(x).all() or np.any(np.array(x)<0) or np.any(np.array(x)>1):
                raise ValueError("Malformed known geometry")
            coordinates.append(x)
            matches += 1
            complete += int("result" in obj)
            evidence.hashes[str(path.resolve())] = sha(path)
        proxy_side_pairs = 0
        # Earlier radial audits use a different record layout. Their mixed-fidelity
        # labels stay excluded, but finite-difference and proxy coordinates count
        # as previously investigated geometries for novelty.
        if folder.name == "radial_quadrature_audit_v1":
            path = folder / "results.json"
            obj = evidence.read(path)
            cfg = obj["config"]
            if any(cfg[k] != config[k] for k in ("a_um", "eps_background", "eps_hole")):
                raise ValueError("Unexpected radial audit material/lattice")
            scale = config["a_um"]/np.sqrt(3)
            box = np.asarray(config["side_multiplier_bounds"])*scale
            def visit(value):
                nonlocal proxy_side_pairs
                if isinstance(value, dict):
                    sides = value.get("sides_um")
                    if isinstance(sides, list) and len(sides) == 2 and all(isinstance(v,(int,float)) for v in sides):
                        x = (np.asarray(sides)-box[:,0])/np.diff(box,axis=1).ravel()
                        if np.isfinite(x).all() and np.all(x>=-1e-12) and np.all(x<=1+1e-12):
                            coordinates.append(np.clip(x,0,1).tolist())
                            proxy_side_pairs += 1
                    for child in value.values():
                        visit(child)
                elif isinstance(value,list):
                    for child in value:
                        visit(child)
            visit(obj)
            for case_path in sorted((folder/"cases").glob("*.json")):
                visit(evidence.read(case_path))
        inventory.append(dict(experiment=folder.name, evaluation_json_files=len(paths),
                              same_geometry_family_records=matches, completed_same_family_records=complete,
                              mixed_fidelity_proxy_coordinate_occurrences=proxy_side_pairs,
                              label_use="audited baseline" if folder.name in SOURCE_RUNS else "excluded; other formulation, provenance or scope",
                              coordinates_used_only_for_novelty=matches+proxy_side_pairs>0))
    return inventory, coordinates


def make_plan(existing, reference, all_known, bounds, hashes):
    lower, width = bounds[:,0], np.diff(bounds,axis=1).ravel()
    old = np.asarray(all_known+[[r["x1"],r["x2"]] for r in existing+reference])
    old = np.unique(old,axis=0)
    axis = np.linspace(0.,1.,GRID_SIZE)
    pool = np.asarray([(x,y) for x in axis for y in axis])
    chosen, rows = [], []

    def choose(split, role, mask):
        occupied = old if not chosen else np.vstack([old,chosen])
        distance = cKDTree(occupied).query(pool)[0]
        eligible = mask & (distance >= SEPARATION)
        if not eligible.any():
            raise ValueError(f"No candidate satisfies frozen separation: {split}/{role}")
        score = np.where(eligible,distance,-np.inf)
        winners = np.flatnonzero(np.isclose(score,score.max(),atol=1e-15,rtol=0))
        idx = min(winners, key=lambda i:tuple(pool[i]))
        x = pool[idx].copy()
        sides = lower+width*x
        count = 1+sum(r["split"] == split for r in rows)
        row = dict(id=("T" if split=="test" else "D")+f"{count:02d}", split=split, role=role,
                   x1=float(x[0]),x2=float(x[1]),L1_um=float(sides[0]),L2_um=float(sides[1]),
                   x1_hex=float(x[0]).hex(),x2_hex=float(x[1]).hex(),
                   nearest_existing_normalized=float(cKDTree(old).query(x)[0]),
                   separation_at_selection_normalized=float(distance[idx]),
                   label_status="not_generated",fabrication_status="not_assessed_process_limits_missing",
                   planned_cutoff=20,proposed_M25_spot_check=False)
        rows.append(row)
        chosen.append(x)

    interior = np.all((pool>0)&(pool<1),axis=1)
    # Test selection is entirely coordinate-based, before development selection.
    for dim in range(2):
        for edge in (0.,1.):
            mask = (pool[:,dim] == edge)&(pool[:,1-dim]>0)&(pool[:,1-dim]<1)
            choose("test",f"boundary_x{dim+1}_{int(edge)}",mask)
    for i in range(4):
        for j in range(4):
            mask = interior&(pool[:,0]>=i/4)&(pool[:,0]<(i+1)/4)&(pool[:,1]>=j/4)&(pool[:,1]<(j+1)/4)
            choose("test",f"interior_stratum_{i+1}_{j+1}",mask)
    for dim in range(2):
        for edge in (0.,1.):
            mask=(pool[:,dim]==edge)&(pool[:,1-dim]>0)&(pool[:,1-dim]<1)
            choose("development",f"boundary_x{dim+1}_{int(edge)}",mask)
    for _ in range(16):
        choose("development","interior_maximin_coverage",interior)
    # Preregister 2 boundary and 2 interior M25 spot checks in each split.
    for split in ("development","test"):
        for boundary in (True,False):
            subset=[r for r in rows if r["split"]==split and r["role"].startswith("boundary")==boundary]
            subset.sort(key=lambda r:(-r["nearest_existing_normalized"],r["id"]))
            for row in subset[:2]:
                row["proposed_M25_spot_check"]=True
    points=np.array(chosen)
    pairwise=np.linalg.norm(points[:,None]-points[None,:],axis=-1)
    np.fill_diagonal(pairwise,np.inf)
    checks=dict(count=len(rows),development_count=sum(r["split"]=="development" for r in rows),
                test_count=sum(r["split"]=="test" for r in rows),
                minimum_pairwise_distance=float(pairwise.min()),
                minimum_distance_to_known_geometry=float(cKDTree(old).query(points)[0].min()),
                old_coordinate_count=len(old), all_within_exact_bounds=bool(((points>=0)&(points<=1)).all()),
                test_interior_strata=sum(r["split"]=="test" and r["role"].startswith("interior") for r in rows),
                proposed_M25_count=sum(r["proposed_M25_spot_check"] for r in rows))
    assert checks["count"]==40 and checks["development_count"]==checks["test_count"]==20
    assert min(checks["minimum_pairwise_distance"],checks["minimum_distance_to_known_geometry"])>=SEPARATION
    return dict(version=VERSION, status="coordinates_frozen_labels_not_generated", rows=rows,
                bounds_um=bounds.tolist(),selection=dict(candidate_grid_size=GRID_SIZE,
                minimum_normalized_separation=SEPARATION,near_duplicate_grouping_tolerance=GROUP_TOL,
                method="test: 4 boundaries+16 strata, then development: 4 boundaries+16 maximin interior",
                tie_break="lexicographically smallest candidate within 1e-15 of largest distance",
                labels_used_for_selection=False,reference_coordinates_excluded=True,
                other_known_same_family_coordinates_excluded=True,selection_order="T01..T20 then D01..D20"),
                checks=checks,source_snapshot_hashes=dict(hashes),
                test_policy="Reserve test labels until preprocessing, predictor and hyperparameters are frozen. Do not tune on test errors. Any later use consumes this holdout; draw a new holdout for another confirmatory test.",
                validation_policy="Report M20 prediction errors at all 20 test geometries and separately 16 interior/4 boundary. Report MAE, RMSE, maximum, and fraction with gap error <=0.05 GHz; retain all failures. M25 spot checks measure separate numerical refinement, not surrogate accuracy. Existing final inverse checks remain unchanged.",
                scope="Designed spatial holdout, not iid generalization, global feasibility, full-zone bandgap or fabrication certification.")


def timing(raw,m25):
    stats={}
    for label,rows in (("M20",raw),("M25",m25)):
        values=np.array([r["elapsed_seconds"] for r in rows])
        stats[label]=dict(count=len(values),minimum_seconds=float(values.min()),
                          median_seconds=float(np.median(values)),mean_seconds=float(values.mean()),
                          p90_seconds=float(np.quantile(values,.9)),maximum_seconds=float(values.max()))
    scenarios={}
    for n in (0,8,20,40):
        scenarios[f"40_M20_plus_{n}_M25"]={kind+"_minutes":(40*stats["M20"][kind+"_seconds"]+n*stats["M25"][kind+"_seconds"])/60
                                           for kind in ("median","mean","p90")}
    return dict(per_evaluation=stats,scenarios=scenarios,
                interpretation="Historical CUDA evaluation-time sums on saved hardware, not a new benchmark or wall-time guarantee. Includes stored evaluator time; excludes queueing, driver/report overhead and future failures. P90-rate scenario is not a confidence bound.")


def report(a,p):
    rows=a["datasets"]["pwe"]["rows"]
    lines=["# Existing response data and frozen 40-geometry pilot", "",
           "This report was generated from saved data only. No new PWE or COMSOL simulations were run.","",
           "## Data audit and scope", "",
           f"Fresh replay audit: `{a['audit_status']}`. The four completed compatible experiments supply {a['datasets']['pwe']['raw_count']} M20 records, represented by {len(rows)} geometry groups at normalized tolerance 1e-8. All source identities and files are retained; labels are not averaged.",
           "The original atlas contained 58 records/56 groups; the completed atlas-validation experiment supplies 8 further known M20 geometries. These are development observations, not future test data.",
           "The 64 para COMSOL reference geometries are analyzed separately. The r1 structure is excluded because its provenance remains unresolved. Other experimental solver variants and Studio runs are inventoried and excluded from the fitted label set; their matching geometry coordinates are excluded when selecting novel samples. The baseline is a deliberately audited subset, not a claim that every other saved result is unusable.","",
           f"Exact box: L1={p['bounds_um'][0][0]:.12f}..{p['bounds_um'][0][1]:.12f} µm; L2={p['bounds_um'][1][0]:.12f}..{p['bounds_um'][1][1]:.12f} µm. Lattice a=242.5 µm, permittivities 9/1, TE(H_z), fixed opposite clipped triangular holes.",
           "Lower gap edge=max_k f1; upper gap edge=min_k f2; signed gap=upper-lower; centre=(upper+lower)/2. When the signed gap is nonpositive, centre is only the midpoint of overlapping edges. The 281 sampled path points are not 281 independent geometries.","",
           "## Descriptive relationships", "",
           "Coefficients below describe these particular sampled designs. They do not establish causality, independent generalization or a unique inverse. PWE points were selected adaptively and are clustered.","",
           "|Dataset|Response|Pearson L1|Pearson L2|Spearman L1|Spearman L2|", "|---|---|---:|---:|---:|---:|"]
    for dataset in ("pwe","reference"):
        for field in FIELDS:
            c=a['correlations'][dataset]
            vals=c['pearson'][field]+c['spearman'][field]
            lines.append(f"|{dataset}|{field}|"+"|".join(f"{v:.4f}" for v in vals)+"|")
    lines += ["", "|Dataset|Signed-gap range GHz|Midpoint range GHz|Positive gaps|", "|---|---:|---:|---:|"]
    for name in ("pwe","reference"):
        d=a["datasets"][name]["rows"]
        lines.append(f"|{name}|{min(r['gap_GHz'] for r in d):.6f}..{max(r['gap_GHz'] for r in d):.6f}|{min(r['mid_GHz'] for r in d):.6f}..{max(r['mid_GHz'] for r in d):.6f}|{sum(r['positive_path_gap'] for r in d)}/{len(d)}|")
    lines += ["", "## Existing-data prediction diagnostics", "",
              "All models are rebuilt on the augmented, deduplicated PWE-only set with no tuning; both RBF variants use smoothing 0.02. Whole geometry groups are held out. Errors outside the remaining convex hull are separated; piecewise-linear interpolation abstains there. These exploratory diagnostics must not be substituted for the reserved 20-point test.","",
              "|Model|Interior n|Gap MAE GHz|Worst gap error GHz|Fraction within 0.05 GHz|Outside-hull n|Outside-hull worst GHz|", "|---|---:|---:|---:|---:|---:|---:|"]
    for m in a["cv"]["models"]:
        v,b=m["interior"],m["boundary"]
        lines.append(f"|{m['name']}|{v['count']}|{v['MAE_GHz']:.6f}|{v['max_absolute_GHz']:.6f}|{v['fraction_within_0_05_GHz']:.1%}|{b['count'] if b else 0}|{format(b['max_absolute_GHz'],'.6f') if b else 'abstains'}|")
    lines += ["", "## Frozen pilot protocol", "",
              "1. Select 20 tests first using coordinates only: 16 interior strata (4x4) and one point on each exact boundary.",
              "2. Select 20 development points: 4 boundary points and 16 additional interior maximum-distance points.",
              "3. Use a 101x101 candidate grid, deterministic lexicographic ties, and normalized separation >=0.045 from prior known geometries, reference coordinates, and every other new point. No outcome values influence selection.",
              "4. Generate development labels first. Freeze predictor choices using only existing+development data. Generate/unseal test labels last and report all 20 outcomes. Do not tune further using this test set.",
              "5. Label all 40 at M20 with the unchanged direct-quadrature formulation, full 281-point path, float64/complex128, projector order 128 and material arc order 64. Save full bands, edge locations, solver diagnostics and provenance; retain no-gap cases and failures.",
              "6. Optionally refine the 8 preregistered spot-check geometries at M25 (4 per split; 2 boundary+2 interior) without changing geometry. Keep these labels separate. Final inverse acceptance still needs the unchanged per-candidate M20/M25 checks; these 8 checks do not certify all 40.",
              "7. The current inverse baseline is gap-width matching. Both edges and centre are stored for analysis; a joint width+centre objective would be a separately defined experiment.","",
              p["test_policy"],"",p["validation_policy"],"",
              "No fabrication process or numerical minimum-feature/spacing/rounding limits have been specified. The plan stays inside the existing geometry box, but does not label any proposed point fabrication-ready. Record fabrication checks when process limits are available; the current 2D lossless model does not measure assembled-device loss.","",
              f"Plan checks: {p['checks']['count']} unique points; 20+20 split; minimum pairwise normalized distance={p['checks']['minimum_pairwise_distance']:.6f}; minimum distance to prior known/reference geometries={p['checks']['minimum_distance_to_known_geometry']:.6f}.","",
              "|ID|Split|L1 um|L2 um|Role|M25 spot check|", "|---|---|---:|---:|---|---|"]
    for r in sorted(p["rows"],key=lambda r:r["id"]):
        lines.append(f"|{r['id']}|{r['split']}|{r['L1_um']:.9f}|{r['L2_um']:.9f}|{r['role']}|{'yes' if r['proposed_M25_spot_check'] else ''}|")
    lines += ["", "## Historical timing projection", "",a["timing"]["interpretation"],"",
              "|Scenario|At historical median rate, min|At historical mean rate, min|At historical P90 rate, min|", "|---|---:|---:|---:|"]
    for name,d in a["timing"]["scenarios"].items():
        lines.append(f"|{name}|{d['median_minutes']:.1f}|{d['mean_minutes']:.1f}|{d['p90_minutes']:.1f}|")
    lines += ["", "For scheduling, reserve roughly 1.5-2 hours for 40 M20 evaluations, or 2-3 hours with the 8 proposed M25 checks on comparable available CUDA hardware. CPU runtime is not estimated from these CUDA timings.","",
              "## Files and reproduction", "",
              "- response_maps.png/svg: separate PWE and reference gap/centre maps.",
              "- band_edges.png/svg: separate lower/upper band-edge maps.",
              "- sampling_plan.png/svg: existing points and the 40 reserved geometries.",
              "- correlations.png/svg: descriptive Pearson/Spearman relationships.",
              "- sampling_plan.csv/json: full-precision coordinates, split, roles and frozen protocol.",
              "- pwe_geometry_summary.csv, reference_geometry_summary.csv: labels derived from saved bands.",
              "- analysis.json: metrics, source inventory, provenance, preserved bands and diagnostics.",
              "- source_audit.json: fresh replay of saved checkpoint/optimizer evidence; no physics calls.",
              "- artifact_hashes.json: checksums of generated deliverables.","",
              "Re-run `scripts/analyze_response_sampling_plan_v1.py --outdir <new-directory>` using the existing repo-review Python environment, then `scripts/plot_response_sampling_plan_v1.py --analysis <dir>/analysis.json --plan <dir>/sampling_plan.json --outdir <dir>`. Existing output directories are never overwritten by the analysis script.","",
              "All maps show observations plus explicitly labeled interpolation. They are not full-Brillouin-zone/continuum certificates or verified families of inverse designs."]
    return "\n".join(lines)+"\n"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir",type=Path,default=ROOT/"results"/VERSION)
    args=parser.parse_args()
    out=args.outdir.resolve()
    if out.exists():
        raise ValueError("Refusing to overwrite existing analysis directory")
    src,evidence,config,bounds,rows,raw,m25,reference=collect_data()
    inventory,known=inventory_and_exclusions(config,evidence)
    plan=make_plan(rows,reference,known,bounds,evidence.hashes)
    data=dict(version=VERSION,generated_utc=datetime.now(timezone.utc).isoformat(),
              physics_executed=False,audit_status=src["status"],bounds_um=bounds.tolist(),
              datasets=dict(pwe=dict(rows=rows,raw_count=len(raw),geometry_group_count=len(rows),
                                     duplicate_groups=[r for r in rows if r["group_size"]>1],
                                     included_runs=list(SOURCE_RUNS)),reference=dict(rows=reference,structure="para",separate_from_PWE=True)),
              correlations=dict(pwe=correlations(rows),reference=correlations(reference)),
              cv=compare_interpolants(rows),timing=timing(raw,m25),inventory=inventory,
              numerical_config=config,source_snapshot_hashes=evidence.hashes,
              implementation_sha256=sha(__file__),
              numerical_scope="Signed sampled-path gaps only; no full-zone or fabrication certification.")
    evidence.recheck()
    out.mkdir(parents=True)
    save_json(out/"source_audit.json",src)
    save_json(out/"analysis.json",data)
    save_json(out/"sampling_plan.json",plan)
    save_csv(out/"sampling_plan.csv",plan["rows"],list(plan["rows"][0]))
    fields=["id","x1","x2","L1_um","L2_um",*FIELDS,"positive_path_gap","lower_edge_k_index","upper_edge_k_index"]
    save_csv(out/"pwe_geometry_summary.csv",rows,fields+["group_size","source_run","evaluation_path"])
    save_csv(out/"reference_geometry_summary.csv",reference,fields+["source"])
    (out/"REPORT.md").write_text(report(data,plan),encoding="utf-8")
    save_json(out/"artifact_hashes.json",{p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()})
    print(json.dumps(dict(output=str(out),audit=src["status"],pwe_raw=len(raw),pwe_groups=len(rows),
                          plan_checks=plan["checks"],correlations=data["correlations"],timing=data["timing"]),indent=2))


if __name__ == "__main__":
    main()
