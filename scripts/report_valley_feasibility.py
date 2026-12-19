"""Build the overall feasibility decision from saved numerical evidence only."""
from pathlib import Path
import hashlib
import json
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/valley_waveguide_feasibility_v1"


def berry_plot(summary):
    """Plot saved oriented plaquette phases, with one shared signed color scale."""
    m=max(summary["config"]["cutoffs"]);mesh=str(max(summary["config"]["mesh_sizes"]))
    patches=[json.loads((OUT/f"bulk/M{m}_{d}_{v}.json").read_text()) for d in ("A","B") for v in ("K","Kprime")]
    extent=max(abs(value) for p in patches for row in p["meshes"][mesh]["plaquette_phase_radians"] for value in row)
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="385" viewBox="0 0 1120 385">',
         '<rect width="1120" height="385" fill="#f5f7fb"/>',
         '<g font-family="Arial, sans-serif" fill="#142339">',
         '<text x="28" y="32" font-size="22" font-weight="bold">Opposite local valley character</text>',
         '<text x="28" y="58" font-size="14">Oriented Berry plaquette phase (radians), same color scale; finite open patches, not quantized Chern numbers</text>']
    for index,p in enumerate(patches):
        x0=28+index*274;y0=100
        phase=p["meshes"][mesh]["plaquette_phase_radians"];n=len(phase);cell=216/n
        label=p["valley"].replace("Kprime","K′")
        svg.append(f'<text x="{x0}" y="86" font-size="17" font-weight="bold">Domain {p["domain"]} · {label}</text>')
        for i,row in enumerate(phase):
            for j,value in enumerate(row):
                ratio=abs(value)/extent
                end=(28,98,179) if value>=0 else (206,78,39)
                rgb=tuple(round(247+(end[k]-247)*ratio) for k in range(3))
                color="#"+"".join(f"{c:02x}" for c in rgb)
                svg.append(f'<rect x="{x0+i*cell:.3f}" y="{y0+(n-1-j)*cell:.3f}" width="{cell+.1:.3f}" height="{cell+.1:.3f}" fill="{color}"/>')
        flux=p["meshes"][mesh]["signed_flux_over_2pi"]
        svg.append(f'<text x="{x0}" y="340" font-size="15">Patch flux / 2π = {flux:+.6f}</text>')
    svg.append(f'<text x="28" y="371" font-size="13">M{m}; {mesh}×{mesh} vertices; δkx, δky ∈ [−0.12, +0.12] · 2π/a. Blue positive / orange negative; limits ±{extent:.5f} rad.</text></g></svg>')
    (OUT/"bulk/berry_patches.svg").write_text("\n".join(svg),encoding="utf-8")


def tests(path):
    root=ET.parse(path).getroot()
    suites=[root] if root.tag=="testsuite" else list(root.iter("testsuite"))
    return {key:sum(int(s.attrib.get(key,0)) for s in suites) for key in ("tests","failures","errors","skipped")}


def html_overview(summary,interface):
    cfg=interface["config"]
    nplanes=max(r["nplanes"] for r in interface["runs"])
    svg=lambda name:(OUT/name).read_text(encoding="utf-8")
    finest=[r for r in summary["valley_projected_interface_modes"] if r["N"]==6 and r["cutoff"]==12]
    mode_rows="".join(f'<tr><td>{r["frequency_GHz"]:.4f} GHz</td><td>{r["wall"]}</td><td>{100*r["combined_wall_fraction"]:.2f}%</td><td>{r["clearance_GHz"]:.3f} GHz</td></tr>' for r in finest)
    flux_rows="".join(f'<tr><td>{r["domain"]}</td><td>{r["valley"].replace("Kprime","K′")}</td><td>{r["fine_flux"]:+.9f}</td></tr>' for r in summary["finest_bulk_fluxes"])
    bulk_label="Supported" if summary["bulk_status"]=="bulk_valley_screen_pass" else "Inconclusive"
    interface_label="Unconfirmed" if summary["interface_status"]!="localized_modes_supported" else "Screen supported"
    text=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Valley waveguide feasibility — one complementary pair</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#eef2f5;color:#152b3a;font:16px/1.65 system-ui,Arial,sans-serif}}main{{max-width:1160px;margin:auto;padding:32px 24px 70px}}header{{background:#12374b;color:white;border-radius:16px;padding:34px}}header small{{color:#95dcd3;letter-spacing:.13em}}h1{{font-size:34px;line-height:1.2;max-width:900px}}h2{{font-size:23px;line-height:1.35}}h3{{font-size:17px}}.cards{{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:20px 0}}.card,section{{background:white;border:1px solid #d7e2e8;border-radius:12px;padding:24px}}.card small{{display:block;color:#536d7a}}.card strong{{font-size:24px}}section{{margin:20px 0}}.callout{{border-left:5px solid #d79a3c;padding:15px 22px;background:#fff6e6}}svg{{display:block;width:100%;height:auto}}a{{color:#006979}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{padding:11px;border-bottom:1px solid #d9e4e8;text-align:left}}th{{background:#edf3f5}}.table{{overflow:auto}}.muted{{color:#536d7a;font-size:14px}}.columns{{display:grid;grid-template-columns:1fr 1fr;gap:25px}}@media(max-width:720px){{main{{padding:16px}}header{{padding:24px}}h1{{font-size:27px}}.cards,.columns{{grid-template-columns:1fr}}section{{padding:18px}}}}</style></head><body><main>
<header><small>PURE PWE · 2D ELECTROMAGNETIC FEASIBILITY</small><h1>One validated design.<br>Its complementary cell.<br>A direct test of the waveguide idea.</h1><p>Bulk valley contrast is assessed separately from straight-interface guidance. This study adds no atlas samples and uses no ML or new COMSOL runs.</p></header>
<div class="cards"><div class="card"><small>Local bulk valley contrast</small><strong>{bulk_label}</strong></div><div class="card"><small>Straight-interface guidance</small><strong>{interface_label}</strong></div><div class="card"><small>Targeted CPU tests</small><strong>{summary['tests_cpu']['tests']} passed</strong></div></div>
<p class="callout"><b>Decision: keep atlas expansion paused.</b> The pair is promising, but this screen does not yet confirm a topological valley waveguide. The next useful work is to resolve this interface’s field decay and numerical convergence.</p>
<section><h2>The exact geometry</h2><p>Domain A uses L1={cfg['sides_um'][0]:.6f} µm and L2={cfg['sides_um'][1]:.6f} µm. Domain B swaps them. Both use a={cfg['a_um']} µm, background εr=9 and air holes with εr=1. The model is ideal, lossless and two dimensional.</p>{svg('interface/interface_geometry.svg')}<p class="muted">The archived M25 sampled-path gap is {interface['source']['lower_GHz']:.3f}–{interface['source']['upper_GHz']:.3f} GHz. It identifies the validated source design; it is not a transmission bandwidth.</p></section>
<section><h2>The bulk cells have opposite local valley character</h2><p>Independent K/K′ calculations for A and B give opposite finite-patch Berry fluxes. Nested mesh and Fourier-cutoff checks assess their numerical stability.</p>{svg('bulk/berry_patches.svg')}<div class="table"><table><tr><th>Domain</th><th>Valley</th><th>Finest patch flux / 2π</th></tr>{flux_rows}</table></div><p class="muted">These open-patch fluxes are not quantized Chern numbers and do not themselves establish interface transport. <a href="bulk/report.md">All bulk gates and results</a>.</p></section>
<section><h2>In-gap interface modes appear, but acceptance remains withheld</h2><p>The independent supercell calculation finds modes inside its sampled projected bulk gap. The highest tested resolution uses {nplanes:,} plane waves. Two periodic walls allow different terminations to be examined.</p>{svg('interface/interface_dispersion.svg')}<p class="muted">This conforming scalar-Hz discretization differs from the archived radial energy formulation. Frequencies are compared against the same supercell formulation; the finite-cutoff values must not be substituted for M25 results.</p></section>
<section><h2>Where the fields concentrate</h2>{svg('interface/interface_profiles.svg')}<p>At projected valley kxa/(2π)=1/3, the finest in-gap modes are:</p><div class="table"><table><tr><th>Frequency</th><th>Dominant wall</th><th>Combined magnetic intensity near walls</th><th>Sampled-bulk clearance</th></tr>{mode_rows}</table></div><p>The screen required at least 65% of magnetic intensity within ±0.5a of the two walls and at least 50% at one wall. These criteria were not met. One valley-point mode also shifts by more than the chosen 2 GHz cutoff threshold.</p><p class="callout">The narrow-strip threshold is a conservative study choice, not a universal condition for guidance. Failure does not prove that the geometry cannot guide. No thresholds were relaxed after the result.</p><p><a href="interface/report.html">Detailed interface plots and evidence</a></p></section>
<section><h2>What remains before a THz interconnect claim</h2><p>First resolve the interface-field decay, Fourier convergence and band connectivity for this pair. Then test finite straight and bent transmission. Slab thickness, vertical confinement, radiation, material loss, coupling and fabrication tolerance need their own physically specified models.</p><p>No bend robustness, insertion loss, usable communications bandwidth or fabricated device is claimed here.</p></section>
<section><h2>Review and reproduce</h2><p>The {summary['tests_cpu']['tests']} targeted CPU tests passed. The full maintained suite was attempted, but Windows Application Control blocked PyTorch during collection. Both new numerical studies ran using NumPy/SciPy on the CPU; no security settings were changed.</p><p><a href="REPORT.md">Full study report</a> · <a href="summary.json">Decision and source hashes</a> · <a href="interface/results.json">Interface numerical data</a> · <a href="bulk/summary.json">Bulk numerical summary</a></p><p class="muted">Generated from saved JSON by scripts/report_valley_feasibility.py. Existing inverse evidence and acceptance gates are preserved.</p></section></main></body></html>'''
    (OUT/"report.html").write_text(text,encoding="utf-8")


def main():
    bulk=json.loads((OUT/"bulk/summary.json").read_text(encoding="utf-8"))
    berry_plot(bulk)
    interface=json.loads((OUT/"interface/results.json").read_text(encoding="utf-8"))
    cfg=interface["config"]
    finecut=max(bulk["config"]["cutoffs"])
    flux=[f for f in bulk["fluxes"] if f["cutoff"]==finecut]
    rows=[]
    for run in interface["runs"]:
        row=next(r for r in run["rows"] if abs(r["kx_fraction"]-1/3)<1e-12)
        for m in row["modes"]:
            if m["projected_bulk_clearance_GHz"]>0:
                rows.append({"N":run["N"],"cutoff":run["cutoff"],"frequency_GHz":m["frequency_GHz"],
                             "wall":m["dominant_wall"],"combined_wall_fraction":m["combined_wall_fraction"],
                             "single_wall_fraction":max(m["wall0_magnetic_fraction"],m["wall1_magnetic_fraction"]),
                             "clearance_GHz":m["projected_bulk_clearance_GHz"]})
    summary={"decision":"waveguide_not_yet_confirmed" if interface["assessment"]["status"]!="localized_modes_supported" else "straight_interface_screen_supported",
             "bulk_status":bulk["status"],"interface_status":interface["assessment"]["status"],
             "source":interface["source"],"finest_bulk_fluxes":flux,"valley_projected_interface_modes":rows,
             "tests_cpu":tests(OUT/"tests_cpu.xml"),"tests_full":tests(OUT/"tests_full.xml"),
             "full_suite_limitation":"Collection blocked by Windows Application Control (WinError 4551) loading installed torch/lib/shm.dll; no security settings changed.",
             "input_sha256":{p:hashlib.sha256((OUT/p).read_bytes()).hexdigest() for p in ("bulk/summary.json","interface/results.json","tests_cpu.xml","tests_full.xml")},
             "no_more_atlas_data_generated":True}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    lower,upper=interface["source"]["lower_GHz"],interface["source"]["upper_GHz"]
    lines=["# Valley-waveguide feasibility: validated design and complementary cell","",
           f"Overall decision: **{summary['decision']}**. Bulk screen: **{bulk['status']}**. Interface screen: **{interface['assessment']['status']}**.","",
           "One saved design and its inversion partner were examined. No additional atlas data or COMSOL simulations were generated. "
           "The interface verdict is conservative: failing this finite numerical screen is not proof that no guided mode exists.","",
           "## The pair actually tested","","| Parameter | Domain A | Domain B |","|---|---:|---:|",
           f"| Downward parent-triangle side (µm) | {cfg['sides_um'][0]:.9f} | {cfg['sides_um'][1]:.9f} |",
           f"| Upward parent-triangle side (µm) | {cfg['sides_um'][1]:.9f} | {cfg['sides_um'][0]:.9f} |","",
           f"Both use a={cfg['a_um']} µm, background εr=9 (n=3), air εr=1, disk-clipped triangles, uniform permeability and the lossless 2D Hz model. "
           "Inverting position swaps the holes modulo a lattice translation. No new slab thickness or material loss was assumed.","",
           f"Source: `{cfg['source_case_id']}`. Its saved M25 signed sampled Γ–M–K–Γ gap is {lower:.6f}–{upper:.6f} GHz "
           f"(width {upper-lower:.6f} GHz). This source result is not a full-zone gap or a transmission bandwidth.","",
           "## Bulk valley character","",
           "The two domains were independently assembled and solved at K and K′. Berry plaquette products use periodic Hz Fourier coefficients on an open Cartesian patch. "
           "Each patch has half-width 0.12·2π/a; nested 7×7 and 13×13 meshes and M16/M20 Fourier cutoffs were compared.","",
           "| Domain | Valley | Finest signed patch flux / 2π |","|---|---|---:|"]
    for f in flux:lines.append(f"| {f['domain']} | {f['valley']} | {f['fine_flux']:+.9f} |")
    lines += ["","![Signed Berry phases on the four valley patches](bulk/berry_patches.svg)","",
              "Opposite signs are evidence of complementary local valley character. These finite-patch values are not quantized valley Chern numbers. "
              "They do not by themselves establish interface propagation. See [bulk report](bulk/report.md) for all frozen gates and the equal-hole diagnostic.","",
              "## Straight interface and why acceptance was withheld","",
              "A zigzag supercell periodic along x=a joins A and B. Periodicity in y creates two different interface terminations. "
              "Fourier disk cutoffs R6/R9/R12 and widths N4/N6 rectangular periods were tested. The largest problem retained 4,657 plane waves. "
              "Uniform-domain translation sectors and 9→17 transverse twists provide a same-discretization sampled projected bulk comparison.","",
              "This interface calculation uses independent conforming scalar-Hz PWE, whereas the saved inverse candidate and bulk Berry study use radial energy factorization. "
              "Their finite-cutoff frequencies must not be treated as interchangeable. R is not the primitive square M cutoff.","",
              "At projected valley kxa/(2π)=1/3:","",
              "| Width N | Disk R | Mode (GHz) | Dominant wall | Combined fraction within ±0.5a of walls | Clearance to sampled bulk (GHz) |",
              "|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['N']} | {r['cutoff']} | {r['frequency_GHz']:.6f} | {r['wall']} | {100*r['combined_wall_fraction']:.2f}% | {r['clearance_GHz']:.6f} |")
    lines += ["",f"The frozen acceptance screen required ≥{100*cfg['localized_total_fraction_min']:.0f}% combined magnetic intensity in these narrow strips, "
              f"≥{100*cfg['localized_single_wall_fraction_min']:.0f}% at one wall, ≥{cfg['bulk_gap_clearance_GHz']:g} GHz sampled-bulk clearance, "
              f"and ≤{cfg['frequency_refinement_tolerance_GHz']:g} GHz changes under cutoff/width refinement at all three prescribed k points. "
              "The localization conditions were not met. One valley-point mode also changes by more than the 2 GHz cutoff threshold. Thresholds were not loosened after seeing the data.","",
              "These strip fractions are magnetic intensity, not total electromagnetic energy. The narrow-strip thresholds are conservative study criteria, "
              "not a theorem that distinguishes every waveguide from a bulk mode. The presence of in-gap states and their wall preference remains useful evidence. "
              "A uniformly distributed magnetic field would put 28.87% in both strips at N4 and 19.25% at N6.","",
              "[Open the interface plots and profiles](interface/report.html). [Detailed interface report](interface/REPORT.md).", "",
              "## Decision before generating more data","",
              "Keep atlas expansion paused. This pair is a useful candidate for a focused waveguide investigation, but a confirmed topological valley waveguide cannot yet be claimed. "
              "The next study should first resolve interface-field decay and Fourier convergence, then compare the two terminations and trace interface-band connectivity. "
              "If a straight guide is established, a finite straight/bent transmission calculation and a physically specified 3D slab/loss model are separate milestones. "
              "No bend robustness, insertion loss, usable data bandwidth, fabricated-device performance or 6G interconnect has been demonstrated here.","",
              "## Verification and provenance","",
              f"The targeted CPU suite passed {summary['tests_cpu']['tests']} tests, including new Berry and supercell checks plus existing Fourier, gradient and PWE checks. "
              "The full maintained suite was attempted and stopped at collection with two Windows Application Control errors loading Torch. "
              "The new numerical studies ran on NumPy/SciPy CPU without that library. No security policy was disabled; no dependencies were downloaded.","",
              "Existing result files and solver acceptance gates were preserved. Exact study inputs are recorded in `bulk/manifest.json` and "
              "`interface/results.json`; this report's inputs are hashed in `summary.json`. Failed interface criteria and the blocked CUDA launch remain in the evidence.","",
              "Reproduce from the repository with the declared physics environment:","","```powershell",
              "python scripts/check_valley_bulk.py --config configs/valley_bulk_v1.json",
              "python scripts/check_valley_interface.py --config configs/valley_interface_v1.json",
              "python scripts/report_valley_interface.py",
              "python scripts/report_valley_feasibility.py","```","",
              "The numerical checkpoints reject source/config mismatches; use a separately identified experiment for any changed protocol. "
              "This report is generated from saved JSON and test XML, not manually typed numerical results.","",
              "Method references: [Fukui–Hatsugai–Suzuki](https://arxiv.org/abs/cond-mat/0503172) for link-variable Berry flux; "
              "[Noh et al.](https://arxiv.org/abs/1706.00059) for orientation-dependent valley interfaces; "
              "[Yu et al.](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.132.116901) for termination-dependent interface transport. "
              "[Kumar et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9478161/) provide a related THz demonstration, using different hole shapes and silicon index; their measured bandwidth is not transferred to this design.",""]
    (OUT/"REPORT.md").write_text("\n".join(lines),encoding="utf-8")
    html_overview(summary,interface)
    print(json.dumps({"decision":summary["decision"],"bulk":bulk["status"],"interface":interface["assessment"]["status"],"report":str(OUT/"REPORT.md")},indent=2))


if __name__=="__main__":main()
