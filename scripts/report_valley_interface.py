"""Render the saved valley-interface screen using only Python's standard library.

This script performs no physics and does not change acceptance decisions. SVG,
HTML and Markdown are generated from the saved interface JSON, including failed
or incomplete runs. Run after the checkpoint writer has finished an update.
"""
from __future__ import annotations

import argparse
import base64
from html import escape
import json
import math
from pathlib import Path
import struct
import zlib


ROOT = Path(__file__).resolve().parents[1]
INK = "#172b42"
MUTED = "#52677d"
GRID = "#dce5eb"
WALLS = ("#b45309", "#007b83")


def number(value, digits=3):
    try:
        return f"{float(value):.{digits}f}" if math.isfinite(float(value)) else "not finite"
    except (TypeError, ValueError):
        return "not recorded"


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def text(x, y, value, size=14, fill=INK, anchor="start", weight="normal"):
    return (f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(str(value))}</text>')


def line(x1, y1, x2, y2, color=GRID, width=1, dash=None):
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{color}" stroke-width="{width}"{extra}/>')


def poly(points, color, width=1.8, fill="none"):
    coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return f'<polyline points="{coords}" fill="{fill}" stroke="{color}" stroke-width="{width}"/>'


def svg(width, height, title, parts):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img"><title>{escape(title)}</title>'
            '<style>text{font-family:Arial,Helvetica,sans-serif}</style>'
            f'<rect width="{width}" height="{height}" fill="#ffffff"/>' + "".join(parts) + '</svg>')


def candidate_indices(row):
    return {i for i in row.get("candidates", []) if isinstance(i, int)}


def dispersion(data):
    runs = data.get("runs", [])
    panel_rows = max(1, math.ceil(len(runs) / 2))
    width, height = 1160, 150 + panel_rows * 385
    parts = [text(28, 35, "Straight-interface dispersion: numerical feasibility screen", 23, weight="bold"),
             text(28, 61, "Shaded region: sampled projected bulk gap in the same conforming PWE basis.", 14, MUTED),
             text(28, 83, "Dots are sampled eigenmodes; no continuous interface branch is inferred by joining them.", 14, MUTED)]
    parts += [text(28, 113, "● All modes", 13, MUTED), text(155, 113, "● Wall 0 candidates", 13, WALLS[0]),
              text(335, 113, "● Wall 1 candidates", 13, WALLS[1]),
              text(525, 113, "Gap-edge lines interpolate sampled bulk limits for display only.", 13, MUTED)]
    if not runs:
        parts.append(text(28, 190, "No saved interface runs are available yet.", 17))
        return svg(width, height, "No interface dispersion available", parts)
    xs = [r["kx_fraction"] for run in runs for r in run.get("rows", []) if finite(r.get("kx_fraction"))]
    xmin, xmax = (min(xs) - .015, max(xs) + .015) if xs else (.18, .47)
    if xmax - xmin < .05:
        xmin, xmax = xmin - .03, xmax + .03
    frequencies = list(data.get("config", {}).get("frequency_window_GHz", [295., 355.]))
    for run in runs:
        for row in run.get("rows", []):
            frequencies += [f for f in row.get("frequencies_GHz", []) if finite(f)]
            frequencies += [f for key in ("lower_GHz", "upper_GHz")
                            if finite(f := row.get("projected_bulk", {}).get(key))]
    ymin = math.floor(min(frequencies) / 5) * 5
    ymax = math.ceil(max(frequencies) / 5) * 5
    ymax = max(ymax, ymin + 10)
    for index, run in enumerate(runs):
        left = 76 + (index % 2) * 575
        top = 174 + (index // 2) * 385
        pw, ph = 475, 268
        xx = lambda x: left + pw * (x - xmin) / (xmax - xmin)
        yy = lambda y: top + ph * (ymax - y) / (ymax - ymin)
        label = f"N={run.get('N')}, reciprocal cutoff R={run.get('cutoff')} · {run.get('nplanes', '?')} plane waves"
        parts.append(text(left, top - 19, label, 15, weight="bold"))
        for j in range(6):
            value = ymin + j * (ymax - ymin) / 5
            parts += [line(left, yy(value), left + pw, yy(value)), text(left - 10, yy(value) + 4, number(value, 0), 12, MUTED, "end")]
        rows = sorted(run.get("rows", []), key=lambda r: r["kx_fraction"])
        good = [r for r in rows if all(finite(r.get("projected_bulk", {}).get(k)) for k in ("lower_GHz", "upper_GHz"))]
        for a, b in zip(good, good[1:]):
            ga, gb = a["projected_bulk"], b["projected_bulk"]
            if ga["upper_GHz"] > ga["lower_GHz"] and gb["upper_GHz"] > gb["lower_GHz"]:
                coords = [(xx(a["kx_fraction"]), yy(ga["lower_GHz"])), (xx(a["kx_fraction"]), yy(ga["upper_GHz"])),
                          (xx(b["kx_fraction"]), yy(gb["upper_GHz"])), (xx(b["kx_fraction"]), yy(gb["lower_GHz"]))]
                parts.append(poly(coords + coords[:1], "none", 0, "#e2f2ee"))
        for key in ("lower_GHz", "upper_GHz"):
            parts.append(poly([(xx(r["kx_fraction"]), yy(r["projected_bulk"][key])) for r in good], "#43887b", 1.5))
        for row in rows:
            k = row["kx_fraction"]
            candidates = candidate_indices(row)
            for mi, mode in enumerate(row.get("modes", [])):
                freq = mode["frequency_GHz"]
                selected = mi in candidates
                wall = int(mode.get("wall1_magnetic_fraction", 0) > mode.get("wall0_magnetic_fraction", 0))
                color = WALLS[wall] if selected else "#8e9cac"
                radius = 4.7 if selected else 2.6
                tip = f"k={k:.5f}, f={freq:.5f} GHz; combined wall fraction={mode.get('combined_wall_fraction', 0):.4f}"
                parts.append(f'<circle cx="{xx(k):.2f}" cy="{yy(freq):.2f}" r="{radius}" fill="{color}"><title>{escape(tip)}</title></circle>')
        ticks = sorted(set([round(xmin + .015, 2), .25, .30, 1/3, .40, .45]))
        for k in ticks:
            if xmin <= k <= xmax:
                parts += [line(xx(k), top + ph, xx(k), top + ph + 5, MUTED),
                          text(xx(k), top + ph + 22, "1/3" if abs(k-1/3) < 1e-8 else number(k, 2), 12, MUTED, "middle")]
        parts += [line(left, top, left, top + ph, INK), line(left, top + ph, left + pw, top + ph, INK),
                  text(left + pw/2, top + ph + 47, "Longitudinal Bloch wavevector kx a / (2π)", 13, anchor="middle"),
                  f'<text transform="translate({left-48},{top+ph/2}) rotate(-90)" font-size="13" text-anchor="middle" fill="{INK}">Frequency (GHz)</text>']
    return svg(width, height, "Sampled projected bulk gap and interface eigenmodes", parts)


def selected_profiles(data):
    runs = data.get("runs", [])
    if not runs:
        return []
    run = runs[-1]
    answer = []
    rows = run.get("rows", [])
    if rows:
        valley_row = min(rows, key=lambda row: abs(row["kx_fraction"]-1/3))
        gap = valley_row.get("projected_bulk", {})
        lower, upper = gap.get("lower_GHz"), gap.get("upper_GHz")
        if finite(lower) and finite(upper):
            for index, mode in enumerate(valley_row.get("modes", [])):
                if lower < mode["frequency_GHz"] < upper:
                    answer.append((run, valley_row, mode, index in candidate_indices(valley_row)))
    if answer:
        return answer[:4]
    for row in run.get("rows", []):
        modes = row.get("modes", [])
        candidates = [i for i in candidate_indices(row) if 0 <= i < len(modes)]
        available = candidates or list(range(len(modes)))
        if available:
            chosen = max(available, key=lambda i: modes[i].get("combined_wall_fraction", 0))
            answer.append((run, row, modes[chosen], bool(candidates)))
    return answer[:4]


def profiles(data):
    chosen = selected_profiles(data)
    parts = [text(28, 34, "Magnetic-intensity localization across the supercell", 23, weight="bold"),
             text(28, 60, "Saved modes inside the projected gap near k=1/3 in the last run; diagnostic modes are not accepted candidates.", 13, MUTED)]
    height = 110 + max(1, len(chosen)) * 230
    if not chosen:
        parts.append(text(28, 120, "No saved mode profiles are available.", 16))
    halfwidth = data.get("config", {}).get("wall_halfwidth_a", .5)
    for index, (run, row, mode, selected) in enumerate(chosen):
        left, top, pw, ph = 85, 111 + index * 230, 950, 138
        ys = mode.get("y_over_a", [])
        probabilities = mode.get("magnetic_probability_per_bin", [])
        if len(ys) < 2 or len(ys) != len(probabilities):
            parts.append(text(left, top, "Profile arrays missing or incompatible.", 15))
            continue
        total_height = run["N"] * math.sqrt(3)
        dy = ys[1] - ys[0]
        density = [p / dy for p in probabilities]
        maximum = max(density) * 1.08 or 1
        xx = lambda y: left + pw*y/total_height
        yy = lambda p: top + ph*(1-p/maximum)
        badge = "candidate" if selected else "diagnostic only: fixed candidate gate not met"
        label = (f"N={run['N']}, R={run['cutoff']} · k={row['kx_fraction']:.4f} · {mode['frequency_GHz']:.3f} GHz · {badge}")
        parts.append(text(left, top - 13, label, 14, weight="bold"))
        intervals = [(0,halfwidth,0),(total_height-halfwidth,total_height,0),
                     (total_height/2-halfwidth,total_height/2+halfwidth,1)]
        for lo, hi, wall in intervals:
            parts.append(f'<rect x="{xx(lo):.2f}" y="{top}" width="{xx(hi)-xx(lo):.2f}" height="{ph}" fill="{WALLS[wall]}" opacity="0.10"/>')
        for j in range(4):
            value = maximum*j/3
            parts += [line(left, yy(value), left+pw, yy(value)), text(left-9, yy(value)+4, number(value, 2), 11, MUTED, "end")]
        parts.append(poly([(xx(y+dy/2), yy(p)) for y,p in zip(ys,density)], INK, 1.8))
        for j in range(7):
            val = total_height*j/6
            parts.append(text(xx(val), top+ph+19, number(val, 2), 11, MUTED, "middle"))
        parts += [text(left+pw/2, top+ph+40, "Transverse coordinate y / a", 12, anchor="middle"),
                  text(left, top+ph+63, f"Wall 0: {mode.get('wall0_magnetic_fraction', 0):.1%}   Wall 1: {mode.get('wall1_magnetic_fraction', 0):.1%}   Combined: {mode.get('combined_wall_fraction', 0):.1%}", 12, MUTED),
                  f'<text transform="translate(28,{top+ph/2}) rotate(-90)" font-size="12" text-anchor="middle" fill="{INK}">Probability density per a</text>']
    return svg(1120, height, "Transverse normalized magnetic intensity", parts)


def palette(value):
    stops = [(0., (20, 35, 74)), (.25, (31, 90, 129)), (.5, (20, 147, 145)),
             (.75, (112, 199, 130)), (1., (252, 232, 101))]
    v = max(0., min(1., value))
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if v <= b:
            t = (v-a)/(b-a)
            return tuple(round(x+t*(y-x)) for x,y in zip(ca,cb))
    return stops[-1][1]


def png_data(rows):
    height, width = len(rows), len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("Nonrectangular field image")
    pixels = b"".join(b"\x00" + bytes(c for value in row for c in palette(float(value))) for row in rows)
    def chunk(kind, payload):
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind+payload) & 0xffffffff)
    content = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width,height,8,2,0,0,0))
    content += chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(content).decode("ascii")


def field_figure(field, config):
    rows = field["relative_Hz_intensity"]
    height_a = field["N"] * math.sqrt(3)
    ph, top, left = 550, 118, 170
    pw = ph/height_a
    parts = [text(28, 35, "Example interface mode: magnetic intensity", 23, weight="bold"),
             text(28, 62, f"N={field['N']}, R={field['cutoff']} · k={field['kx_fraction']:.5f} · f={field['frequency_GHz']:.4f} GHz", 15, MUTED),
             text(28, 86, "One periodic cell along x; geometric aspect ratio preserved. This field image alone is not a topology test.", 13, MUTED)]
    # Saved rows increase with physical y; the display increases y upwards.
    parts.append(f'<image x="{left}" y="{top}" width="{pw:.3f}" height="{ph}" preserveAspectRatio="none" href="{png_data(list(reversed(rows)))}"/>')
    for j in range(7):
        ya = height_a*j/6
        y = top+ph*(1-ya/height_a)
        parts += [line(left-5,y,left,y,INK), text(left-12,y+4,number(ya,2),12,MUTED,"end")]
    for x in (0.,.5,1.):
        parts.append(text(left+pw*x,top+ph+23,number(x,1),12,MUTED,"middle"))
    for ya,wall in ((0.,0),(height_a/2,1),(height_a,0)):
        y = top+ph*(1-ya/height_a)
        parts += [line(left-7,y,left+pw+7,y,WALLS[wall],2,"4 3"),
                  text(left+pw+15,y+4,f"Wall {wall}",13,WALLS[wall])]
    parts += [text(left+pw/2,top+ph+48,"x / a",13,anchor="middle"),
              f'<text transform="translate(74,{top+ph/2}) rotate(-90)" font-size="14" text-anchor="middle" fill="{INK}">y / a</text>']
    legend_x, legend_y, legend_h = 420, 180, 240
    for j in range(120):
        color = "#" + "".join(f"{c:02x}" for c in palette(1-j/119))
        parts.append(f'<rect x="{legend_x}" y="{legend_y+j*2}" width="25" height="2.1" fill="{color}"/>')
    parts.append(text(legend_x-8,legend_y-19,"|Hz|² / max |Hz|²",15))
    for value in (0.,.25,.5,.75,1.):
        parts.append(text(legend_x+36,legend_y+legend_h*(1-value)+4,number(value,2),12,MUTED))
    parts += [text(420,478,"Colour shows normalized magnetic intensity.",13,MUTED),
              text(420,504,"Profiles integrate over the periodic x direction.",13,MUTED),
              text(420,530,f"Wall-fraction half-width: {config.get('wall_halfwidth_a', .5):g} a.",13,MUTED),
              text(420,556,"Two walls arise from transverse periodicity.",13,MUTED)]
    return svg(850,750,"Example normalized Hz intensity with physical aspect ratio",parts)


def geometry_figure(config):
    a = float(config.get("a_um",242.5))
    sides = config.get("sides_um",[166.38796184016422,97.11969872980856])
    parts = [text(28,34,"Unit-cell pair used in the interface experiment",23,weight="bold"),
             text(28,60,"Air holes are disk-clipped equilateral triangles; complementary domain B swaps the two side lengths.",13,MUTED)]
    scale, bottom = 230/a, 325
    for index,pair in enumerate((sides,list(reversed(sides)))):
        left = 55+index*490
        point = lambda x,y:(left+x*scale,bottom-y*scale)
        corners = [point(0,0),point(a,0),point(1.5*a,math.sqrt(3)*a/2),point(.5*a,math.sqrt(3)*a/2)]
        coords = " ".join(f"{x:.3f},{y:.3f}" for x,y in corners)
        cid=f"unit_{index}"
        parts += [f'<defs><clipPath id="{cid}"><polygon points="{coords}"/></clipPath></defs>',
                  f'<polygon points="{coords}" fill="#46657a" stroke="{INK}" stroke-width="2"/>']
        for hi,(cx,cy,side,up) in enumerate(((a,a/math.sqrt(3),pair[0],False),(a/2,a/(2*math.sqrt(3)),pair[1],True))):
            sign=1 if up else -1
            vertices=[(cx,cy+sign*side/math.sqrt(3)),(cx-side/2,cy-sign*side/(2*math.sqrt(3))),
                      (cx+side/2,cy-sign*side/(2*math.sqrt(3)))]
            pts=" ".join(f"{x:.3f},{y:.3f}" for x,y in (point(x,y) for x,y in vertices))
            hid=f"hole_{index}_{hi}"
            x,y=point(cx,cy)
            parts += [f'<defs><clipPath id="{hid}"><polygon points="{pts}"/></clipPath></defs>',
                      f'<g clip-path="url(#{cid})"><circle cx="{x:.3f}" cy="{y:.3f}" r="{side*scale/(1.5*math.sqrt(3)):.3f}" fill="white" clip-path="url(#{hid})"/></g>']
        parts += [text(left,103,f"Domain {'AB'[index]}",18,weight="bold"),
                  text(left,356,f"Downward hole: {pair[0]:.4f} µm",14),
                  text(left,380,f"Upward hole: {pair[1]:.4f} µm",14)]
    parts += [text(28,425,f"a = {a:g} µm · background εr = {config.get('eps_background',9):g} · air εr = {config.get('eps_hole',1):g}",15),
              text(28,453,"Scalar Hz / in-plane electric field · ideal lossless, nondispersive 2D model · radius = L / (1.5√3)",13,MUTED)]
    return svg(1000,480,"Clipped-triangle unit cells and complementary geometry",parts)


def compact_controls(value):
    """Keep recorded scalar checks and small spectra; arrays remain in raw JSON."""
    if isinstance(value, dict):
        answer={}
        for key,item in value.items():
            if key in ("y_over_a","magnetic_probability_per_bin","relative_Hz_intensity","samples"):
                continue
            if key == "candidates":
                answer["candidate_count"]=len(item)
            else:
                answer[key]=compact_controls(item)
        return answer
    if isinstance(value,list):
        if len(value)>20:
            return {"saved_item_count":len(value),"full_array":"See results.json"}
        return [compact_controls(item) for item in value]
    return value


def markdown(data, source_path, field_present):
    config=data.get("config",{})
    assessment=data.get("assessment",{})
    source=data.get("source",{})
    status=assessment.get("status",data.get("status","not recorded"))
    lines=["# Straight valley-interface feasibility screen","",f"Recorded assessment: **{status}**.","",
           str(assessment.get("reason","No assessment reason has been saved yet.")),"",
           f"Run status: `{data.get('status','not recorded')}`. Recorded elapsed time: {number(data.get('elapsed_seconds',0)/60,2)} minutes.","",
           "This report is generated from saved numerical JSON. It does not perform physics or change the preregistered acceptance decisions.","",
           "## Geometry and method","",f"Source geometry: `{source.get('case_id',config.get('source_case_id','not recorded'))}`. "
           f"L1 = {number(config.get('sides_um',[None,None])[0],8)} µm; L2 = {number(config.get('sides_um',[None,None])[1],8)} µm; "
           f"a = {number(config.get('a_um'),3)} µm; background εr = {number(config.get('eps_background'),1)}, air εr = {number(config.get('eps_hole'),1)}.","",
           "The holes are disk-clipped equilateral triangles. Domain B exchanges the two hole sizes. The rectangular supercell has longitudinal period a and transverse period N√3a. Transverse periodicity creates two inequivalent walls, with large–large and small–small hole terminations.","",
           "The new calculation uses the conforming scalar-Hz Fourier–Galerkin operator with analytic boundary-integral material coefficients and a fixed physical reciprocal disk. It is independent of the frozen radial/interface-energy M20/M25 inverse evaluator. Its cutoff R is not the same accuracy level as an old solver cutoff M.","",
           "![Unit cells](interface_geometry.svg)","","## Sampled dispersion and projected bulk reference","",
           "At each longitudinal wavevector, the bulk reference uses the same uniform-supercell Fourier basis. Its transverse symmetry sectors and sampled Bloch twists provide projected first- and second-band limits. The shaded gap is a sampled projected gap, not a full-zone or continuum certificate. Connecting bulk-edge samples is only a display interpolation; eigenmode dots are not connected into an assumed branch.","",
           "![Dispersion](interface_dispersion.svg)","",
           "|N|R|Plane waves|kx a/(2π)|Bulk lower GHz|Bulk upper GHz|Signed projected gap GHz|Twist refinement shift GHz|Candidate modes|",
           "|---|---|---|---|---|---|---|---|---|"]
    for run in data.get("runs",[]):
        for row in run.get("rows",[]):
            bulk=row.get("projected_bulk",{})
            lines.append(f"|{run.get('N')}|{run.get('cutoff')}|{run.get('nplanes')}|{number(row.get('kx_fraction'),5)}|{number(bulk.get('lower_GHz'))}|{number(bulk.get('upper_GHz'))}|{number(bulk.get('signed_gap_GHz'))}|{number(row.get('projected_bulk_refinement_shift_GHz'),5)}|{len(row.get('candidates',[]))}|")
    lines += ["", "## Raw modes inside the sampled projected gap", "",
              "These frequencies lie between the sampled bulk edges. They are retained as evidence even when their localization or refinement checks fail; existence inside this sampled gap is not acceptance as a waveguide mode.", "",
              f"Fixed candidate thresholds: combined wall fraction ≥ {config.get('localized_total_fraction_min',.65):.2f}, at least one wall fraction ≥ {config.get('localized_single_wall_fraction_min',.50):.2f}, and bulk-edge clearance ≥ {config.get('bulk_gap_clearance_GHz',2):g} GHz. "
              f"Refinement additionally requires frequency shifts ≤ {config.get('frequency_refinement_tolerance_GHz',2):g} GHz and persistence at {config.get('minimum_refined_k_points',3)} prescribed k points. These thresholds were not changed after seeing the result.", "",
              "The localization fraction threshold is a conservative criterion chosen for this study. It is not a necessary mathematical condition for a guided mode, so missing it is not proof that the geometry cannot guide.", "",
              "|N|R|kx a/(2π)|Frequency GHz|Wall 0 fraction|Wall 1 fraction|Combined fraction|Edge clearance GHz|Saved candidate|", "|---|---|---|---|---|---|---|---|---|"]
    for run in data.get("runs",[]):
        for row in run.get("rows",[]):
            bulk=row.get("projected_bulk",{})
            lower,upper=bulk.get("lower_GHz"),bulk.get("upper_GHz")
            if not finite(lower) or not finite(upper):
                continue
            for index,mode in enumerate(row.get("modes",[])):
                f=mode["frequency_GHz"]
                if lower < f < upper:
                    values=[str(run.get("N")),str(run.get("cutoff")),number(row["kx_fraction"],5),number(f,6),
                            number(mode.get("wall0_magnetic_fraction"),4),number(mode.get("wall1_magnetic_fraction"),4),
                            number(mode.get("combined_wall_fraction"),4),number(min(f-lower,upper-f),4),str(index in candidate_indices(row))]
                    lines.append("|"+"|".join(values)+"|")
    lines += ["","## Recorded matching and refinement","",
              "The table reproduces the runner's saved matches. Persistence at isolated sampled points is weaker evidence than tracking a connected dispersive branch; nearest-frequency matching can be ambiguous at crossings.","",
              "|kx a/(2π)|Wall|Coarse GHz|Fine GHz|Wider GHz|Cutoff shift GHz|Width shift GHz|Saved wall fraction|Bulk clearance GHz|",
              "|---|---|---|---|---|---|---|---|---|"]
    matches=assessment.get("matched_branches",[])
    for match in matches:
        lines.append("|"+"|".join([number(match.get("kx_fraction"),5),str(match.get("wall","?"))]+[number(match.get(k)) for k in
            ("coarse_frequency_GHz","fine_frequency_GHz","wide_frequency_GHz","cutoff_shift_GHz","width_shift_GHz","wall_fraction","clearance_GHz")])+"|")
    if not matches:
        lines += ["","No matched branches are recorded. This is not evidence that an interface mode is physically impossible."]
    lines += ["","## Field localization","",
              f"The magnetic fractions integrate |Hz|² over strips of half-width {config.get('wall_halfwidth_a',.5):g}a around each wall. They measure magnetic intensity, not transmission. "
              "A spatially uniform field has a combined strip fraction 4w/(N√3), where w is the half-width in units of a. A periodic bulk field need not equal this geometric baseline; the uniform-domain control is the stronger comparison. Nearly degenerate opposite-wall modes may mix.","",
              "![Transverse profiles](interface_profiles.svg)",""]
    if field_present:
        lines += ["![Example field](interface_field.svg)",""]
    lines += ["## Preregistered configuration and numerical controls","",
              "All thresholds below are copied from the saved configuration. They are screening thresholds and do not replace the frozen inverse-design tolerances. Numerical controls below retain scalar diagnostics, spectra and mode fractions; complete arrays remain in [results.json](results.json).","","```json",json.dumps(config,indent=2,ensure_ascii=False),"```",""]
    for run in data.get("runs",[]):
        lines += [f"### N={run.get('N')}, R={run.get('cutoff')} controls","","```json",json.dumps(compact_controls(run.get("controls",{})),indent=2,ensure_ascii=False),"```",""]
    lines += ["## Limits of interpretation","",
              "- Straight-interface localization and frequency persistence support guidance in this ideal 2D model. They do not by themselves establish valley topology or protected transport.",
              "- Bulk Berry-curvature or finite-patch valley-flux results must be assessed separately, with their own cutoff, patch and band-isolation checks. A finite-patch flux need not be an integer or exactly ±1/2.",
              "- A positive result does not certify bend/disorder transmission, 3D slab confinement, radiation or material loss, fabrication tolerance, coupling efficiency, or communications performance.",
              "- Consecutive cutoffs and finite widths are numerical checks, not a continuum error bound. Absolute frequencies from this formulation must not be substituted for the archived M25 frequencies.","",
              "Interface orientation and termination can materially change valley-edge dispersion: see [Noh et al., PRL 2018](https://arxiv.org/abs/1706.00059) and [Yu et al., PRL 2024](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.132.116901).", "",
              "## Archived source context and provenance","",
              f"Archived source sampled-path band edges: {number(source.get('lower_GHz'))}–{number(source.get('upper_GHz'))} GHz; signed gap {number(source.get('gap_GHz'))} GHz. "
              "These historical values identify the selected design and are not the acceptance window for this interface calculation.","",
              f"Source checkpoint: `{source.get('checkpoint','not recorded')}`. SHA-256: `{source.get('sha256','not recorded')}`.","",
              f"Report input: `{source_path}`. [Raw interface results](results.json).",""]
    return "\n".join(lines)


def html_report(data, images):
    config=data.get("config",{})
    assessment=data.get("assessment",{})
    status=assessment.get("status",data.get("status","not recorded"))
    reason=assessment.get("reason","No assessment reason has been saved yet.")
    runs=data.get("runs",[])
    rows=sum(len(r.get("rows",[])) for r in runs)
    cards=[("Recorded assessment",status),("Saved runs / k samples",f"{len(runs)} / {rows}"),
           ("Matched records",str(len(assessment.get("matched_branches",[])))),("Recorded elapsed",f"{number(data.get('elapsed_seconds',0)/60,1)} min")]
    cards_html="".join(f'<div class="metric"><span>{escape(a)}</span><strong>{escape(str(b))}</strong></div>' for a,b in cards)
    figures="".join(f'<section><h2>{escape(title)}</h2>{content}</section>' for title,content in images)
    raw_rows=[]
    for run in runs:
        saved=run.get("rows",[])
        if not saved:
            continue
        row=min(saved,key=lambda r:abs(r["kx_fraction"]-1/3))
        gap=row.get("projected_bulk",{})
        lo,hi=gap.get("lower_GHz"),gap.get("upper_GHz")
        if not finite(lo) or not finite(hi):
            continue
        for mi,mode in enumerate(row.get("modes",[])):
            freq=mode["frequency_GHz"]
            if lo < freq < hi:
                vals=[f"{run['N']} / {run['cutoff']}",number(row["kx_fraction"],5),number(freq,4),
                      number(mode.get("wall0_magnetic_fraction"),4),number(mode.get("wall1_magnetic_fraction"),4),
                      number(mode.get("combined_wall_fraction"),4),number(min(freq-lo,hi-freq),3),
                      "Yes" if mi in candidate_indices(row) else "No"]
                raw_rows.append("<tr>"+"".join(f"<td>{escape(v)}</td>" for v in vals)+"</tr>")
    evidence=("<section><h2>Raw in-gap modes near the projected valley</h2><p>These saved modes lie inside the sampled projected bulk gap. "
              "An in-gap frequency alone does not meet the interface acceptance test.</p>"
              f"<p>Frozen localization thresholds: combined fraction ≥ {config.get('localized_total_fraction_min',.65):.2f} "
              f"and at least one wall ≥ {config.get('localized_single_wall_fraction_min',.5):.2f}. "
              f"Required bulk clearance ≥ {config.get('bulk_gap_clearance_GHz',2):g} GHz; frequency refinement shift ≤ "
              f"{config.get('frequency_refinement_tolerance_GHz',2):g} GHz. No thresholds were relaxed. "
              "The localization threshold is a conservative study criterion, not a necessary mathematical condition for guidance; failing it does not prove that the geometry cannot guide.</p>"
              "<div style=\"overflow:auto\"><table><thead><tr><th>N / R</th><th>k</th><th>GHz</th><th>Wall 0</th><th>Wall 1</th><th>Combined</th><th>Clearance GHz</th><th>Candidate</th></tr></thead><tbody>"
              +"".join(raw_rows)+"</tbody></table></div></section>")
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Valley-interface feasibility report</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#eef3f6;color:{INK};font:16px/1.65 system-ui,Arial,sans-serif}}main{{max-width:1220px;margin:0 auto;padding:40px 28px 60px}}header{{padding:30px;background:#17364a;color:white;border-radius:18px}}.eyebrow{{font-size:12px;letter-spacing:.16em;text-transform:uppercase;color:#98e0d6}}h1{{font-size:32px;line-height:1.2;margin:10px 0 16px}}h2{{font-size:20px;margin:0 0 16px}}p{{max-width:1040px}}.metrics{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:22px 0}}.metric{{background:white;border:1px solid #dbe5eb;border-radius:12px;padding:16px;overflow-wrap:anywhere}}.metric span{{display:block;font-size:12px;color:{MUTED}}}.metric strong{{font-size:19px;line-height:1.35;display:block;margin-top:8px}}section{{background:white;padding:25px;border:1px solid #dbe5eb;border-radius:14px;margin:20px 0}}svg{{width:100%;height:auto;display:block}}.note{{border-left:4px solid #168a85;background:#e5f3ef;padding:15px 20px;border-radius:4px}}a{{color:#006a80}}pre{{background:#f3f6f8;padding:18px;overflow:auto;font-size:12px;line-height:1.5}}summary{{cursor:pointer;font-weight:650}}table{{border-collapse:collapse;width:100%;font-size:13px;white-space:nowrap}}th,td{{text-align:right;padding:9px 11px;border-bottom:1px solid #e0e8ed}}th{{background:#f1f6f8}}footer{{font-size:13px;color:{MUTED}}}@media(max-width:760px){{main{{padding:16px}}header{{padding:22px}}h1{{font-size:26px}}.metrics{{grid-template-columns:repeat(2,1fr)}}section{{padding:12px}}}}
</style></head><body><main><header><div class="eyebrow">Pure PWE · independent 2D interface experiment</div><h1>Does the complementary pair guide an interface mode?</h1><p>{escape(str(reason))}</p></header><div class="metrics">{cards_html}</div>
<p class="note">This is a numerical feasibility screen in an ideal lossless 2D model. Candidate dots and localized fields are evaluated against the same-formulation projected bulk spectrum. The archived M25 gap is source context only.</p>
{figures}{evidence}<section><h2>What this result establishes</h2><p>The saved assessment reports whether its preregistered localization and refinement conditions were met. Sampled-point persistence is not a complete branch-tracking or continuum-convergence certificate. Berry contrast must be assessed separately; a field image alone does not establish topology.</p><p>Bend transmission, disorder response, 3D confinement, losses and interconnect performance remain outside this experiment.</p><p>Interface orientation and termination matter: <a href="https://arxiv.org/abs/1706.00059">Noh et al.</a>; <a href="https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.132.116901">Yu et al.</a></p></section>
<section><h2>Review the evidence</h2><p><a href="REPORT.md">Detailed numerical report</a> · <a href="results.json">Saved numerical JSON</a></p><details><summary>Frozen configuration</summary><pre>{escape(json.dumps(config,indent=2,ensure_ascii=False))}</pre></details><details><summary>Saved assessment</summary><pre>{escape(json.dumps(assessment,indent=2,ensure_ascii=False))}</pre></details></section><footer>Generated solely from saved JSON by scripts/report_valley_interface.py. No simulation, interpolation acceptance or threshold changes are performed by this report generator.</footer></main></body></html>'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=ROOT/"results/valley_waveguide_feasibility_v1/interface/results.json")
    parser.add_argument("--output-dir",type=Path,default=None)
    parser.add_argument("--field",type=Path,default=None)
    args=parser.parse_args()
    with args.input.open(encoding="utf-8-sig") as handle:
        data=json.load(handle)
    output=args.output_dir or args.input.parent
    output.mkdir(parents=True,exist_ok=True)
    config=data.get("config",{})
    figures=[("Geometry and materials","interface_geometry.svg",geometry_figure(config)),
             ("Same-basis bulk gap and sampled eigenmodes","interface_dispersion.svg",dispersion(data)),
             ("Transverse localization","interface_profiles.svg",profiles(data))]
    field_path=args.field or args.input.parent/"example_field.json"
    field_present=field_path.exists()
    if field_present:
        with field_path.open(encoding="utf-8-sig") as handle:
            field=json.load(handle)
        figures.append(("Example field intensity","interface_field.svg",field_figure(field,config)))
    for _,name,content in figures:
        (output/name).write_text(content,encoding="utf-8")
    (output/"REPORT.md").write_text(markdown(data,args.input,field_present),encoding="utf-8")
    (output/"report.html").write_text(html_report(data,[(title,content) for title,_,content in figures]),encoding="utf-8")
    print(json.dumps({"report":str(output/"report.html"),"markdown":str(output/"REPORT.md"),
                      "figures":[name for _,name,_ in figures],"assessment":data.get("assessment",{}).get("status",data.get("status"))},indent=2))


if __name__ == "__main__":
    main()
