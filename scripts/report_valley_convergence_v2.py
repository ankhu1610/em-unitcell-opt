"""Render saved v2 confinement/convergence evidence; never run new physics.

The earlier v1 result stays inconclusive. This report describes a separately
specified decay/width-convergence question, not a relaxed v1 strip-fraction gate.
Only Python's standard library and existing native SVG helpers are used.
"""
from __future__ import annotations

import argparse
from html import escape
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from report_valley_interface import geometry_figure, palette, png_data

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "results/valley_interface_convergence_v2"
INK = "#172e41"
MUTED = "#567080"
GRID = "#dce5eb"
COLORS = ["#ad4d18", "#007e87", "#6653a3", "#2574b0", "#8a6a20", "#7d4668"]


def number(value, digits=4):
    return f"{float(value):.{digits}f}" if finite(value) else "not recorded"


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def text(x, y, value, size=14, color=INK, anchor="start", weight="normal"):
    return (f'<text x="{x:.3f}" y="{y:.3f}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(str(value))}</text>')


def line(x1, y1, x2, y2, color=GRID, width=1, dash=None):
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1:.3f}" y1="{y1:.3f}" x2="{x2:.3f}" y2="{y2:.3f}" '
            f'stroke="{color}" stroke-width="{width}"{extra}/>')


def poly(points, color, width=1.8, fill="none", dash=None):
    coordinates = " ".join(f"{x:.3f},{y:.3f}" for x, y in points)
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline points="{coordinates}" fill="{fill}" stroke="{color}" stroke-width="{width}"{extra}/>'


def svg(width, height, title, parts):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img"><title>{escape(title)}</title>'
            '<style>text{font-family:Arial,Helvetica,sans-serif}</style>'
            f'<rect width="{width}" height="{height}" fill="white"/>' + "".join(parts) + '</svg>')


def chart(title, subtitle, series, xlabel, ylabel, *, log_y=False,
          xlim=None, ylim=None, threshold=None, threshold_label=None, note=""):
    """Draw supplied saved-data series; no fitting or scientific acceptance."""
    series = [{**s, "points": [(x, y) for x, y in s.get("points", [])
                               if finite(x) and finite(y) and (not log_y or y > 0)]} for s in series]
    points = [p for s in series for p in s["points"]]
    legend_rows = max(1, math.ceil(len(series)/3))
    width, height = 1100, 540 + 24*legend_rows
    parts = [text(26, 34, title, 23, weight="bold"), text(26, 60, subtitle, 13, MUTED)]
    if not points:
        parts.append(text(50, 130, "No completed saved data for this comparison.", 17))
        return svg(width, 210, title, parts)
    transform = (lambda v: math.log10(v)) if log_y else (lambda v: v)
    xmin, xmax = xlim or (min(x for x, _ in points), max(x for x, _ in points))
    ymin, ymax = ylim or (min(transform(y) for _, y in points), max(transform(y) for _, y in points))
    if ylim and log_y:
        ymin, ymax = map(transform, ylim)
    if threshold is not None and not ylim:
        ymin, ymax = min(ymin, transform(threshold)), max(ymax, transform(threshold))
    if not xlim:
        pad = max((xmax-xmin)*.06, .025 if abs(xmax) < 1 else .35)
        xmin -= pad; xmax += pad
    if not ylim:
        pad = max((ymax-ymin)*.08, .1 if log_y else .02)
        ymin -= pad; ymax += pad
    left, top, pw, ph = 91, 112, 950, 330
    xx = lambda x: left + (x-xmin)/(xmax-xmin)*pw
    yy = lambda y: top + (ymax-transform(y))/(ymax-ymin)*ph
    for i in range(6):
        xv=xmin+(xmax-xmin)*i/5
        yv=ymin+(ymax-ymin)*i/5
        displayed=10**yv if log_y else yv
        parts += [line(left, yy(displayed), left+pw, yy(displayed)),
                  text(left-12, yy(displayed)+4, f"{displayed:.3g}", 12, MUTED, "end"),
                  line(xx(xv), top+ph, xx(xv), top+ph+5, MUTED),
                  text(xx(xv), top+ph+23, f"{xv:.4g}", 12, MUTED, "middle")]
    parts += [line(left,top,left,top+ph,INK), line(left,top+ph,left+pw,top+ph,INK),
              text(left+pw/2,top+ph+48,xlabel,13,anchor="middle"),
              f'<text transform="translate(24,{top+ph/2}) rotate(-90)" font-size="13" fill="{INK}" text-anchor="middle">{escape(ylabel)}</text>']
    if threshold is not None:
        parts.append(line(left,yy(threshold),left+pw,yy(threshold),"#bc7a25",1.3,"5 4"))
        if threshold_label:
            parts.append(text(left+pw-5,yy(threshold)-7,threshold_label,12,"#926018","end"))
    for i,s in enumerate(series):
        color=s.get("color",COLORS[i%len(COLORS)])
        mapped=[(xx(x),yy(y)) for x,y in sorted(s["points"])]
        if s.get("connect",True):parts.append(poly(mapped,color,1.8,dash=s.get("dash")))
        for x,y in mapped:
            parts.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="3.2" fill="{color}"/>')
        lx=90+(i%3)*325;ly=514+(i//3)*24
        parts += [line(lx,ly-4,lx+24,ly-4,color,2,dash=s.get("dash")),
                  text(lx+32,ly,s.get("label",str(i)),12,MUTED)]
    if note:parts.append(text(28,height-14,note,12,MUTED))
    return svg(width,height,title,parts)


def md_table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |"] +
                     ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows])


def html_table(headers, rows):
    return ('<div class="table"><table><thead><tr>' +
            "".join(f"<th>{escape(str(h))}</th>" for h in headers) + '</tr></thead><tbody>' +
            "".join('<tr>'+"".join(f"<td>{escape(str(c))}</td>" for c in row)+'</tr>' for row in rows) +
            '</tbody></table></div>')


def valley_row(run):
    rows=run.get("rows",[])
    return next((row for row in rows if abs(row["kx_fraction"]-1/3)<1e-9),None)


def unique_wall_mode(row,wall):
    """Do not invent mode matching if several saved in-gap modes share a wall."""
    if not row:return None
    modes=[m for m in row.get("modes",[]) if m.get("dominant_wall")==wall
           and m.get("projected_bulk_clearance_GHz",-1)>0]
    return modes[0] if len(modes)==1 else None


def sweep_runs(data):
    runs=data.get("runs",[])
    if not runs:return [],[],None
    narrow=min(r["N"] for r in runs)
    basis_runs=sorted([r for r in runs if r["N"]==narrow],key=lambda r:r["cutoff"])
    widths=sorted({r["N"] for r in runs})
    common=set.intersection(*[{r["cutoff"] for r in runs if r["N"]==n} for n in widths])
    width_cutoff=max(common) if common else None
    width_runs=sorted([r for r in runs if r["cutoff"]==width_cutoff],key=lambda r:r["N"])
    return basis_runs,width_runs,max(runs,key=lambda r:(r["N"],r["cutoff"]))


def point_series(runs,xkey,metric,*,include_sides=False):
    output=[]
    for wall in (0,1):
        sides=("left","right") if include_sides else (None,)
        for side in sides:
            points=[]
            for run in runs:
                mode=unique_wall_mode(valley_row(run),wall)
                key=f"{metric}_{side}" if side else metric
                if mode and finite(mode.get(key)):points.append((run[xkey],mode[key]))
            output.append({"label":f"Wall {wall}"+(f" · {side} tail" if side else ""),
                           "points":points,"color":COLORS[wall],"dash":"5 4" if side=="right" else None})
    return output


def convergence_figures(data):
    basis_runs,width_runs,_=sweep_runs(data)
    narrow=basis_runs[0]["N"] if basis_runs else "?"
    width_cutoff=width_runs[0]["cutoff"] if width_runs else "?"
    common_note="Only unique saved in-gap modes per dominant wall are plotted; lines guide the eye."
    frequency=chart("Fourier refinement at fixed supercell width",
                    f"Projected valley kx a/(2π)≈1/3; N={narrow}. Existing v1 results are not reclassified.",
                    point_series(basis_runs,"cutoff","frequency_GHz"),"Reciprocal disk cutoff R","Frequency (GHz)",note=common_note)
    effective=chart("Does the transverse mode width saturate?",
                    f"Fixed reciprocal cutoff R={width_cutoff}; effective width = 1 / ∫p(y)²dy, with ∫p(y)dy=1.",
                    point_series(width_runs,"N","effective_width_a"),"Number N of rectangular periods","Effective magnetic width / a",note=common_note)
    tails=chart("Field density far from the dominant wall",
                f"Fixed R={width_cutoff}; remote windows move away from the wall as N increases. Lower is stronger decay.",
                point_series(width_runs,"N","remote_core_density_ratio",include_sides=True),
                "Number N of rectangular periods","Remote / core magnetic density",log_y=True,
                threshold=data.get("config",{}).get("remote_core_density_ratio_max",.1),
                threshold_label="Frozen remote/core limit",note="Both sides are shown. Window averages suppress lattice-scale oscillation; no exponential fit is assumed.")
    return [("Fourier frequency convergence","frequency_convergence.svg",frequency),
            ("Effective transverse width","effective_width.svg",effective),
            ("Remote field decay","remote_decay.svg",tails)]


def centered_profiles(data):
    _,runs,_=sweep_runs(data)
    output=[]
    halfmax=max((r["N"]*math.sqrt(3)/4 for r in runs),default=3.)
    for wall in (0,1):
        series=[]
        for i,run in enumerate(runs):
            mode=unique_wall_mode(valley_row(run),wall)
            if not mode:continue
            yy=mode.get("y_over_a",[]);prob=mode.get("magnetic_probability_per_bin",[])
            if len(yy)<2 or len(yy)!=len(prob):continue
            height=run["N"]*math.sqrt(3);dy=height/len(yy)
            center=wall*height/2
            points=[]
            for y,p in zip(yy,prob):
                distance=(y+dy/2-center+height/2)%height-height/2
                if abs(distance)<=height/4 and p>0:points.append((distance,p/dy))
            series.append({"label":f"N={run['N']}, R={run['cutoff']} · {mode['frequency_GHz']:.3f} GHz",
                           "points":points,"color":COLORS[i%len(COLORS)]})
        output.append((f"Wall {wall}: common physical coordinates",f"wall{wall}_profiles.svg",
                       chart(f"Wall {wall}: transverse magnetic profiles as the domains widen",
                             "Profiles share the same physical distance and density axes; each stops halfway to the other wall.",
                             series,"Signed distance from dominant wall / a","Magnetic probability density per a",
                             log_y=True,xlim=(-halfmax,halfmax),
                             note="Magnetic intensity is normalized over the entire supercell. It is not total electromagnetic energy or transmitted power.")))
    return output


def final_dispersion(data):
    _,_,run=sweep_runs(data)
    parts=[text(28,34,"Dispersion at the widest, finest saved setting",23,weight="bold"),
           text(28,60,"Shading is the sampled projected bulk gap. Dots are eigenmodes; colors identify dominant walls, not automatic acceptance.",13,MUTED)]
    if not run or not run.get("rows"):
        parts.append(text(50,130,"No completed dispersion rows available.",17))
        return svg(1100,220,"Final sampled dispersion",parts)
    rows=sorted(run["rows"],key=lambda row:row["kx_fraction"])
    good=[r for r in rows if all(finite(r.get("projected_bulk",{}).get(key)) for key in ("lower_GHz","upper_GHz"))]
    if not good:
        parts.append(text(50,130,"Projected bulk controls are not yet recorded.",17))
        return svg(1100,220,"Final sampled dispersion",parts)
    xmin=min(r["kx_fraction"] for r in good)-.008;xmax=max(r["kx_fraction"] for r in good)+.008
    ymin=math.floor(min(r["projected_bulk"]["lower_GHz"] for r in good)/5)*5-5
    ymax=math.ceil(max(r["projected_bulk"]["upper_GHz"] for r in good)/5)*5+5
    left,top,pw,ph=92,120,950,330
    xx=lambda k:left+pw*(k-xmin)/(xmax-xmin)
    yy=lambda f:top+ph*(ymax-f)/(ymax-ymin)
    parts.append(text(92,98,f"N={run['N']}, R={run['cutoff']} · {run.get('nplanes','?')} retained plane waves",15,weight="bold"))
    for i in range(6):
        value=ymin+i*(ymax-ymin)/5
        parts += [line(left,yy(value),left+pw,yy(value)),text(left-12,yy(value)+4,number(value,1),12,MUTED,"end")]
    for first,second in zip(good,good[1:]):
        polygon=[(xx(first["kx_fraction"]),yy(first["projected_bulk"]["lower_GHz"])),
                 (xx(first["kx_fraction"]),yy(first["projected_bulk"]["upper_GHz"])),
                 (xx(second["kx_fraction"]),yy(second["projected_bulk"]["upper_GHz"])),
                 (xx(second["kx_fraction"]),yy(second["projected_bulk"]["lower_GHz"]))]
        parts.append(poly(polygon+polygon[:1],"none",0,"#e1f1eb"))
    for key in ("lower_GHz","upper_GHz"):
        parts.append(poly([(xx(r["kx_fraction"]),yy(r["projected_bulk"][key])) for r in good],"#458b78",1.5))
    for row in rows:
        x=xx(row["kx_fraction"])
        for f in row.get("all_frequencies_GHz",[]):
            if ymin<=f<=ymax:parts.append(f'<circle cx="{x:.3f}" cy="{yy(f):.3f}" r="2.5" fill="#98a4b1"/>')
        for mode in row.get("modes",[]):
            f=mode["frequency_GHz"]
            if not ymin<=f<=ymax:continue
            color=COLORS[int(mode.get("dominant_wall",0))]
            tip=f"{f:.6f} GHz; vg/c={mode.get('group_velocity_over_c','not recorded')}; wall {mode.get('dominant_wall')}"
            parts.append(f'<circle cx="{x:.3f}" cy="{yy(f):.3f}" r="4.5" fill="{color}"><title>{escape(tip)}</title></circle>')
        parts += [line(x,top+ph,x,top+ph+5,MUTED),text(x,top+ph+23,number(row["kx_fraction"],5),12,MUTED,"middle")]
    parts += [line(left,top,left,top+ph,INK),line(left,top+ph,left+pw,top+ph,INK),
              text(left+pw/2,top+ph+49,"Longitudinal Bloch wavevector kx a / (2π)",13,anchor="middle"),
              f'<text transform="translate(24,{top+ph/2}) rotate(-90)" font-size="13" fill="{INK}" text-anchor="middle">Frequency (GHz)</text>',
              text(92,530,"● Wall 0 modes",13,COLORS[0]),text(285,530,"● Wall 1 modes",13,COLORS[1]),
              text(490,530,"No global band connectivity or continuum gap is inferred.",13,MUTED)]
    return svg(1100,560,"Final sampled projected bulk gap and interface modes",parts)


def tiled_field_figure(field, repeats=8):
    """Repeat the computed Bloch intensity along x for display only.

    Real Bloch k makes |exp(ikx*x)u(x,y)|² periodic with the calculated period
    a. Reusing the same image does not compute an eight-cell finite device.
    x and y retain the same physical scale in the exported SVG.
    """
    rows=field["relative_Hz_intensity"];xs=field["x_over_a"];ys=field["y_over_a"]
    if len(xs)<2 or len(ys)<2 or len(rows)!=len(ys) or any(len(row)!=len(xs) for row in rows):
        raise ValueError("Field coordinates and image dimensions do not agree")
    dx=xs[1]-xs[0];dy=ys[1]-ys[0]
    period=xs[-1]-xs[0]+dx;height=ys[-1]-ys[0]+dy
    expected=field["N"]*math.sqrt(3)
    if abs(period-1)>1e-8 or abs(height-expected)>1e-8:
        raise ValueError("The tiled display requires the saved one-a-period supercell")
    wall=int(field.get("mode",{}).get("dominant_wall",0))
    left,top=112,152
    scale=min(600/height,420/repeats)
    ph=scale*height;pw=scale*repeats
    parts=[text(28,34,f"Computed magnetic intensity · mode at wall {wall}",23,weight="bold"),
           text(28,61,f"N={field['N']}, R={field['cutoff']} · kx a/(2π)={field['kx_fraction']:.5f} · f={field['frequency_GHz']:.4f} GHz",14,MUTED),
           text(28,86,f"Repeated {repeats} unit cells for visualization; calculated longitudinal period = a.",14,MUTED),
           text(28,110,"Physical aspect ratio is preserved. This is a periodic eigenmode, not finite-device transmission.",13,MUTED)]
    identifier=f"computed_cell_wall_{wall}"
    encoded=png_data(list(reversed(rows)))
    parts.append(f'<defs><image id="{identifier}" x="0" y="0" width="{scale:.6f}" height="{ph:.6f}" preserveAspectRatio="none" href="{encoded}"/></defs>')
    for j in range(repeats):
        parts.append(f'<use href="#{identifier}" x="{left+j*scale:.6f}" y="{top:.6f}"/>')
    for j in range(7):
        ya=height*j/6;yy=top+ph*(1-ya/height)
        parts += [line(left-6,yy,left,yy,INK),text(left-13,yy+4,number(ya,2),12,MUTED,"end")]
    for x in range(0,repeats+1,2):
        xx=left+x*scale
        parts += [line(xx,top+ph,xx,top+ph+5,INK),text(xx,top+ph+24,str(x),12,MUTED,"middle")]
    for ya,which in ((0.,0),(height/2,1),(height,0)):
        yy=top+ph*(1-ya/height)
        suffix=" (periodic copy)" if ya==height else ""
        parts += [line(left-7,yy,left+pw+7,yy,COLORS[which],2,"4 3"),
                  text(left+pw+15,yy+4,f"Wall {which}"+suffix,12,COLORS[which])]
    parts += [text(left+pw/2,top+ph+51,"x / a · display repeats",13,anchor="middle"),
              f'<text transform="translate(43,{top+ph/2}) rotate(-90)" font-size="14" text-anchor="middle" fill="{INK}">y / a</text>']
    legend_x,legend_y,legend_h=680,200,250
    for j in range(125):
        color="#"+"".join(f"{c:02x}" for c in palette(1-j/124))
        parts.append(f'<rect x="{legend_x}" y="{legend_y+j*2}" width="28" height="2.1" fill="{color}"/>')
    parts.append(text(legend_x-5,legend_y-22,"|Hz|² / max |Hz|²",15))
    for value in (0.,.25,.5,.75,1.):
        parts.append(text(legend_x+40,legend_y+legend_h*(1-value)+4,number(value,2),12,MUTED))
    notes=["The same computed intensity tile is repeated.",
           "No extra propagation length was simulated.",
           "Both periodic interfaces remain visible.",
           "This image does not measure insertion loss,",
           "bend robustness or a transmitted bandwidth."]
    parts += [text(650,510+i*26,note,13,MUTED) for i,note in enumerate(notes)]
    return svg(1100,max(830,top+ph+80),f"Eight periodic display repeats of computed wall {wall} intensity",parts)


def compact(value):
    if isinstance(value,dict):return {k:compact(v) for k,v in value.items()}
    if isinstance(value,list):
        return f"{len(value)} entries retained in results.json" if len(value)>16 else [compact(v) for v in value]
    return value


def raw_rows(data):
    rows=[]
    for run in data.get("runs",[]):
        for row in run.get("rows",[]):
            for mode in row.get("modes",[]):
                rows.append([run["N"],run["cutoff"],number(row["kx_fraction"],5),mode.get("dominant_wall"),
                             number(mode.get("frequency_GHz"),5),number(mode.get("group_velocity_over_c"),5),
                             number(mode.get("effective_width_a"),4),number(mode.get("remote_core_density_ratio_max"),6),
                             number(mode.get("combined_wall_fraction"),4),number(mode.get("projected_bulk_clearance_GHz"),4)])
    return rows


RAW_HEADERS=["N","R","kx a/(2π)","Wall","Frequency GHz","vg/c","Effective width / a","Max remote/core","Old ±0.5a combined fraction","Bulk clearance GHz"]


def assessment_rows(data):
    rows=[]
    for mode in data.get("assessment",{}).get("modes",[]):
        failed=[key for key,value in mode.get("gates",{}).items() if value is False]
        rows.append([number(mode.get("kx_fraction"),5),mode.get("wall"),number(mode.get("frequency_GHz"),5),
                     number(mode.get("cutoff_shift_GHz"),5),number(mode.get("width_shift_GHz"),5),
                     number(mode.get("mixed_correction_difference_GHz"),5),number(mode.get("minimum_basis_overlap_squared"),5),
                     number(mode.get("minimum_width_overlap_squared"),5),str(mode.get("passed","not assessed")),
                     "; ".join(failed) or "none recorded"])
    return rows


ASSESS_HEADERS=["k","Wall","Frequency GHz","Cutoff shift GHz","Width shift GHz","Mixed difference GHz","Basis overlap²","Local width overlap²","Passed","Failed recorded gates"]


def point_findings(data):
    """Summarize saved per-point decisions without changing mode eligibility."""
    records=data.get("assessment",{}).get("modes",[])
    passed=[r for r in records if r.get("passed") is True]
    ambiguous=[r for r in records if r.get("gates",{}).get("unique_same_wall_in_gap_match") is False]
    point_rows=[]
    for k in sorted({r["kx_fraction"] for r in records}):
        found=[r for r in records if r["kx_fraction"]==k]
        accepted=[str(r["wall"]) for r in found if r.get("passed") is True]
        failed=sorted({name for r in found for name,value in r.get("gates",{}).items() if value is False})
        point_rows.append([number(k,5),", ".join(accepted) or "none", "; ".join(failed) or "none recorded"])
    near_edge=[]
    clearance_limit=data.get("config",{}).get("bulk_clearance_min_GHz",2.)
    tokens={(r["kx_fraction"],r["wall"]) for r in ambiguous}
    for run in data.get("runs",[]):
        for row in run.get("rows",[]):
            for wall in (0,1):
                if (row["kx_fraction"],wall) not in tokens:continue
                modes=[m for m in row.get("modes",[]) if m.get("dominant_wall")==wall
                       and m.get("projected_bulk_clearance_GHz",0)>0]
                if len(modes)<2:continue
                for mode in modes:
                    if mode["projected_bulk_clearance_GHz"]>=clearance_limit:continue
                    near_edge.append([run["N"],run["cutoff"],number(row["kx_fraction"],5),wall,
                                      number(mode["frequency_GHz"],5),number(mode["projected_bulk_clearance_GHz"],5),
                                      number(mode.get("effective_width_a"),4),number(mode.get("remote_core_density_ratio_max"),5)])
    if not records:
        intro="Per-point acceptance records have not yet been generated. No improvement in scientific acceptance is inferred from the incomplete display."
    elif passed:
        points=sorted({r["kx_fraction"] for r in passed})
        intro=(f"{len(passed)} of {len(records)} saved wall/wavevector records pass their frozen v2 tests. "
               f"Passing records occur at kx a/(2π) = {', '.join(number(k,5) for k in points)}. "
               "These results resolve confinement and convergence at those sampled points; they do not by themselves validate an entire connected branch.")
    else:
        intro=f"None of the {len(records)} saved wall/wavevector records passes every frozen v2 test. Failed checks remain visible below."
    ambiguity_text=""
    if ambiguous:
        points=sorted({r["kx_fraction"] for r in ambiguous})
        ambiguity_text=("The frozen automated matcher flags kx a/(2π) = "+", ".join(number(k,5) for k in points)+". "
                        "The frozen rule requires exactly one eligible in-gap mode per dominant wall in every compared setting. "
                        "Additional same-wall modes are retained rather than discarded to obtain a favorable match. "
                        "Failure of that cardinality rule is not by itself a failure of field confinement or evidence that the strongly confined modes are physically untrackable.")
        if near_edge:
            ambiguity_text+=(f" The table identifies recorded additional modes less than {clearance_limit:g} GHz from a sampled bulk edge, "
                             "along with their measured width and remote density. Their physical character is not reclassified by this report.")
    return {"intro":intro,"point_rows":point_rows,"ambiguity_text":ambiguity_text,"near_edge_rows":near_edge,
            "passed_count":len(passed),"record_count":len(records)}


POINT_HEADERS=["kx a/(2π)","Walls whose point records pass","Failed recorded criteria"]
EDGE_HEADERS=["N","R","k","Dominant wall","Frequency GHz","Bulk-edge clearance GHz","Effective width / a","Max remote/core"]


def findings_markdown(data):
    found=point_findings(data)
    lines=["## What improved, and what remains unresolved","",found["intro"],"",
           md_table(POINT_HEADERS,found["point_rows"]),""]
    if found["ambiguity_text"]:lines += [found["ambiguity_text"],""]
    if found["near_edge_rows"]:lines += [md_table(EDGE_HEADERS,found["near_edge_rows"]),""]
    return "\n".join(lines)


def findings_html(data):
    found=point_findings(data)
    output='<section><h2>What improved, and what remains unresolved</h2><p>'+escape(found["intro"])+'</p>'
    output+=html_table(POINT_HEADERS,found["point_rows"])
    if found["ambiguity_text"]:output+='<p class="note">'+escape(found["ambiguity_text"])+'</p>'
    if found["near_edge_rows"]:output+=html_table(EDGE_HEADERS,found["near_edge_rows"])
    return output+'</section>'


def verification(directory):
    records=[]
    for name,label in (("tests_full.xml","Initial full run (retained)"),
                       ("tests_full_workspace_tmp.xml","Final suite with workspace TEMP/TMP"),
                       ("tests_http.xml","Isolated local HTTP test")):
        path=directory/name
        if not path.exists():continue
        root=ET.parse(path).getroot();suites=list(root.iter("testsuite"));cases=list(root.iter("testcase"))
        record={"file":name,"label":label,"testcases":len(cases),
                "case_ids":{(c.attrib.get("classname",""),c.attrib.get("name","")) for c in cases}}
        record.update({key:sum(int(s.attrib.get(key,0)) for s in suites) for key in ("tests","errors","failures","skipped")})
        record["subtests"]=max(0,record["tests"]-record["testcases"])
        records.append(record)
    final=[r for r in records if r["file"]!="tests_full.xml"]
    counts={"final_testcases":len(set.union(*(r["case_ids"] for r in final))) if final else 0,
            "final_subtests":sum(r["subtests"] for r in final),
            "final_failures":sum(r["failures"] for r in final),
            "final_errors":sum(r["errors"] for r in final),
            "final_skipped":sum(r["skipped"] for r in final),
            "final_runs_available":len(final)==2}
    coverage_path=directory/"coverage.json"
    review_path=directory/"branch_identity_review.json"
    return {"records":records,"counts":counts,
            "coverage":json.loads(coverage_path.read_text(encoding="utf-8-sig")) if coverage_path.exists() else None,
            "branch_review":json.loads(review_path.read_text(encoding="utf-8-sig")) if review_path.exists() else None}


REVIEW_HEADERS=["Local window at wall","Source mode","Target mode","Local field overlap²","Frequency shift GHz","Source / target dominant walls"]


def review_details(evidence):
    review=evidence.get("branch_review") if evidence else None
    if not review:return None
    source={m["index"]:m for m in review.get("from_modes",[])}
    target={m["index"]:m for m in review.get("to_modes",[])}
    rows=[]
    for wall_record in review.get("overlaps_by_wall",[]):
        wall=wall_record["wall"]
        for match in wall_record.get("descriptive_assignment",[]):
            before=source.get(match["from_index"],{});after=target.get(match["to_index"],{})
            # Display each source mode in its owned-wall window. No mode is
            # accepted or discarded by this presentation-only choice.
            if before.get("dominant_wall")!=wall:continue
            rows.append([wall,f"{match['from_index']} · {number(before.get('frequency_GHz'),5)} GHz",
                         f"{match['to_index']} · {number(after.get('frequency_GHz'),5)} GHz",
                         number(match.get("overlap_squared"),9),number(match.get("frequency_shift_GHz"),6),
                         f"{before.get('dominant_wall')} / {after.get('dominant_wall')}"])
    comparison=review.get("comparison",{})
    intro=(f"A separate post-hoc review compares the already saved local complex fields at kx a/(2π)={number(comparison.get('kx_fraction'),5)}, "
           f"R={comparison.get('cutoff')}, N={comparison.get('from_N')}→{comparison.get('to_N')}. "
           "This descriptive analysis does not run a new eigenproblem, alter the frozen cardinality rule, or promote the formal result to a pass.")
    interpretation=review.get("interpretation",[])
    if isinstance(interpretation,str):interpretation=[interpretation]
    return {"intro":intro,"rows":rows,"interpretation":interpretation,"review":review}


def review_markdown(evidence):
    details=review_details(evidence)
    if not details:return ""
    lines=["## Post-hoc descriptive branch review","",details["intro"],"",
           md_table(REVIEW_HEADERS,details["rows"]),"",
           "Each source mode is displayed in the local window around its own dominant wall. The full matrices and every assignment remain in the [saved review](branch_identity_review.json).",""]
    lines += [str(note)+"\n" for note in details["interpretation"]]
    lines += ["The frozen v2 assessment remains unchanged. This separates a conservative automated matching rejection from the physical evidence for strongly confined, traceable modes.",""]
    return "\n".join(lines)


def review_html(evidence):
    details=review_details(evidence)
    if not details:return ""
    output='<section><h2>Post-hoc descriptive branch review</h2><p class="note">'+escape(details["intro"])+'</p>'
    output+=html_table(REVIEW_HEADERS,details["rows"])
    output+='<p>Each source mode is shown in its own dominant-wall window. <a href="branch_identity_review.json">All overlap matrices and assignments</a> remain available.</p>'
    output+=''.join('<p>'+escape(str(note))+'</p>' for note in details["interpretation"])
    output+='<p><b>The frozen v2 assessment is unchanged.</b> The review separates a conservative automated matching rejection from the physical evidence for strongly confined, traceable modes.</p></section>'
    return output


def verification_text(evidence):
    counts=evidence["counts"]
    if counts["final_runs_available"] and not any(counts[k] for k in ("final_failures","final_errors","final_skipped")):
        result=(f"All {counts['final_testcases']} maintained test cases passed across the two final runs, "
                f"with {counts['final_subtests']} additional subtest results and no recorded failures, errors or skips.")
    else:
        result="The final test evidence is incomplete or contains a failure; see the recorded counts below."
    return result + " The first full run is preserved. Its environment-related failures were investigated: process TEMP/TMP was redirected to a workspace scratch directory, and the single loopback HTTP test was run with permission outside the sandbox. Existing physics code was not changed to make those checks pass."


def verification_markdown(evidence):
    if not evidence["records"]:return ""
    rows=[[f"[{r['label']}]({r['file']})",r["testcases"],r["subtests"],r["failures"],r["errors"],r["skipped"]] for r in evidence["records"]]
    lines=["## Test verification","",verification_text(evidence),"",
           md_table(["Run","Test cases","Subtests","Failures","Errors","Skipped"],rows),""]
    if evidence["coverage"] is not None:
        lines += ["## Saved eigenpair-window coverage","",
                  "This saved control checks whether the computed spectrum extends above the sampled projected bulk gap. It is distinct from localization, convergence and full-zone certification.","",
                  "[Full coverage record](coverage.json).", "","```json",json.dumps(compact(evidence["coverage"]),indent=2,ensure_ascii=False),"```",""]
    return "\n".join(lines)


def verification_html(evidence):
    if not evidence["records"]:return ""
    rows=[[r["label"],r["testcases"],r["subtests"],r["failures"],r["errors"],r["skipped"]] for r in evidence["records"]]
    links=" · ".join(f'<a href="{r["file"]}">{escape(r["label"])}</a>' for r in evidence["records"])
    result='<section><h2>Test verification</h2><p>'+escape(verification_text(evidence))+'</p>'
    result+=html_table(["Run","Test cases","Subtests","Failures","Errors","Skipped"],rows)+f'<p>{links}</p></section>'
    if evidence["coverage"] is not None:
        result+='<section><h2>Eigenpair-window coverage</h2><p>The saved control checks whether the computed eigenpairs extend above the sampled projected bulk gap. This is separate from confinement or full-zone certification.</p><p><a href="coverage.json">Full coverage record</a></p><details><summary>Saved coverage values</summary><pre>'+escape(json.dumps(compact(evidence["coverage"]),indent=2,ensure_ascii=False))+'</pre></details></section>'
    return result


def status_text(data):
    assessment=data.get("assessment",{});status=assessment.get("status","incomplete")
    if data.get("status")=="stopped":
        return status,"The recorded calculation stopped before its planned completion. No overall waveguide acceptance is inferred. Recorded stop: "+str(data.get("error","reason not recorded"))
    walls=assessment.get("supported_walls",[])
    if status=="supported" and assessment.get("controls_pass") is True and walls:
        labels=", ".join(str(w) for w in walls)
        scope=f"Walls {labels} each meet" if len(walls)>1 else f"Wall {labels} meets"
        other=" The other wall is not accepted under every prescribed criterion." if len(walls)==1 else ""
        return status,scope+" the frozen v2 criteria at every prescribed k point, with the independent controls passed."+other+" This supports straight 2D interface guidance compatible with the pair's valley contrast for the identified termination(s), not a transmission or fabricated-device demonstration."
    if status=="supported":
        return status,"The saved assessment says supported, but an accepted wall or passed independent controls are not recorded. Treat the result as requiring review; this report does not infer waveguide acceptance."
    if status=="inconclusive":
        found=point_findings(data)
        improvement=f" {found['passed_count']} of {found['record_count']} per-point wall records pass, but no termination passes all prescribed wavevectors and controls." if found["record_count"] else ""
        return status,"The overall saved v2 screen remains inconclusive."+improvement+" The passing evidence and unresolved criteria are both retained; this is not proof that the pair cannot guide."
    return status,"This study is incomplete. Completed rows are shown for review, but an overall guidance conclusion is not available yet."


def markdown(data,input_path,figures,evidence=None):
    config=data.get("config",{});status,reason=status_text(data)
    lines=["# Interface confinement and convergence — same complementary pair", "",f"Recorded assessment: **{status}**.","",reason,"",
           f"Run status: `{data.get('status','not recorded')}`. Recorded elapsed time: {number(data.get('elapsed_seconds',0)/60,2)} minutes.","",
           "## Why this is a new study","",
           "V1 remains **inconclusive** under its unchanged requirement of 65% combined and 50% single-wall magnetic intensity in ±0.5a strips. "
           "V2 asks whether a broader localized state shows decaying tails, saturated transverse width, stable frequency, nonzero group velocity and consistent mode identity. "
           "The v2 configuration was specified before this run. It does not retrospectively pass v1 or erase its evidence.","",
           "[Earlier v1 report](../valley_waveguide_feasibility_v1/report.html). No new atlas data, ML training or COMSOL runs are part of this study.","",
           findings_markdown(data),"",
           review_markdown(evidence),"",
           "## Model and numerical method","",
           f"Same geometry: L1/L2={config.get('sides_um')} µm, a={config.get('a_um')} µm, εbackground={config.get('eps_background')} and εhole={config.get('eps_hole')}. "
           "Domain B swaps the two disk-clipped triangle sizes. The model is lossless, nondispersive, two dimensional and scalar Hz. "
           "The periodic transverse supercell contains two inequivalent straight interfaces.","",
           "The conforming plane-wave operator uses analytic material Fourier coefficients and FFT Toeplitz products. FFT multiplication changes how the finite matrix acts on a vector; "
           "it does not replace the physics with a learned or fitted model. Projected bulk comparisons use the same discretization with transverse sampling.","",
           "The checked lowest-mode solver uses preconditioned LOBPCG with a complex Hermitian linear operator; see the "
           "[official SciPy LOBPCG documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.lobpcg.html) for the numerical algorithm.","",
           "Magnetic probability is |Hz|² integrated over x and normalized over the whole supercell. Effective width is 1/∫p(y)²dy. "
           "Remote/core density ratios use window averages on both sides of the dominant wall. These are confinement diagnostics, not total electromagnetic energy or transmission.","",
           "## Saved plots",""]
    for title,name,_ in figures:lines += [f"### {title}","",f"![{title}]({name})",""]
    lines += ["## Saved assessment and mode matches","",
              "The table copies the runner's assessment. This report does not select new thresholds, repair failed matches or compute a different acceptance result.","",
              md_table(ASSESS_HEADERS,assessment_rows(data)),"",
              "## Raw mode diagnostics","",md_table(RAW_HEADERS,raw_rows(data)),"",
              "## Numerical controls","","```json",json.dumps(compact(data.get("controls",{})),indent=2,ensure_ascii=False),"```","",
              "## Frozen v2 configuration","","```json",json.dumps(config,indent=2,ensure_ascii=False),"```","",
              "## Interpretation limits","",
              "Frequency/basis/width convergence is checked only at the saved settings. It is not a continuum error bound. "
              "Sparse k samples and nonzero local group velocity do not prove global interface-band connectivity. "
              "Opposite finite-patch bulk Berry flux from the prior study supports valley contrast; it is not a quantized valley Chern number.","",
              "No bend/disorder transmission, insertion loss, 3D slab confinement, radiation/material loss, coupling efficiency, fabrication tolerance or interconnect data rate is established. "
              "The absolute frequencies belong to this independent conforming scalar-Hz model and must not be substituted for the archived M25 inverse-design evaluator.","",
              "Interface orientation can affect valley edge states, as discussed by [Noh et al.](https://arxiv.org/abs/1706.00059). "
              "That work motivates checking the interface explicitly; it does not validate this geometry or transfer experimental performance to it.","",
              "## Provenance","",f"Input: `{input_path}`. [Raw saved results](results.json). [GPU availability and benchmark](gpu_probe.json).", "",
              "Frozen source/config hashes are retained in the input result. Arrays and individual eigenvectors remain in the numerical evidence files; they are not repeated in this report. "
              "This document and its SVG plots are generated only from saved JSON by `scripts/report_valley_convergence_v2.py`.","",
              "Reproduce the presentation without running physics: `python scripts/report_valley_convergence_v2.py`.",""]
    return "\n".join(lines)


def html_report(data,figures,evidence=None):
    status,reason=status_text(data);config=data.get("config",{});runs=data.get("runs",[])
    npoints=sum(len(r.get("rows",[])) for r in runs)
    cards=[("Recorded v2 assessment",status),("Saved runs / k samples",f"{len(runs)} / {npoints}"),
           ("Physics backend",config.get("backend","not recorded")),("Elapsed",f"{number(data.get('elapsed_seconds',0)/60,1)} min")]
    metrics="".join(f'<div class="metric"><span>{escape(a)}</span><strong>{escape(str(b))}</strong></div>' for a,b in cards)
    plots="".join(f'<section><h2>{escape(title)}</h2>{content}</section>' for title,_,content in figures)
    assessed=html_table(ASSESS_HEADERS,assessment_rows(data))
    raw=html_table(RAW_HEADERS,raw_rows(data))
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Confinement and convergence — complementary valley pair</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#edf2f5;color:{INK};font:16px/1.65 system-ui,Arial,sans-serif}}main{{max-width:1210px;margin:auto;padding:34px 24px 70px}}header{{background:#153b4d;color:white;border-radius:16px;padding:32px}}header small{{color:#9dded7;letter-spacing:.13em}}h1{{font-size:33px;line-height:1.2;max-width:960px}}h2{{font-size:22px;line-height:1.35}}.metrics{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:22px 0}}.metric,section{{background:white;border:1px solid #d8e3e8;border-radius:12px;padding:22px}}.metric span{{display:block;color:{MUTED};font-size:12px}}.metric strong{{display:block;font-size:22px;line-height:1.3;overflow-wrap:anywhere;margin-top:8px}}section{{margin:20px 0}}svg{{display:block;width:100%;height:auto}}a{{color:#006c82}}.note{{background:#fff6e7;border-left:5px solid #c98728;padding:16px 22px}}.table{{overflow:auto}}table{{border-collapse:collapse;font-size:12px;width:100%;white-space:nowrap}}th,td{{padding:9px 10px;border-bottom:1px solid #dce5eb;text-align:right}}th{{background:#edf4f6}}td:last-child{{white-space:normal;min-width:110px}}summary{{cursor:pointer;font-weight:650}}pre{{background:#f3f6f8;padding:18px;overflow:auto;font-size:12px;line-height:1.5}}footer{{font-size:13px;color:{MUTED}}}@media(max-width:760px){{main{{padding:16px}}header{{padding:22px}}h1{{font-size:26px}}.metrics{{grid-template-columns:repeat(2,1fr)}}section{{padding:13px}}}}</style></head><body><main>
<header><small>PURE PWE · SAME GEOMETRY · TARGETED REFINEMENT</small><h1>Does the interface field remain confined as the calculation is refined?</h1><p>{escape(reason)}</p></header><div class="metrics">{metrics}</div>
<p class="note"><b>The earlier v1 result remains inconclusive.</b> Its 65% / 50% narrow-strip requirements have not been changed. This separately specified study asks whether a broader mode has decaying tails, a stable transverse width and converged frequency. It does not retrospectively pass v1.</p>
{findings_html(data)}
{review_html(evidence)}
<section><h2>What is being checked</h2><p>The pair keeps the same geometry and materials. Fourier cutoff tests address numerical resolution; larger domain widths separate the periodic interfaces. Magnetic profiles use common physical coordinates, so widening the supercell cannot make an extended state appear confined by rescaling the horizontal axis.</p><p>Mode identity is checked using Fourier coefficient overlap at fixed width and local complex-field overlap across widths. Remote density is compared with the interface core on both sides. Group velocity comes from the saved operator derivative and its numerical control.</p><p><a href="../valley_waveguide_feasibility_v1/report.html">Earlier feasibility report</a> · No atlas expansion or new COMSOL/ML data are included.</p></section>
{plots}<section><h2>Recorded acceptance and mode identity</h2><p>These are the runner's saved values and decisions. Plotting does not apply new acceptance criteria.</p>{assessed}</section>
<section><h2>Raw modes and confinement diagnostics</h2><p>Old ±0.5a magnetic fractions remain visible. Effective width and remote/core ratios answer the broader confinement question; they are not measures of transmitted power.</p>{raw}</section>
<section><h2>What this can establish</h2><p>A positive result supports localized, dispersive straight-interface states in this finite-basis ideal 2D model when the frozen convergence checks pass. It does not prove global band connectivity, a continuum error bound, quantized valley Chern number or protected transmission.</p><p>Bends, disorder, vertical slab confinement, material loss, coupling and fabricated THz interconnect performance require separate physically specified tests.</p><p>Method references: <a href="https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.lobpcg.html">SciPy LOBPCG documentation</a> for the preconditioned complex-Hermitian solver; <a href="https://arxiv.org/abs/1706.00059">Noh et al.</a> for orientation-dependent valley interfaces. These references do not validate this geometry or transfer measured performance to it.</p></section>
{verification_html(evidence) if evidence else ''}
<section><h2>Evidence and reproduction</h2><p><a href="REPORT.md">Detailed numerical report</a> · <a href="results.json">Saved results and source hashes</a> · <a href="gpu_probe.json">GPU probe</a></p><details><summary>Frozen v2 configuration</summary><pre>{escape(json.dumps(config,indent=2,ensure_ascii=False))}</pre></details><details><summary>Saved controls</summary><pre>{escape(json.dumps(compact(data.get('controls',{})),indent=2,ensure_ascii=False))}</pre></details><details><summary>Saved assessment</summary><pre>{escape(json.dumps(compact(data.get('assessment',{})),indent=2,ensure_ascii=False))}</pre></details></section>
<footer>Generated from saved JSON by scripts/report_valley_convergence_v2.py. No physics, acceptance retuning or extrapolated waveguide certification is performed by this report.</footer></main></body></html>'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=DEFAULT/"results.json")
    parser.add_argument("--output-dir",type=Path,default=None)
    args=parser.parse_args()
    data=json.loads(args.input.read_text(encoding="utf-8-sig"))
    output=args.output_dir or args.input.parent;output.mkdir(parents=True,exist_ok=True)
    config=data.get("config",{})
    figures=[("The unchanged complementary unit-cell pair","geometry.svg",geometry_figure(config))]
    figures += convergence_figures(data)+centered_profiles(data)
    figures.append(("Final sampled dispersion","final_dispersion.svg",final_dispersion(data)))
    fields=sorted(args.input.parent.glob("example_field*.json"))
    for field_path in fields:
        field=json.loads(field_path.read_text(encoding="utf-8-sig"))
        wall=field.get("mode",{}).get("dominant_wall","not recorded")
        figures.append((f"Computed field at wall {wall} · eight periodic display repeats",field_path.stem+".svg",tiled_field_figure(field)))
    for _,name,content in figures:(output/name).write_text(content,encoding="utf-8")
    evidence=verification(args.input.parent)
    (output/"REPORT.md").write_text(markdown(data,args.input,figures,evidence)+"\n"+verification_markdown(evidence),encoding="utf-8")
    (output/"report.html").write_text(html_report(data,figures,evidence),encoding="utf-8")
    print(json.dumps({"report":str(output/"report.html"),"assessment":data.get("assessment",{}).get("status","incomplete"),
                      "figures":[name for _,name,_ in figures]},indent=2))


if __name__=="__main__":main()
