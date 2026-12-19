"""Render the completed 40-geometry pilot audit without running any physics.

Consumes the independent auditor's audit_summary.json. Produces a Markdown
report and two PNG/SVG figures; scientific source files remain unchanged.
Use the existing repo-review environment, which already has Matplotlib.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


ARMS = ("baseline", "improved")
LABELS = {"baseline": "Current atlas", "improved": "Candidate atlas"}
COLORS = {"baseline": "#64748b", "improved": "#0072b2"}
MODEL_LABELS = {
    **LABELS,
    "existing64_linear_tail": "Existing 64 + linear-tail RBF (diagnostic)",
    "augmented84_frozen_rbf": "Augmented 84 + original RBF (diagnostic)",
}
ARTIFACT_NAMES = (
    "PILOT_REPORT.md", "paired_inverse_benchmark.png", "paired_inverse_benchmark.svg",
    "heldout_predictions.png", "heldout_predictions.svg", "heldout_predictions.csv",
    "combined40geometry_labels.csv", "report_artifacts.json",
)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_hashes(hashes):
    for path, expected in hashes.items():
        if file_hash(path) != expected:
            raise ValueError(f"Source changed since audit: {path}")


def number(value, decimals=3):
    if value is None:
        return "—"
    value = float(value)
    if not np.isfinite(value):
        raise ValueError("Nonfinite report value")
    return f"{value:.{decimals}f}"


def minutes(value):
    return number(None if value is None else float(value) / 60, 2)


def percent(value):
    return "—" if value is None else f"{100 * float(value):.1f}%"


def model_order(models):
    return [key for key in MODEL_LABELS if key in models] + sorted(set(models) - set(MODEL_LABELS))


def save_csv(path, rows):
    if not rows:
        raise ValueError("A scientific CSV export must contain rows")
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def prediction_export_rows(summary):
    rows = []
    for item in sorted(summary["holdout"]["rows"], key=lambda row: row["id"]):
        row = dict(id=item["id"], split="test", role=item["role"],
                   x1=item["normalized_x"][0], x2=item["normalized_x"][1],
                   actual_gap_GHz=item["actual_gap_GHz"])
        for model in model_order(summary["holdout"]["models"]):
            prediction = item["predictions"][model]
            row[f"{model}_prediction_GHz"] = prediction["prediction_GHz"]
            row[f"{model}_error_GHz"] = prediction["error_GHz"]
            row[f"{model}_abstained"] = prediction["prediction_GHz"] is None
        rows.append(row)
    return rows


def combined_label_rows(summary, labels_dir):
    """Export only completed label files already covered by the audit hashes."""
    expected_hashes = {Path(path).resolve(): digest for path, digest in summary["source_snapshot_hashes"].items()}
    rows, ids = [], set()
    test_rows = {row["id"]: row for row in summary["holdout"]["rows"]}
    for split in ("development", "test"):
        path = (Path(labels_dir) / f"{split}_labels.json").resolve()
        if path not in expected_hashes or file_hash(path) != expected_hashes[path]:
            raise ValueError(f"Label export source is missing from or differs from the audited snapshot: {path}")
        source = json.loads(path.read_text(encoding="utf-8"))
        if source.get("complete") is not True or len(source.get("rows", [])) != 20:
            raise ValueError(f"Expected 20 completed {split} geometries")
        for item in sorted(source["rows"], key=lambda row: row["id"]):
            if item["split"] != split or item["id"] in ids or item["cutoff"] != 20:
                raise ValueError("Label identifiers, split or cutoff differ from the pilot contract")
            ids.add(item["id"])
            x, sides = np.asarray(item["normalized_x"]), np.asarray(item["sides_um"])
            if x.shape != (2,) or sides.shape != (2,) or not np.isfinite(np.r_[x, sides]).all():
                raise ValueError("Malformed geometry coordinates in audited label source")
            lower, upper, gap, mid = [float(item[key]) for key in
                                      ("lower_edge_GHz", "upper_edge_GHz", "gap_GHz", "mid_GHz")]
            if not np.isfinite([lower, upper, gap, mid]).all() or not np.isclose(
                    upper-lower, gap, rtol=0, atol=1e-10) or not np.isclose((lower+upper)/2, mid, rtol=0, atol=1e-10):
                raise ValueError("Label edges, gap and midpoint are inconsistent")
            if split == "test":
                holdout = test_rows[item["id"]]
                if item["normalized_x"] != holdout["normalized_x"] or gap != holdout["actual_gap_GHz"]:
                    raise ValueError("Test label export differs from the independently audited holdout")
            evaluation_path = Path(item["evaluation_path"]).resolve()
            if evaluation_path not in expected_hashes:
                raise ValueError("Label evaluation path is not covered by the audit")
            rows.append(dict(id=item["id"], split=split, x1=float(x[0]), x2=float(x[1]),
                             x1_hex=float(x[0]).hex(), x2_hex=float(x[1]).hex(),
                             L1_um=float(sides[0]), L2_um=float(sides[1]),
                             lower_edge_GHz=lower, upper_edge_GHz=upper, gap_GHz=gap, mid_GHz=mid,
                             cutoff=item["cutoff"], elapsed_seconds=item["elapsed_seconds"],
                             evaluation_key=item["evaluation_key"], evaluation_path=str(evaluation_path),
                             labels_source_path=str(path)))
    return rows


def case_time(case):
    """Use full saved solver work when uninterrupted latency is unavailable."""
    fresh = case["timing_is_uninterrupted_fresh_case"]
    value = case["latency_seconds"] if fresh else case["recorded_unique_solver_seconds"]
    if value is None or not np.isfinite(value) or value < 0:
        raise ValueError("A completed case requires nonnegative recorded timing")
    return float(value), bool(fresh)


def validate_summary(summary):
    if summary.get("status") != "verified_complete" or summary.get("physics_executed") is not False:
        raise ValueError("Only a completed independent read-only audit may be reported")
    if float(summary["acceptance_tolerance_GHz"]) != 0.05:
        raise ValueError("The frozen 0.05 GHz acceptance tolerance changed")
    cases, pairs, rows = summary["cases"], summary["pairs"], summary["holdout"]["rows"]
    if len(cases) != 12 or len(pairs) != 6 or len(rows) != 20:
        raise ValueError("Expected all 12 cases, six target pairs and 20 untouched test geometries")
    if len({row["id"] for row in rows}) != 20:
        raise ValueError("Test geometry identifiers must be unique")
    for pair in pairs:
        expected = pair["both_success"] and all(pair[arm]["timing_is_uninterrupted_fresh_case"] for arm in ARMS)
        if pair["eligible_for_speed_comparison"] is not expected:
            raise ValueError("Speed eligibility must require successful fresh uninterrupted paired cases")
        if not expected and pair["speedup_baseline_over_improved"] is not None:
            raise ValueError("Ineligible pairs must not carry speed ratios")
        for arm in ARMS:
            case_time(pair[arm])
    for row in rows:
        if not np.isfinite(row["actual_gap_GHz"]):
            raise ValueError("Test observations must be finite")
        for arm in ARMS:
            prediction = row["predictions"][arm]
            pred, err = prediction["prediction_GHz"], prediction["error_GHz"]
            if (pred is None) != (err is None):
                raise ValueError("Abstentions need null prediction and error")
            if pred is not None and (not np.isfinite(pred) or not np.isclose(
                    pred - row["actual_gap_GHz"], err, rtol=0, atol=1e-10)):
                raise ValueError("Signed test residual must equal prediction minus observation")


def verdict(summary):
    comp = summary["comparison"]
    before, after = comp["baseline_successes"], comp["improved_successes"]
    eligible, ratio = comp["eligible_speed_pairs"], comp["median_speedup"]
    if after < before:
        return (f"The candidate atlas returned fewer verified matches ({after}/6 versus {before}/6). "
                "Timing improvements on a successful subset do not establish a better replacement.")
    if eligible and ratio is not None and ratio > 1:
        return (f"The candidate atlas matched {after}/6 targets; the current atlas matched {before}/6. "
                f"Across {eligible} pairs with two successful fresh uninterrupted runs, the median "
                f"current/candidate latency ratio was {ratio:.3f}×. This is a result for the six tested targets, "
                "not a general speed guarantee.")
    if eligible and ratio is not None:
        return (f"The candidate atlas matched {after}/6 targets; the current atlas matched {before}/6. "
                f"The median eligible latency ratio was {ratio:.3f}×, so this pilot did not demonstrate "
                "a median latency improvement.")
    return (f"The candidate atlas matched {after}/6 targets; the current atlas matched {before}/6. "
            "No target pair satisfies all criteria for a fresh paired speed comparison.")


def render_report(summary):
    tolerance = summary["acceptance_tolerance_GHz"]
    comp, cost, holdout = summary["comparison"], summary["cost"], summary["holdout"]
    rows = sorted(holdout["rows"], key=lambda row: row["id"])
    boundary_count = sum(str(row["role"]).startswith("boundary") for row in rows)
    lines = [
        "# Forty-geometry atlas pilot", "", verdict(summary), "",
        f"Independent audit: **{summary['status']}**. Selected candidate: `{summary['selected_model']}`. "
        "The candidate was chosen using existing/development geometries; the 20 test labels were excluded "
        "from fitting and model selection. The internal `improved` arm is called *candidate* here because "
        "improvement must be measured.", "",
        "## Paired inverse-design results", "",
        "All six targets and all outcomes are retained. Each arm uses the same bounded search and "
        "unchanged-geometry M25 verification. Speedup is current latency divided by candidate latency; "
        "values above one favor the candidate.", "",
        "|Target gap GHz|Current outcome|Candidate outcome|M20 calls current → candidate|Current min|Candidate min|Eligible speedup|",
        "|---|---|---|---|---|---|---|",
    ]
    for pair in sorted(summary["pairs"], key=lambda row: row["target_index"]):
        old, new = pair["baseline"], pair["improved"]
        times = [minutes(case_time(case)[0]) + ("" if case_time(case)[1] else "†") for case in (old, new)]
        ratio = pair["speedup_baseline_over_improved"]
        ratio_text = "—" if ratio is None else f"{ratio:.3f}×"
        lines.append(f"|{pair['target_gap_GHz']:g}|{old['outcome']}|{new['outcome']}|"
                     f"{old['total_M20_calls']} → {new['total_M20_calls']}|{times[0]}|{times[1]}|{ratio_text}|")
    lines += ["", "† For a resumed case, this cell shows cumulative unique solver work, not full wall-clock latency. "
              "Such cases are excluded from speed ratios. Unmarked times include proposal, search and final M25 verification. "
              "Failed attempts remain visible; a local nonmatch does not prove physical infeasibility.", "",
              f"Eligible pairs: **{comp['eligible_speed_pairs']}/{comp['paired_target_count']}**. "
              f"Aggregate eligible current/candidate latency ratio: **{number(comp['aggregate_speedup'])}×**. "
              f"Total M20 search calls across all cases: **{comp['baseline_total_M20_calls']} → "
              f"{comp['improved_total_M20_calls']}**.", "",
              "![Paired inverse benchmark](paired_inverse_benchmark.png)", "",
              "## Preserved physical acceptance", "",
              f"The final tolerance remains **{tolerance:g} GHz**. Acceptance requires a matched search, "
              "|G25 − target| ≤ tolerance, and |G20 − target| + |G25 − G20| ≤ tolerance at the same geometry. "
              "No interpolated prediction is accepted as a physical design.", "",
              "|Target GHz|Arm|M25 gap GHz|M25 absolute error GHz|M20 error + cutoff change GHz|Guard passes|Accepted|",
              "|---|---|---|---|---|---|---|"]
    for case in sorted(summary["cases"], key=lambda row: (row["target_index"], ARMS.index(row["arm"]))):
        lines.append(f"|{case['target_gap_GHz']:g}|{LABELS[case['arm']]}|{number(case['gap_M25_GHz'],6)}|"
                     f"{number(case['error_M25_GHz'],6)}|{number(case['error_plus_refinement_GHz'],6)}|"
                     f"{case['passes_empirical_refinement_guard']}|{case['success']}|")
    lines += ["", "## Untouched geometry test", "",
              f"Twenty held-out whole geometries: {20-boundary_count} interior and {boundary_count} boundary points. "
              "These are a designed spatial holdout, not random independent samples from every possible design. "
              "Errors below compare frozen predictions with M20 labels. Abstentions count as failures in the hit rate; "
              "MAE and maximum use finite predictions only.", "",
              "|Frozen predictor|Test count|Finite predictions|MAE GHz|Worst error GHz|Within 0.05 GHz|Hit rate|",
              "|---|---|---|---|---|---|---|"]
    for name in model_order(holdout["models"]):
        metrics = holdout["models"][name]["all"]
        lines.append(f"|{MODEL_LABELS.get(name,name)}|{metrics['count']}|{metrics['finite_count']}|"
                     f"{number(metrics['MAE_GHz'],6)}|{number(metrics['max_absolute_GHz'],6)}|"
                     f"{metrics['within_tolerance_count']}|{percent(metrics['fraction_within_tolerance'])}|")
    lines += ["", "The two diagnostic predictors help distinguish data augmentation from the interpolation change. "
              "They do not alter the candidate selected before test labels were read.", "",
              "|Arm|Test region|Count|MAE GHz|Worst error GHz|Hit rate|", "|---|---|---|---|---|---|"]
    for arm in ARMS:
        for region in ("interior", "boundary"):
            metrics = holdout["models"][arm][region]
            lines.append(f"|{LABELS[arm]}|{region}|{metrics['count']}|{number(metrics['MAE_GHz'],6)}|"
                         f"{number(metrics['max_absolute_GHz'],6)}|{percent(metrics['fraction_within_tolerance'])}|")
    lines += ["", "![Held-out geometry predictions](heldout_predictions.png)", "",
              "## Offline cost and refinement checks", "",
              "These are recorded solver-work totals, kept separate from online request latency. They are not "
              "automatically elapsed wall-clock duration, and do not include unrecorded fitting/plotting overhead.", "",
              "|Work|Recorded minutes|", "|---|---|"]
    for key, label in (
        ("development_M20_seconds", "20 development labels at M20"),
        ("test_M20_seconds", "20 held-out test labels at M20"),
        ("spot_M25_seconds", "Eight planned M25 spot checks"),
        ("offline_solver_seconds", "Total offline solver work"),
        ("benchmark_solver_seconds", "All-case benchmark solver work"),
        ("benchmark_fresh_latency_seconds", "Sum of uninterrupted fresh benchmark latencies"),
    ):
        lines.append(f"|{label}|{minutes(cost[key])}|")
    lines += ["", f"Largest M20/M25 change among the eight spot checks: "
              f"**{number(summary['spots']['max_cutoff_change_GHz'],6)} GHz**. "
              "Spot checks do not certify untested geometries or continuum convergence."]
    notes = cost.get("notes", [])
    if isinstance(notes, str):
        notes = [notes]
    lines += ["", *[f"- {note}" for note in notes]] if notes else []
    lines += ["", "## Scope", "",
              "All responses are signed gaps on the existing sampled k-path for the fixed para L1/L2 geometry. "
              "This experiment does not establish a full-Brillouin-zone gap, unique inverse, fabrication robustness, "
              "or assembled-device transmission/energy performance. No production atlas is replaced by this report."]
    interpretations = summary.get("interpretation", [])
    if interpretations:
        lines += ["", *[f"- {item}" for item in interpretations]]
    lines += ["", "## Held-out records", "",
              "Signed error = prediction − M20 observation. Missing predictions are explicit abstentions.", "",
              "|Geometry|Region|Observed gap GHz|Current prediction GHz|Current error GHz|Candidate prediction GHz|Candidate error GHz|",
              "|---|---|---|---|---|---|---|"]
    for row in rows:
        old, new = row["predictions"]["baseline"], row["predictions"]["improved"]
        lines.append(f"|{row['id']}|{row['role']}|{number(row['actual_gap_GHz'],6)}|"
                     f"{number(old['prediction_GHz'],6)}|{number(old['error_GHz'],6)}|"
                     f"{number(new['prediction_GHz'],6)}|{number(new['error_GHz'],6)}|")
    lines += ["", "## Reusable data exports", "",
              "- [heldout_predictions.csv](heldout_predictions.csv): all 20 reserved test geometries, observed gaps, "
              "each frozen predictor's signed residual, and explicit abstention flags. Blank prediction/error cells mean abstention.",
              "- [combined40geometry_labels.csv](combined40geometry_labels.csv): 20 development and 20 test geometries, "
              "full-precision normalized/physical coordinates, band edges, signed gap, midpoint, and source provenance. "
              "Keep the split column intact: test labels remain excluded from model fitting and selection.", "",
              "The audit summary and report_artifacts.json retain source and artifact hashes. "
              "Rendering this report runs no physics.", ""]
    return "\n".join(lines)


def plot_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 190,
        "text.color": "#172b4d", "axes.labelcolor": "#334155",
        "xtick.color": "#475569", "ytick.color": "#475569",
        "svg.fonttype": "none", "svg.hashsalt": "atlas-pilot-report-v1",
    })


def save_figure(fig, out, stem):
    for extension in ("png", "svg"):
        metadata = {"Date": None} if extension == "svg" else {}
        fig.savefig(out / f"{stem}.{extension}", bbox_inches="tight", pad_inches=0.18, metadata=metadata)
    plt.close(fig)


def plot_benchmark(summary, out):
    pairs = sorted(summary["pairs"], key=lambda row: row["target_index"])
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0))
    x = np.arange(len(pairs))
    for arm_index, arm in enumerate(ARMS):
        cases = [pair[arm] for pair in pairs]
        offset = (arm_index - 0.5) * 0.36
        timing = np.array([case_time(case)[0] / 60 for case in cases])
        calls = np.array([case["total_M20_calls"] for case in cases])
        for ax, values, decimals in ((axes[0], timing, 1), (axes[1], calls, 0)):
            bars = ax.bar(x + offset, values, width=0.34, color=COLORS[arm], label=LABELS[arm], zorder=3)
            for bar, value, case in zip(bars, values, cases):
                suffix = "" if case["timing_is_uninterrupted_fresh_case"] else "†"
                if not case["success"]:
                    bar.set_hatch("///")
                    bar.set_edgecolor("#b91c1c")
                    bar.set_linewidth(1.2)
                    suffix += " ×"
                ax.annotate(f"{value:.{decimals}f}{suffix}",
                            (bar.get_x() + bar.get_width()/2, bar.get_height()),
                            xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8)
            ax.set_xticks(x, [f"{pair['target_gap_GHz']:g}" for pair in pairs])
            ax.set_xlabel("Requested signed path gap (GHz)")
            ax.set_ylim(0, max(ax.get_ylim()[1], float(values.max())*1.24 + 0.3))
            ax.grid(axis="y", color="#e2e8f0", linewidth=0.8, zorder=0)
    axes[0].set_title("Time including final physics verification")
    axes[0].set_ylabel("Minutes per case")
    axes[1].set_title("M20 search calls; one final M25 check per arm")
    axes[1].set_ylabel("M20 search calls")
    handles = [Patch(facecolor=COLORS[arm], label=LABELS[arm]) for arm in ARMS]
    handles += [Patch(facecolor="white", edgecolor="#b91c1c", hatch="///", label="× Acceptance failed")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.12), ncol=3, frameon=False)
    fig.suptitle("Paired inverse-design benchmark · all six targets", fontsize=18, weight="bold", y=0.98)
    fig.text(0.5, 0.055, "Fresh pairs use end-to-end case latency. † Resumed cases show unique solver work and are excluded from speed ratios.",
             ha="center", fontsize=9, color="#475569")
    fig.text(0.5, 0.02, "Both arms retain the 0.05 GHz M25 tolerance and empirical refinement guard. Local nonmatches remain visible.",
             ha="center", fontsize=9, color="#475569")
    fig.subplots_adjust(left=0.07, right=0.975, top=0.83, bottom=0.28, wspace=0.22)
    save_figure(fig, out, "paired_inverse_benchmark")


def plot_holdout(summary, out):
    rows = sorted(summary["holdout"]["rows"], key=lambda row: row["id"])
    tolerance = summary["acceptance_tolerance_GHz"]
    actual = np.array([row["actual_gap_GHz"] for row in rows])
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.1))
    finite_predictions, errors_all = [], []
    for index, arm in enumerate(ARMS):
        predictions = np.array([np.nan if row["predictions"][arm]["prediction_GHz"] is None else
                                row["predictions"][arm]["prediction_GHz"] for row in rows])
        errors = predictions - actual
        finite = np.isfinite(predictions)
        finite_predictions.extend(predictions[finite])
        errors_all.extend(errors[finite])
        marker = "o" if arm == "baseline" else "D"
        axes[0].scatter(actual[finite], predictions[finite], c=COLORS[arm], marker=marker,
                        s=36, alpha=0.85, label=LABELS[arm], edgecolors="white", linewidths=0.5, zorder=3)
        axes[1].scatter(np.arange(len(rows))[finite] + (index-0.5)*0.17, errors[finite],
                        c=COLORS[arm], marker=marker, s=31, label=LABELS[arm], zorder=3)
        for missing in np.flatnonzero(~finite):
            axes[1].annotate("NA", (missing+(index-0.5)*0.17, 0), xytext=(0, 7+index*10),
                             textcoords="offset points", ha="center", color=COLORS[arm], fontsize=7)
    values = np.r_[actual, finite_predictions]
    padding = max(float(np.ptp(values))*0.06, 0.2)
    limits = [float(values.min())-padding, float(values.max())+padding]
    axes[0].plot(limits, limits, color="#111827", linewidth=1, label="Exact prediction", zorder=1)
    axes[0].set_xlim(limits)
    axes[0].set_ylim(limits)
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_xlabel("Observed M20 signed gap (GHz)")
    axes[0].set_ylabel("Frozen prediction (GHz)")
    axes[0].set_title("Predictions at 20 untouched geometries")
    axes[0].legend(loc="best", frameon=False, fontsize=9)
    axes[1].axhspan(-tolerance, tolerance, color="#d9f0e7", zorder=0)
    axes[1].axhline(0, color="#64748b", linewidth=0.8)
    for sign in (-1, 1):
        axes[1].axhline(sign*tolerance, color="#228267", linestyle="--", linewidth=1)
    symlog = bool(errors_all and max(abs(value) for value in errors_all) > 20*tolerance)
    if symlog:
        axes[1].set_yscale("symlog", linthresh=tolerance, linscale=1)
    residual_limit = max([tolerance] + [abs(value) for value in errors_all]) * (1.6 if symlog else 1.2)
    axes[1].set_ylim(-residual_limit, residual_limit)
    axes[1].set_xticks(range(len(rows)), [row["id"] for row in rows], rotation=60, ha="right", fontsize=8)
    axes[1].set_xlim(-0.6, len(rows)-0.4)
    axes[1].set_xlabel("Reserved test geometry")
    axes[1].set_ylabel("Prediction − observation (GHz)" + (" · symlog scale" if symlog else ""))
    axes[1].set_title("Signed residuals · shaded band is ±0.05 GHz")
    axes[1].grid(axis="y", color="#e2e8f0", linewidth=0.6, zorder=0)
    fig.suptitle("Frozen atlas predictions on the geometry holdout", fontsize=18, weight="bold", y=0.98)
    metric_text = []
    for arm in ARMS:
        metric = summary["holdout"]["models"][arm]["all"]
        metric_text.append(f"{LABELS[arm]}: MAE {number(metric['MAE_GHz'],4)} GHz; "
                           f"max {number(metric['max_absolute_GHz'],4)} GHz; "
                           f"within tolerance {metric['within_tolerance_count']}/{metric['count']}")
    fig.text(0.5, 0.12, "\n".join(metric_text), ha="center", fontsize=10, color="#334155", linespacing=1.6)
    fig.text(0.5, 0.025, "Test labels were excluded from model selection. Prediction errors are separate from solver-verified inverse acceptance; NA means abstention.",
             ha="center", fontsize=9, color="#475569")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.31, wspace=0.28)
    save_figure(fig, out, "heldout_predictions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--labels-dir", type=Path, help="Audited development/test label directory; defaults to the summary's parent")
    parser.add_argument("--replace-derived", action="store_true", help="Replace this renderer's named output files only")
    args = parser.parse_args()
    summary_path, out = args.summary.resolve(), args.outdir.resolve()
    summary_hash = file_hash(summary_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    validate_summary(summary)
    verify_hashes(summary["source_snapshot_hashes"])
    labels_dir = args.labels_dir.resolve() if args.labels_dir else summary_path.parent
    label_rows = combined_label_rows(summary, labels_dir)
    prediction_rows = prediction_export_rows(summary)
    if not args.replace_derived and any((out / name).exists() for name in ARTIFACT_NAMES):
        raise ValueError("Derived report already exists; use a new directory or --replace-derived")
    out.mkdir(parents=True, exist_ok=True)
    plot_style()
    plot_benchmark(summary, out)
    plot_holdout(summary, out)
    save_csv(out / "heldout_predictions.csv", prediction_rows)
    save_csv(out / "combined40geometry_labels.csv", label_rows)
    (out / "PILOT_REPORT.md").write_text(render_report(summary), encoding="utf-8")
    verify_hashes(summary["source_snapshot_hashes"])
    if file_hash(summary_path) != summary_hash:
        raise ValueError("Audit summary changed during rendering")
    receipt = dict(physics_executed=False, summary=str(summary_path), summary_sha256=summary_hash,
                   renderer_sha256=file_hash(__file__),
                   artifacts={name: file_hash(out/name) for name in ARTIFACT_NAMES if name != "report_artifacts.json"})
    (out / "report_artifacts.json").write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(dict(output=str(out), status="rendered", verdict=verdict(summary), **receipt), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
