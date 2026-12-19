"""Render response maps and a frozen sampling plan from derived JSON only.

Uses the existing review environment's Matplotlib installation. No solver,
training, source-data mutation, or fabrication certification is performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import matplotlib.tri as mtri
import numpy as np


DATASETS = (("pwe", "Saved PWE · M20"), ("reference", "COMSOL reference · para"))
FIELD_LABELS = {
    "gap_GHz": "Signed path gap",
    "mid_GHz": "Band-edge midpoint",
    "lower_edge_GHz": "Lower edge: maxₖ f₁",
    "upper_edge_GHz": "Upper edge: minₖ f₂",
}
FOOTNOTE = (
    "Sampled k-path only; no full-zone, continuum or fabrication certification. "
    "Negative gap means band overlap."
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite_array(values, shape=None):
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)) or (shape is not None and array.shape != shape):
        raise ValueError("Malformed or nonfinite figure input")
    return array


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 12, "axes.labelsize": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#64748b", "axes.labelcolor": "#243244",
        "text.color": "#172b4d", "xtick.color": "#475569", "ytick.color": "#475569",
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "svg.fonttype": "none", "savefig.dpi": 190,
    })


def save_figure(fig, directory: Path, stem: str):
    outputs = []
    for extension in ("png", "svg"):
        path = directory / f"{stem}.{extension}"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.18)
        outputs.append({"path": str(path.resolve()), "sha256": sha256(path)})
    plt.close(fig)
    return outputs


def bounds(analysis):
    limits = finite_array(analysis["bounds_um"], (2, 2)).copy()
    if np.any(limits[:, 1] <= limits[:, 0]):
        raise ValueError("Geometry limits must increase")
    return limits


def axes_geometry(ax, limits):
    ax.set_xlim(limits[0])
    ax.set_ylim(limits[1])
    ax.set_xlabel("L1 (µm)")
    ax.set_ylabel("L2 (µm)")
    ax.set_aspect("equal", adjustable="box")


def response_maps(analysis, directory, fields, stem, title):
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 10.7))
    limits = bounds(analysis)
    # Show the whole reference grid even when its rounded labels slightly
    # extend beyond the exact physics bounds. Sampling retains exact bounds.
    for key, _ in DATASETS:
        rows = analysis["datasets"][key]["rows"]
        for dim, field in enumerate(("L1_um", "L2_um")):
            values = finite_array([row[field] for row in rows])
            limits[dim, 0] = min(limits[dim, 0], float(values.min()))
            limits[dim, 1] = max(limits[dim, 1], float(values.max()))
    for column, field in enumerate(fields):
        all_values = finite_array([
            row[field] for key, _ in DATASETS
            for row in analysis["datasets"][key]["rows"]
        ])
        low, high = float(all_values.min()), float(all_values.max())
        if high <= low:
            low, high = low - 0.5, high + 0.5
        if field == "gap_GHz" and low < 0 < high:
            norm, cmap = TwoSlopeNorm(vmin=low, vcenter=0, vmax=high), "RdBu_r"
        else:
            norm, cmap = Normalize(low, high), "viridis" if field == "gap_GHz" else "plasma"
        levels = np.linspace(low, high, 32)
        for row_index, (key, dataset_label) in enumerate(DATASETS):
            ax = axes[row_index, column]
            rows = analysis["datasets"][key]["rows"]
            x = finite_array([row["L1_um"] for row in rows])
            y = finite_array([row["L2_um"] for row in rows])
            z = finite_array([row[field] for row in rows])
            if len(rows) < 3:
                raise ValueError("At least three geometry rows are required")
            triangulation = mtri.Triangulation(x, y)
            ax.set_facecolor("#e8edf2")
            ax.tricontourf(triangulation, z, levels=levels, cmap=cmap, norm=norm)
            if field == "gap_GHz" and float(z.min()) < 0 < float(z.max()):
                ax.tricontour(triangulation, z, levels=[0], colors=["#111827"], linewidths=1.1)
            ax.scatter(x, y, s=17, c="white", edgecolors="#172b4d", linewidths=0.65, zorder=5)
            ax.set_title(f"{dataset_label} · n = {len(rows)}\n{FIELD_LABELS[field]}", pad=10)
            axes_geometry(ax, limits)
            mappable = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
            bar = fig.colorbar(mappable, ax=ax, fraction=0.046, pad=0.035)
            bar.set_label("GHz")
            if field == "gap_GHz" and low < 0 < high:
                positive_ticks = MaxNLocator(nbins=4).tick_values(0, high)
                ticks = [low, 0.0] + [float(v) for v in positive_ticks if 0 < v < high]
                ticks += [high]
                bar.set_ticks(ticks)
                bar.set_ticklabels([f"{v:.2f}" if v == low or v == high else f"{v:g}" for v in ticks])
    fig.suptitle(title, fontsize=19, weight="bold", y=0.98)
    subtitle = "Dots are saved geometries; colors are linear interpolation within each dataset’s convex hull."
    if "gap_GHz" in fields:
        subtitle += " Black contour: gap = 0."
    fig.text(0.5, 0.934, subtitle,
             ha="center", fontsize=10, color="#475569")
    fig.text(0.5, 0.026, FOOTNOTE, ha="center", fontsize=9, color="#475569")
    fig.subplots_adjust(left=0.075, right=0.94, top=0.88, bottom=0.085, hspace=0.35, wspace=0.35)
    return save_figure(fig, directory, stem)


def sampling_map(analysis, plan, directory):
    limits = bounds(analysis)
    fig, ax = plt.subplots(figsize=(11.3, 9.6))
    pwe = analysis["datasets"]["pwe"]["rows"]
    reference = analysis["datasets"]["reference"]["rows"]
    ax.scatter([r["L1_um"] for r in reference], [r["L2_um"] for r in reference],
               s=31, facecolors="none", edgecolors="#cbd5e1", linewidths=0.8,
               label=f"Reference grid ({len(reference)}; separate labels)", zorder=2)
    ax.scatter([r["L1_um"] for r in pwe], [r["L2_um"] for r in pwe],
               s=24, c="#758496", edgecolors="white", linewidths=0.5,
               label=f"Existing PWE geometry groups ({len(pwe)})", zorder=3)
    for split, color, marker, label in (
        ("development", "#d95f02", "^", "Proposed development"),
        ("test", "#0072b2", "s", "Reserved test"),
    ):
        rows = [r for r in plan["rows"] if r["split"] == split]
        ax.scatter([r["L1_um"] for r in rows], [r["L2_um"] for r in rows],
                   s=82, c=color, marker=marker, edgecolors="white", linewidths=1,
                   label=f"{label} ({len(rows)})", zorder=5)
        for row in rows:
            xx, yy = row["L1_um"], row["L2_um"]
            right_edge = xx > limits[0, 0] + 0.87 * np.ptp(limits[0])
            top_edge = yy > limits[1, 0] + 0.94 * np.ptp(limits[1])
            ax.annotate(row["id"], (xx, yy), xytext=(-6 if right_edge else 6, -10 if top_edge else 5),
                        textcoords="offset points", fontsize=8, weight="bold", color=color,
                        ha="right" if right_edge else "left", va="top" if top_edge else "bottom",
                        bbox={"facecolor": "white", "alpha": 0.76, "edgecolor": "none", "pad": 0.7},
                        zorder=6, clip_on=False)
    axes_geometry(ax, limits)
    padding = 0.02 * np.ptp(limits, axis=1)
    ax.set_xlim(limits[0, 0] - padding[0], limits[0, 1] + padding[0])
    ax.set_ylim(limits[1, 0] - padding[1], limits[1, 1] + padding[1])
    ax.add_patch(Rectangle((limits[0, 0], limits[1, 0]), np.ptp(limits[0]), np.ptp(limits[1]),
                           facecolor="none", edgecolor="#64748b", linewidth=1.0, zorder=1))
    for dim, v in ((0, limits[0]), (1, limits[1])):
        for t in (0.25, 0.5, 0.75):
            if dim == 0:
                ax.axvline(v[0] + t * np.ptp(v), color="#e2e8f0", linewidth=0.7, zorder=0)
            else:
                ax.axhline(v[0] + t * np.ptp(v), color="#e2e8f0", linewidth=0.7, zorder=0)
    ax.set_title("Forty new geometries: frozen sampling plan", fontsize=18, weight="bold", pad=26)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.105), frameon=False, ncol=2, fontsize=9.5)
    fig.text(0.5, 0.058, "Thin rectangle marks the exact allowed geometry bounds; exterior margin is for display only.",
             ha="center", fontsize=9, color="#475569")
    fig.text(0.5, 0.036, "Coordinates only: new simulation labels have not been generated. Test labels remain excluded from model development.",
             ha="center", fontsize=9, color="#475569")
    fig.subplots_adjust(left=0.12, right=0.93, top=0.89, bottom=0.20)
    return save_figure(fig, directory, "sampling_plan")


def correlation_map(analysis, directory):
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.7))
    fields = ("gap_GHz", "mid_GHz", "lower_edge_GHz", "upper_edge_GHz")
    labels = ("Signed gap", "Band-edge midpoint", "Lower edge", "Upper edge")
    for row_index, (key, dataset_label) in enumerate(DATASETS):
        for column, method in enumerate(("pearson", "spearman")):
            ax = axes[row_index, column]
            matrix = np.asarray([analysis["correlations"][key][method][field] for field in fields], dtype=float)
            if matrix.shape != (4, 2) or np.any(np.isinf(matrix)):
                raise ValueError("Correlation matrices must be 4 by 2")
            image = ax.imshow(np.ma.masked_invalid(matrix), vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
            ax.set_xticks([0, 1], ["L1", "L2"])
            ax.set_yticks(range(4), labels)
            ax.set_title(f"{dataset_label}\n{method.capitalize()} correlation", pad=12)
            for i in range(4):
                for j in range(2):
                    value = matrix[i, j]
                    ax.text(j, i, f"{value:+.3f}" if np.isfinite(value) else "undefined",
                            ha="center", va="center", fontsize=12,
                            color="white" if np.isfinite(value) and abs(value) > 0.65 else "#172b4d")
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.035, ticks=[-1, -0.5, 0, 0.5, 1])
    fig.suptitle("Geometry–response relationships", fontsize=19, weight="bold", y=0.98)
    fig.text(0.5, 0.923, "Descriptive statistics for these sampled geometries; no significance or generalization claim.",
             ha="center", fontsize=10, color="#475569")
    fig.text(0.5, 0.025, "PWE samples are nonuniform. Low correlation can hide nonlinear relationships; correlation does not establish inverse accuracy.",
             ha="center", fontsize=9, color="#475569")
    fig.subplots_adjust(left=0.17, right=0.94, top=0.85, bottom=0.085, hspace=0.48, wspace=0.65)
    return save_figure(fig, directory, "correlations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    analysis = json.loads(args.analysis.read_text(encoding="utf-8"))
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    args.outdir.mkdir(parents=True, exist_ok=True)
    style()
    outputs = []
    outputs += response_maps(analysis, args.outdir, ("gap_GHz", "mid_GHz"), "response_maps", "Unit-cell response maps")
    outputs += response_maps(analysis, args.outdir, ("lower_edge_GHz", "upper_edge_GHz"), "band_edges", "Band-edge response maps")
    outputs += sampling_map(analysis, plan, args.outdir)
    outputs += correlation_map(analysis, args.outdir)
    print(json.dumps({"physics_executed": False, "source_hashes": {
        str(args.analysis.resolve()): sha256(args.analysis),
        str(args.plan.resolve()): sha256(args.plan),
        str(Path(__file__).resolve()): sha256(Path(__file__)),
    }, "artifacts": outputs}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
