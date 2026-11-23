#!/usr/bin/env python3
"""Plot sequential transfer using positive-count weighting for new cities."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.offsetbox import AnnotationBbox, TextArea

# Figure contract:
# Core conclusion: sequential transfer consistently helps new pathogens and
# positive-count weighting reveals burden-aligned gains in new cities.
# Archetype: two-panel quantitative comparison with a shared percentage scale.
# Output: editable SVG/PDF, PNG preview and source-data CSV. TIFF export remains
# available through Matplotlib when explicitly requested, but is not routine.
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 8,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.1,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
)

ROOT = Path(__file__).resolve().parents[4]
PATHOGEN_CSV = (
    ROOT
    / "docs"
    / "multitask_rate_mae"
    / "snapshots"
    / "transfer_6to2"
    / "transfer_6to2_by_target_method.csv"
)
PATHOGEN_PAIR_SUMMARY_CSV = (
    ROOT
    / "docs"
    / "multitask_rate_mae"
    / "snapshots"
    / "transfer_6to2_pair_analysis"
    / "target_method_summary.csv"
)
CITY_POSWEIGHT_CSV = (
    ROOT
    / "docs"
    / "multitask_rate_mae"
    / "snapshots"
    / "transfer_5toN_city_six_positive_weighted"
    / "city_method_equal_vs_posweight.csv"
)
OUT_STEM = Path(__file__).resolve().parent / "fig_transfer_adaptation_six_posweight"

METHOD_ORDER = ["M1", "M2", "M3", "M4", "B1", "B2"]
METHOD_LABELS = {
    "M1": "M1 Freeze",
    "M2": "M2 Fine-tune",
    "M3": "M3 Staged",
    "M4": "M4 Informed init.",
    "B1": "B1 Scratch +1",
    "B2": "B2 Scratch all",
}
COLORS = {
    "M1": "#1B5A96",
    "M2": "#3E8E8E",
    "M3": "#E28E2C",
    "M4": "#9A4D8E",
    "B1": "#4D4D4D",
    "B2": "#969696",
}
MARKERS = {
    "M1": "o",
    "M2": "s",
    "M3": "^",
    "M4": "D",
    "B1": "X",
    "B2": "v",
}
PATHOGEN_ORDER = ["HBoV", "HCoV"]
CITY_ORDER = ["hangzhou", "lanzhou", "kunming", "jinan"]


def method_code(raw_method: str) -> str:
    return raw_method.split("_", maxsplit=1)[0]


def load_arm(path: Path, arm: str, target_column: str) -> pd.DataFrame:
    data = pd.read_csv(path).rename(columns={target_column: "target"})
    data["arm"] = arm
    data["method_code"] = data["method"].map(method_code)
    data = data[data["method_code"].isin(METHOD_ORDER)].copy()
    data["lift_percent"] = 100 * data["lift_vs_own"]
    return data


def load_city_posweight(path: Path) -> pd.DataFrame:
    """Load the positive-count-weighted new-city aggregation."""
    data = pd.read_csv(path, encoding="utf-8-sig")
    data = data[data["method"].map(method_code).isin(METHOD_ORDER)].copy()
    data["arm"] = "New city"
    data["target"] = data["city"]
    data["method_code"] = data["method"].map(method_code)
    data["family"] = data["method_family"].map(
        {"sequential_transfer": "transfer", "scratch_baseline": "baseline"}
    )
    data["n_test"] = data["n_pairs"]
    data["mae"] = data["mae_method_posweight"]
    data["mae_own"] = data["mae_own_posweight"]
    data["lift_vs_own"] = data["lift_posweight"]
    data["lift_percent"] = data["lift_posweight_percent"]
    data["mean_loss_diff"] = data["mean_loss_diff_posweight"]
    data["mean_loss_diff_ci95_low"] = data["ci95_low_posweight"]
    data["mean_loss_diff_ci95_high"] = data["ci95_high_posweight"]
    data["paired_ci_supported"] = data["mean_loss_diff_ci95_low"] > 0
    data["paired_ci_negative"] = data["mean_loss_diff_ci95_high"] < 0
    return data


def load_source_data() -> pd.DataFrame:
    pathogen = load_arm(PATHOGEN_CSV, "New pathogen", "target")
    city = load_city_posweight(CITY_POSWEIGHT_CSV)

    pathogen_pair_summary = pd.read_csv(PATHOGEN_PAIR_SUMMARY_CSV)
    pathogen_pair_summary["method_code"] = pathogen_pair_summary["method"].map(
        method_code
    )
    pathogen_pair_summary["paired_ci_supported"] = (
        pathogen_pair_summary["mean_loss_diff_ci95_low"] > 0
    )
    pathogen_pair_summary["paired_ci_negative"] = (
        pathogen_pair_summary["mean_loss_diff_ci95_high"] < 0
    )
    pathogen_pair_columns = [
        "target",
        "method_code",
        "mean_loss_diff",
        "mean_loss_diff_ci95_low",
        "mean_loss_diff_ci95_high",
        "paired_ci_supported",
        "paired_ci_negative",
    ]
    pathogen = pathogen.merge(
        pathogen_pair_summary[pathogen_pair_columns],
        on=["target", "method_code"],
        how="left",
        validate="one_to_one",
    )

    source = pd.concat([pathogen, city], ignore_index=True)
    source["paired_ci_supported"] = source["paired_ci_supported"].eq(True)
    source["paired_ci_negative"] = source["paired_ci_negative"].eq(True)
    expected = (len(PATHOGEN_ORDER) + len(CITY_ORDER)) * len(METHOD_ORDER)
    if len(source) != expected:
        raise ValueError(f"Expected {expected} plotted rows, found {len(source)}.")
    source["best_transfer"] = False
    for (arm, target), group in source[source["family"].eq("transfer")].groupby(
        ["arm", "target"]
    ):
        best_index = group["lift_percent"].idxmax()
        source.loc[best_index, "best_transfer"] = True
    return source


def draw_arm(
    ax: plt.Axes,
    source: pd.DataFrame,
    arm: str,
    target_order: list[str],
    title: str,
    panel_label: str,
    show_sample_size: bool = True,
    direct_label_target: str | None = None,
) -> None:
    arm_data = source[source["arm"].eq(arm)]
    base_y = dict(zip(target_order, np.arange(len(target_order))[::-1]))
    offsets = dict(zip(METHOD_ORDER, np.linspace(0.21, -0.21, len(METHOD_ORDER))))

    for method in METHOD_ORDER:
        method_data = arm_data[arm_data["method_code"].eq(method)].set_index("target")
        x = [method_data.loc[target, "lift_percent"] for target in target_order]
        y = [base_y[target] + offsets[method] for target in target_order]
        is_baseline = method.startswith("B")
        ax.scatter(
            x,
            y,
            s=27,
            marker=MARKERS[method],
            facecolors="none" if is_baseline else COLORS[method],
            edgecolors=COLORS[method] if is_baseline else "white",
            linewidths=0.9 if is_baseline else 0.45,
            alpha=0.32,
            zorder=3,
        )

        supported = [
            bool(method_data.loc[target, "paired_ci_supported"])
            for target in target_order
        ]
        supported_x = [value for value, keep in zip(x, supported) if keep]
        supported_y = [value for value, keep in zip(y, supported) if keep]
        ax.scatter(
            supported_x,
            supported_y,
            s=31,
            marker=MARKERS[method],
            facecolors="none" if is_baseline else COLORS[method],
            edgecolors="#111111",
            linewidths=1.0,
            zorder=4,
        )

        if direct_label_target is not None:
            label_x = method_data.loc[direct_label_target, "lift_percent"]
            label_y = base_y[direct_label_target] + offsets[method]
            label = METHOD_LABELS[method]
            label_on_left = method in {"M1", "M4", "B2"}
            is_best = bool(method_data.loc[direct_label_target, "best_transfer"])
            if is_best:
                # Put the method to the left and its signed result to the
                # right, keeping the marker as the visual anchor.
                for text_area, xybox, alignment in [
                    (
                        TextArea(
                            label,
                            textprops={
                                "fontsize": 5.7,
                                "fontweight": "bold",
                                "color": COLORS[method],
                            },
                        ),
                        (-7, 0),
                        (1, 0.5),
                    ),
                    (
                        TextArea(
                            f"{label_x:+.1f}%",
                            textprops={
                                "fontsize": 5.7,
                                "fontweight": "bold",
                                "color": "#111111",
                            },
                        ),
                        (7, 0),
                        (0, 0.5),
                    ),
                ]:
                    ax.add_artist(AnnotationBbox(
                        text_area,
                        (label_x, label_y),
                        xybox=xybox,
                        xycoords="data",
                        boxcoords="offset points",
                        box_alignment=alignment,
                        frameon=False,
                        annotation_clip=False,
                        zorder=5,
                    ))
                continue
            ax.annotate(
                label,
                xy=(label_x, label_y),
                # Leave enough white space for leading signs and marker edges.
                xytext=(-7 if label_on_left else 7, 0),
                textcoords="offset points",
                ha="right" if label_on_left else "left",
                va="center",
                fontsize=5.7,
                fontweight="normal",
                color=COLORS[method],
                clip_on=False,
                zorder=5,
            )

    lifts = arm_data["lift_percent"].to_numpy(float)
    x_lo = float(np.nanmin(lifts))
    x_hi = float(np.nanmax(lifts))
    # Keep 0 in view; pad right for best-transfer value labels.
    xlim_lo = min(-5.0, x_lo - 2.0)
    # Reserve enough room for signed best-value labels at the right edge.
    xlim_hi = max(22.0 if arm != "New city" else 28.0, x_hi + 9.0)

    best_rows = arm_data[arm_data["best_transfer"]]
    for row in best_rows.itertuples():
        if row.target == direct_label_target:
            continue
        y = base_y[row.target] + offsets[row.method_code]
        # Near the right edge, put the label left of the marker so it stays inside.
        label_right = row.lift_percent < xlim_hi - 4.0
        ax.annotate(
            f"{row.lift_percent:+.1f}%",
            xy=(row.lift_percent, y),
            xytext=(7 if label_right else -7, 0),
            textcoords="offset points",
            ha="left" if label_right else "right",
            va="center",
            fontsize=6,
            fontweight="bold",
            clip_on=False,
            zorder=6,
        )

    if show_sample_size:
        n_by_target = arm_data.groupby("target")["n_test"].first()
        tick_labels = [
            f"{target.title() if arm == 'New city' else target}\n($n$={int(n_by_target[target])})"
            for target in target_order
        ]
    else:
        tick_labels = [
            target.title() if arm == "New city" else target
            for target in target_order
        ]
    ax.axvline(0, color="#333333", linewidth=0.8, zorder=1)
    ax.grid(axis="x", color="#E3E3E3", linewidth=0.55, zorder=0)
    ax.set_xlim(xlim_lo, xlim_hi)
    # A 10-percentage-point cadence keeps the shared axis readable once method
    # names are directly labelled in panel a. Retain the small negative margin
    # for the zero reference line without adding a redundant -5 tick.
    tick_start = int(np.ceil(xlim_lo / 10.0) * 10)
    tick_end = int(np.floor(xlim_hi / 10.0) * 10)
    ax.set_xticks(list(range(tick_start, tick_end + 1, 10)))
    ax.set_yticks([base_y[target] for target in target_order])
    ax.set_yticklabels(tick_labels)
    ax.set_ylim(-0.55, len(target_order) - 0.45)
    ax.set_title(title, loc="left", pad=7, fontweight="bold")
    ax.text(
        -0.16,
        1.04,
        panel_label,
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def significance_handle() -> mlines.Line2D:
    return mlines.Line2D(
        [],
        [],
        linestyle="none",
        marker="o",
        markersize=5.2,
        markerfacecolor="none",
        markeredgecolor="#111111",
        markeredgewidth=1.0,
        label="Significant improvement",
    )


def export_source_data(source: pd.DataFrame, out_stem: Path) -> None:
    columns = [
        "arm",
        "target",
        "method_code",
        "method",
        "family",
        "n_test",
        "mae",
        "mae_own",
        "lift_vs_own",
        "lift_percent",
        "best_transfer",
        "mean_loss_diff",
        "mean_loss_diff_ci95_low",
        "mean_loss_diff_ci95_high",
        "paired_ci_supported",
        "paired_ci_negative",
    ]
    source[columns].to_csv(
        out_stem.with_name(f"{out_stem.name}_source_data.csv"), index=False
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hide-sample-size",
        action="store_true",
        help="Omit the n values beneath pathogen and city names.",
    )
    parser.add_argument(
        "--tiff",
        action="store_true",
        help="Also export a 600-dpi TIFF file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_stem = (
        OUT_STEM.with_name(f"{OUT_STEM.name}_no_n")
        if args.hide_sample_size
        else OUT_STEM
    )
    source = load_source_data()
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.75),
        gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.32},
    )
    draw_arm(
        axes[0],
        source,
        arm="New pathogen",
        target_order=PATHOGEN_ORDER,
        title="Adaptation to new pathogens",
        panel_label="a",
        show_sample_size=not args.hide_sample_size,
        direct_label_target="HBoV",
    )
    draw_arm(
        axes[1],
        source,
        arm="New city",
        target_order=CITY_ORDER,
        title="Adaptation to new cities (PosWeight)",
        panel_label="b",
        show_sample_size=not args.hide_sample_size,
    )
    fig.supxlabel("MAE improvement versus Own (%)", y=0.075, fontsize=7)
    fig.legend(
        handles=[significance_handle()],
        loc="lower right",
        ncol=1,
        bbox_to_anchor=(0.985, 0.075),
        handletextpad=0.45,
    )
    fig.subplots_adjust(left=0.13, right=0.985, top=0.91, bottom=0.22)

    export_source_data(source, out_stem)
    fig.savefig(out_stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    if args.tiff:
        fig.savefig(out_stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
