#!/usr/bin/env python3
"""Plot stable neural multitask sharing modes for the six core pathogens."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Editable text and publication-scale typography.
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 7
plt.rcParams["axes.labelsize"] = 7
plt.rcParams["axes.titlesize"] = 8
plt.rcParams["xtick.labelsize"] = 6.5
plt.rcParams["ytick.labelsize"] = 6.5
plt.rcParams["legend.fontsize"] = 6.2
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["legend.frameon"] = False

ROOT = Path(__file__).resolve().parents[4]
SOURCE_CSV = (
    ROOT
    / "docs"
    / "multitask_rate_mae"
    / "snapshots"
    / "six"
    / "nn_sharing_mask_own.csv"
)
OUT_DIR = Path(__file__).resolve().parent
OUT_STEM = OUT_DIR / "fig_neural_multitask_modes_six"

PATHOGENS = ["IFV", "RSV", "HRV", "HAdV", "HMPV", "HPIV"]
METHODS = ["Hard share", "Kendall", "Staged", "Contrastive"]
DISPLAY_LABELS = {
    "Hard share": "Shared network",
    "Kendall": "Adaptive weighting",
    "Staged": "Two-stage training",
    "Contrastive": "Similarity-guided training",
}
MAE_COLUMNS = {
    "Hard share": "mae_nn_hard_share",
    "Kendall": "mae_nn_kendall",
    "Staged": "mae_nn_staged_city_path",
    "Contrastive": "mae_nn_contrastive",
}
COLORS = {
    "Hard share": "#1B5A96",
    "Kendall": "#6F9FD0",
    "Staged": "#3E8E8E",
    "Contrastive": "#E28E2C",
}


def load_source_data() -> pd.DataFrame:
    source = pd.read_csv(SOURCE_CSV)
    source = source[source["mask"].eq("mask_own")].copy()
    source = source.set_index("target").loc[PATHOGENS].reset_index()
    if len(source) != len(PATHOGENS):
        raise ValueError("The source snapshot does not contain all six core pathogens.")
    return source


def pathogen_lifts(source: pd.DataFrame) -> dict[str, np.ndarray]:
    own = source["mae_nn_own"].to_numpy(dtype=float)
    return {
        method: (own - source[column].to_numpy(dtype=float)) / own * 100
        for method, column in MAE_COLUMNS.items()
    }


def mean_mae(source: pd.DataFrame) -> dict[str, float]:
    means = {
        method: float(source[column].mean())
        for method, column in MAE_COLUMNS.items()
    }
    means["Own"] = float(source["mae_nn_own"].mean())
    return means


def mean_lifts(source: pd.DataFrame) -> dict[str, float]:
    return {
        method: float(values.mean())
        for method, values in pathogen_lifts(source).items()
    }


def draw_pathogen_lifts(ax: plt.Axes, source: pd.DataFrame) -> None:
    lifts = pathogen_lifts(source)
    x = np.arange(len(PATHOGENS), dtype=float)
    width = 0.18
    offsets = (np.arange(len(METHODS)) - (len(METHODS) - 1) / 2) * width

    for offset, method in zip(offsets, METHODS):
        ax.bar(
            x + offset,
            lifts[method],
            width=width,
            color=COLORS[method],
            edgecolor="white",
            linewidth=0.45,
            label=DISPLAY_LABELS[method],
            zorder=3,
        )

    ax.axhline(0, color="#333333", linewidth=0.8, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(PATHOGENS)
    ax.set_ylim(-8, 16)
    ax.set_yticks(np.arange(-5, 16, 5))
    ax.set_ylabel("MAE improvement versus Own (%)")
    ax.set_title("Pathogen-specific benefit of parameter sharing", loc="left", pad=7, fontweight="bold")
    ax.text(
        -0.08,
        1.04,
        "a",
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def draw_mean_lift(ax: plt.Axes, source: pd.DataFrame) -> None:
    lifts = mean_lifts(source)
    best_method = max(METHODS, key=lambda method: lifts[method])
    x = np.arange(len(METHODS), dtype=float)
    bars = ax.bar(
        x,
        [lifts[method] for method in METHODS],
        width=0.68,
        color=[COLORS[method] for method in METHODS],
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
    )
    for bar, method in zip(bars, METHODS):
        value = lifts[method]
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            max(bar.get_height(), 0) + 0.12,
            f"{value:+0.1f}%",
            ha="center",
            va="bottom",
            fontsize=6,
            fontweight="bold" if method == best_method else "normal",
        )

    ax.axhline(0, color="#333333", linewidth=0.8, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            "Shared\nnetwork",
            "Adaptive\nweighting",
            "Two-stage\ntraining",
            "Similarity-\nguided",
        ],
    )
    ax.set_ylim(-0.5, 6.0)
    ax.set_yticks(np.arange(0, 6.1, 1))
    ax.set_ylabel("Mean MAE improvement vs Own (%)")
    ax.set_title("Mean improvement", loc="left", pad=7, fontweight="bold")
    ax.text(
        -0.15,
        1.04,
        "b",
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def export_source_data(source: pd.DataFrame) -> None:
    lifts = pathogen_lifts(source)
    means = mean_mae(source)
    average_lifts = mean_lifts(source)
    rows: list[dict[str, object]] = []
    for pathogen_index, pathogen in enumerate(PATHOGENS):
        for method in ["Own", *METHODS]:
            rows.append(
                {
                    "pathogen": pathogen,
                    "method": method,
                    "test_mae": (
                        source.loc[pathogen_index, "mae_nn_own"]
                        if method == "Own"
                        else source.loc[pathogen_index, MAE_COLUMNS[method]]
                    ),
                    "lift_vs_own_pct": (
                        0.0 if method == "Own" else lifts[method][pathogen_index]
                    ),
                    "n_test": int(source.loc[pathogen_index, "n_test"]),
                    "mask": "mask_own",
                }
            )
    for method in ["Own", *METHODS]:
        rows.append(
            {
                "pathogen": "Mean",
                "method": method,
                "test_mae": means[method],
                "lift_vs_own_pct": (
                    0.0 if method == "Own" else average_lifts[method]
                ),
                "n_test": np.nan,
                "mask": "mask_own",
            }
        )
    pd.DataFrame(rows).to_csv(
        OUT_DIR / "fig_neural_multitask_modes_six_source_data.csv",
        index=False,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tiff",
        action="store_true",
        help="Also export a 600-dpi TIFF file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = load_source_data()
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.55),
        gridspec_kw={"width_ratios": [1.9, 1.0], "wspace": 0.28},
    )
    draw_pathogen_lifts(axes[0], source)
    draw_mean_lift(axes[1], source)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.12),
        columnspacing=1.25,
        handlelength=1.8,
    )
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.30, top=0.91)

    export_source_data(source)
    fig.savefig(OUT_STEM.with_suffix(".svg"))
    fig.savefig(OUT_STEM.with_suffix(".pdf"))
    if args.tiff:
        fig.savefig(OUT_STEM.with_suffix(".tiff"), dpi=600)
    fig.savefig(OUT_STEM.with_suffix(".png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
