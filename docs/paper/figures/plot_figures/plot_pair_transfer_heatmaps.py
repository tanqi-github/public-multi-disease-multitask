#!/usr/bin/env python3
"""Plot directed pathogen and city pair-transfer heatmaps."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 8,
        "xtick.labelsize": 6.3,
        "ytick.labelsize": 6.3,
        "axes.linewidth": 0.8,
    }
)

ROOT = Path(__file__).resolve().parents[4]
SOURCE_MD = ROOT / "docs" / "multitask_pair_transfer.md"
OUT_STEM = Path(__file__).resolve().parent / "fig_pair_transfer_heatmaps"

PATHOGENS = ["IFV", "RSV", "HRV", "HAdV", "HMPV", "HPIV", "HBoV", "HCoV"]
CITIES = ["beijing", "shanghai", "guangzhou", "chongqing", "wuhan"]
CITY_LABELS = ["Beijing", "Shanghai", "Guangzhou", "Chongqing", "Wuhan"]

# Shared manuscript palette: warm orange denotes negative transfer, a narrow
# near-white band denotes little change, and teal/blue denotes improvement.
NEGATIVE = "#D78532"
NEGATIVE_LIGHT = "#E8B777"
NEUTRAL = "#FAFAF7"
POSITIVE_LIGHT = "#78B6B1"
POSITIVE = "#1B5A96"
MISSING = "#EEF0F1"
OUTLINE = "#526F82"


def transfer_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "manuscript_orange_teal",
        [
            (0.00, NEGATIVE),
            (0.28, NEGATIVE_LIGHT),
            (0.48, "#F7EEDF"),
            (0.50, NEUTRAL),
            (0.52, "#E7F1EF"),
            (0.72, POSITIVE_LIGHT),
            (1.00, POSITIVE),
        ],
    )


def parse_markdown_matrix(
    text: str, labels: list[str], *, table_index: int = 0
) -> pd.DataFrame:
    """Extract the first target-by-partner Markdown table in a section."""
    lines = text.splitlines()
    header_indices = [
        index
        for index, line in enumerate(lines)
        if line.strip().startswith("| target \\ partner")
    ]
    header_index = header_indices[table_index]
    rows: dict[str, list[float]] = {}
    for line in lines[header_index + 2 :]:
        if not line.strip().startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        target = cells[0]
        values = [
            np.nan if value in {"—", "--"} else float(value.replace("−", "-"))
            for value in cells[1:]
        ]
        rows[target] = values

    matrix = pd.DataFrame.from_dict(rows, orient="index", columns=labels)
    matrix = matrix.reindex(index=labels, columns=labels)
    if matrix.shape != (len(labels), len(labels)) or matrix.isna().sum().sum() != len(
        labels
    ):
        raise ValueError(f"Could not parse a complete matrix for {section_heading}.")
    return matrix


def load_source_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    text = SOURCE_MD.read_text(encoding="utf-8")
    city_section = text.split("## 1. 城市有向互助", maxsplit=1)[1].split(
        "## 2. 病毒有向互助", maxsplit=1
    )[0]
    pathogen_section = text.split("## 2. 病毒有向互助", maxsplit=1)[1]
    # Each source section contains the historical all-mode summary first and
    # the retained-strategy mean second. Manuscript outputs use the latter.
    city = parse_markdown_matrix(city_section, CITIES, table_index=1)
    pathogen = parse_markdown_matrix(pathogen_section, PATHOGENS, table_index=1)
    return pathogen, city


def draw_heatmap(
    ax: plt.Axes,
    matrix: pd.DataFrame,
    labels: list[str],
    title: str,
    panel_label: str,
    norm: TwoSlopeNorm,
    *,
    outline_core_six: bool = False,
) -> plt.AxesImage:
    cmap = transfer_cmap()
    cmap.set_bad(MISSING)
    values = 100 * matrix.to_numpy(dtype=float)
    image = ax.imshow(values, cmap=cmap, norm=norm, interpolation="none")

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticklabels(labels)
    ax.set_ylabel("Target")
    ax.set_xlabel("Co-training partner")
    ax.set_title(title, loc="left", pad=8, fontweight="bold")
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)

    for row in range(len(labels)):
        for column in range(len(labels)):
            value = values[row, column]
            if np.isnan(value):
                label = "—"
                color = "#666666"
            else:
                label = f"{value:.1f}"
                red, green, blue, _ = cmap(norm(value))
                luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
                color = "white" if luminance < 0.52 else "#222222"
            ax.text(
                column,
                row,
                label,
                ha="center",
                va="center",
                fontsize=5.5 if len(labels) > 5 else 6,
                color=color,
            )

    if outline_core_six:
        ax.add_patch(
            Rectangle(
                (-0.5, -0.5),
                6,
                6,
                fill=False,
                edgecolor=OUTLINE,
                linewidth=1.3,
                zorder=4,
            )
        )

    ax.text(
        -0.12,
        1.04,
        panel_label,
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    return image


def export_source_data(pathogen: pd.DataFrame, city: pd.DataFrame) -> None:
    frames = []
    for axis, matrix in (("Pathogen", pathogen), ("City", city)):
        long = (
            matrix.rename_axis(index="target", columns="partner")
            .stack(future_stack=True)
            .rename("lift_fraction")
            .reset_index()
        )
        long["axis"] = axis
        long["lift_percent"] = 100 * long["lift_fraction"]
        frames.append(long)
    pd.concat(frames, ignore_index=True)[
        ["axis", "target", "partner", "lift_fraction", "lift_percent"]
    ].to_csv(OUT_STEM.with_name(f"{OUT_STEM.name}_source_data.csv"), index=False)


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
    pathogen, city = load_source_data()
    norm = TwoSlopeNorm(vmin=-16, vcenter=0, vmax=16)
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.9),
        gridspec_kw={"width_ratios": [1.35, 0.9], "wspace": 0.34},
    )
    image = draw_heatmap(
        axes[0],
        pathogen,
        PATHOGENS,
        "Pathogen pair transfer",
        "a",
        norm,
        outline_core_six=True,
    )
    draw_heatmap(
        axes[1],
        city,
        CITY_LABELS,
        "City pair transfer",
        "b",
        norm,
    )
    colorbar_ax = fig.add_axes([0.10, 0.085, 0.78, 0.055])
    colorbar = fig.colorbar(
        image,
        cax=colorbar_ax,
        orientation="horizontal",
        ticks=[-16, -8, 0, 8, 16],
    )
    colorbar.set_label(
        "Mean test-MAE improvement across four sharing strategies (%)"
    )
    colorbar.outline.set_linewidth(0.6)
    fig.subplots_adjust(left=0.10, right=0.985, top=0.90, bottom=0.31)

    export_source_data(pathogen, city)
    fig.savefig(OUT_STEM.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(OUT_STEM.with_suffix(".pdf"), bbox_inches="tight")
    if args.tiff:
        fig.savefig(OUT_STEM.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    fig.savefig(OUT_STEM.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
