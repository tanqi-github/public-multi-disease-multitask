#!/usr/bin/env python3
"""Composite Figure 2 (monthly) + SI week-level spatiotemporal heatmaps.

Top panels import drawing helpers from ``plot_neural_multitask_modes_six.py``.
Heatmaps use week-level Own vs four-method predictions from
``scripts/export_timeseries_preds_four_nn_modes_six.py``.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec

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

OUT_DIR = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[4]
PRED_CSV = (
    ROOT
    / "output"
    / "tables"
    / "weekly"
    / "multitask_rate_mae_six"
    / "timeseries"
    / "test_predictions_own_four_nn_modes.csv"
)

_spec = importlib.util.spec_from_file_location(
    "plot_neural_multitask_modes_six",
    OUT_DIR / "plot_neural_multitask_modes_six.py",
)
_modes = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
sys.modules["plot_neural_multitask_modes_six"] = _modes
_spec.loader.exec_module(_modes)

HEATMAP_MAIN = ["IFV", "HRV", "HPIV"]
HEATMAP_SI = ["RSV", "HAdV", "HMPV"]
CITIES = ["beijing", "shanghai", "guangzhou", "chongqing", "wuhan"]
CITY_LABELS = {
    "beijing": "Beijing",
    "shanghai": "Shanghai",
    "guangzhou": "Guangzhou",
    "chongqing": "Chongqing",
    "wuhan": "Wuhan",
}
METHOD_KEYS = [
    "nn_hard_share",
    "nn_kendall",
    "nn_staged_city_path",
    "nn_contrastive",
]
DISPLAY = {
    "nn_hard_share": "Shared network",
    "nn_kendall": "Adaptive weighting",
    "nn_staged_city_path": "Two-stage training",
    "nn_contrastive": "Similarity-guided training",
}
TEAL = "#3E8E8E"
ORANGE = "#E28E2C"
MISSING = "#E8E8E8"
WEEK_INDEX = pd.date_range("2016-01-04", "2019-12-30", freq="W-MON")
MONTH_INDEX = pd.date_range("2016-01-01", "2019-12-01", freq="MS")


def load_predictions() -> pd.DataFrame:
    if not PRED_CSV.exists():
        raise FileNotFoundError(
            f"Missing week-level predictions: {PRED_CSV}\n"
            "Run: .\\.venv\\Scripts\\python.exe scripts\\export_timeseries_preds_four_nn_modes_six.py"
        )
    pred = pd.read_csv(PRED_CSV)
    pred["week"] = pd.to_datetime(pred["week"])
    pred = pred[pred["method"].isin(METHOD_KEYS)].copy()
    pred["method_display"] = pred["method"].map(DISPLAY)
    pred["month"] = pred["week"].dt.to_period("M").dt.to_timestamp()
    return pred


def monthly_four_method_mean(pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    monthly_method = (
        pred.groupby(
            ["city", "pathogen", "month", "method", "method_display"], as_index=False
        ).agg(
            monthly_method_mean_advantage=("error_advantage", "mean"),
            n_test_weeks=("error_advantage", "size"),
        )
    )
    wide = monthly_method.pivot_table(
        index=["city", "pathogen", "month"],
        columns="method",
        values="monthly_method_mean_advantage",
        aggfunc="first",
    )
    n_methods = wide.notna().sum(axis=1)
    four_mean = wide[METHOD_KEYS].mean(axis=1, skipna=False)
    four_mean = four_mean.where(n_methods.eq(len(METHOD_KEYS)))
    grid = four_mean.rename("four_method_mean_advantage").reset_index()
    grid["four_method_mean_advantage_pp"] = grid["four_method_mean_advantage"] * 100.0
    grid["n_methods_present"] = n_methods.values

    pred2 = pred.merge(
        monthly_method[
            [
                "city",
                "pathogen",
                "month",
                "method",
                "monthly_method_mean_advantage",
                "n_test_weeks",
            ]
        ],
        on=["city", "pathogen", "month", "method"],
        how="left",
    )
    pred2 = pred2.merge(
        grid[
            [
                "city",
                "pathogen",
                "month",
                "four_method_mean_advantage",
                "four_method_mean_advantage_pp",
                "n_methods_present",
            ]
        ],
        on=["city", "pathogen", "month"],
        how="left",
    )
    return pred2, grid


def weekly_four_method_mean(pred: pd.DataFrame) -> pd.DataFrame:
    wide = pred.pivot_table(
        index=["city", "pathogen", "week"],
        columns="method",
        values="error_advantage",
        aggfunc="first",
    )
    n_methods = wide.notna().sum(axis=1)
    four_mean = wide[METHOD_KEYS].mean(axis=1, skipna=False)
    four_mean = four_mean.where(n_methods.eq(len(METHOD_KEYS)))
    grid = four_mean.rename("four_method_mean_advantage").reset_index()
    grid["four_method_mean_advantage_pp"] = grid["four_method_mean_advantage"] * 100.0
    grid["n_methods_present"] = n_methods.values
    return grid


def color_limit(grid: pd.DataFrame) -> float:
    vals = grid["four_method_mean_advantage_pp"].to_numpy(float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return 1.0
    p95 = float(np.quantile(np.abs(vals), 0.95))
    for step in (0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 5.0, 7.5, 10.0):
        if p95 <= step:
            return step
    return float(np.ceil(p95 * 2) / 2)


def make_cmap() -> mcolors.Colormap:
    return mcolors.LinearSegmentedColormap.from_list(
        "teal_orange", [(0.0, ORANGE), (0.5, "#FFFFFF"), (1.0, TEAL)]
    )


def heatmap_matrix_monthly(grid: pd.DataFrame, pathogen: str) -> np.ndarray:
    mat = np.full((len(CITIES), len(MONTH_INDEX)), np.nan, dtype=float)
    sub = grid[grid["pathogen"].eq(pathogen)]
    month_index = {m: i for i, m in enumerate(MONTH_INDEX)}
    city_index = {c: i for i, c in enumerate(CITIES)}
    for r in sub.itertuples(index=False):
        if r.month not in month_index or r.city not in city_index:
            continue
        mat[city_index[r.city], month_index[r.month]] = r.four_method_mean_advantage_pp
    return mat


def heatmap_matrix_weekly(grid: pd.DataFrame, pathogen: str) -> np.ndarray:
    mat = np.full((len(CITIES), len(WEEK_INDEX)), np.nan, dtype=float)
    sub = grid[grid["pathogen"].eq(pathogen)]
    week_index = {w: i for i, w in enumerate(WEEK_INDEX)}
    city_index = {c: i for i, c in enumerate(CITIES)}
    for r in sub.itertuples(index=False):
        if r.week not in week_index or r.city not in city_index:
            continue
        mat[city_index[r.city], week_index[r.week]] = r.four_method_mean_advantage_pp
    return mat


def year_tick_positions(index: pd.DatetimeIndex) -> tuple[list[float], list[int]]:
    years = [2016, 2017, 2018, 2019]
    positions: list[float] = []
    for year in years:
        mask = index.year == year
        if not mask.any():
            positions.append(float("nan"))
            continue
        idxs = np.flatnonzero(mask)
        positions.append(float((idxs[0] + idxs[-1]) / 2.0))
    return positions, years


def year_boundaries(index: pd.DatetimeIndex) -> list[float]:
    bounds: list[float] = []
    for i in range(1, len(index)):
        if index[i].year != index[i - 1].year:
            bounds.append(i - 0.5)
    return bounds


def draw_heatmap(
    ax: plt.Axes,
    mat: np.ndarray,
    *,
    letter: str,
    pathogen: str,
    vmax: float,
    time_index: pd.DatetimeIndex,
    show_year_labels: bool,
) -> None:
    cmap = make_cmap().copy()
    cmap.set_bad(MISSING)
    masked = np.ma.masked_invalid(mat)
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    ax.imshow(
        masked,
        aspect="auto",
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
        origin="upper",
    )
    for boundary in year_boundaries(time_index):
        ax.axvline(boundary, color="#F4F4F4", linewidth=0.9, zorder=3)
    ax.set_yticks(np.arange(len(CITIES)))
    ax.set_yticklabels([CITY_LABELS[c] for c in CITIES])
    ax.set_xticks([])
    if show_year_labels:
        positions, years = year_tick_positions(time_index)
        ax.set_xticks(positions)
        ax.set_xticklabels([str(y) for y in years])
        ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, len(time_index) - 0.5)
    ax.set_title(pathogen, loc="left", pad=4, fontweight="bold")
    ax.text(
        -0.02,
        1.08,
        letter,
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold",
        ha="right",
        va="bottom",
    )
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.5)
        spine.set_color("#888888")


def export_monthly_source_csv(pred2: pd.DataFrame, path: Path) -> None:
    out = pred2.rename(
        columns={
            "prediction_method": "prediction",
            "abs_error_own": "own_absolute_error",
            "abs_error_method": "method_absolute_error",
        }
    )
    cols = [
        "city",
        "month",
        "week",
        "year",
        "pathogen",
        "method",
        "method_display",
        "observed",
        "prediction_own",
        "prediction",
        "own_absolute_error",
        "method_absolute_error",
        "error_advantage",
        "monthly_method_mean_advantage",
        "four_method_mean_advantage",
        "four_method_mean_advantage_pp",
        "n_test_weeks",
        "n_methods_present",
        "n_tested",
        "mask",
        "seed",
    ]
    out[cols].to_csv(path, index=False, encoding="utf-8-sig")


def add_colorbar(fig: plt.figure, *, vmax: float, include_top: bool) -> None:
    cmap = make_cmap()
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cax = fig.add_axes(
        [0.90, 0.12 if include_top else 0.14, 0.018, 0.42 if include_top else 0.68]
    )
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label(
        "Mean reduction in absolute error\nacross four methods (percentage points)",
        fontsize=6.2,
    )
    cbar.ax.tick_params(labelsize=6)
    fig.text(
        0.985,
        0.08 if include_top else 0.06,
        "Grey: no evaluable data",
        fontsize=5.8,
        ha="right",
        va="center",
        color="#666666",
    )


def plot_composite(
    *,
    pathogens: list[str],
    letters: list[str],
    stem: Path,
    include_top: bool,
    tiff: bool,
    resolution: str,
    grid: pd.DataFrame,
    vmax: float,
    pred2: pd.DataFrame | None = None,
) -> None:
    if resolution not in {"month", "week"}:
        raise ValueError(f"Unknown resolution: {resolution}")
    time_index = MONTH_INDEX if resolution == "month" else WEEK_INDEX
    matrix_fn = heatmap_matrix_monthly if resolution == "month" else heatmap_matrix_weekly

    if include_top:
        source = _modes.load_source_data()
        fig = plt.figure(figsize=(7.2, 8.6))
        gs = gridspec.GridSpec(
            5,
            2,
            height_ratios=[1.15, 0.14, 0.85, 0.85, 0.85],
            width_ratios=[1.85, 1.0],
            hspace=0.52,
            wspace=0.28,
            left=0.12,
            right=0.88,
            top=0.94,
            bottom=0.06,
        )
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        _modes.draw_pathogen_lifts(ax_a, source)
        _modes.draw_mean_lift(ax_b, source)
        handles, labels = ax_a.get_legend_handles_labels()
        legend_ax = fig.add_subplot(gs[1, :])
        legend_ax.axis("off")
        legend_ax.legend(
            handles,
            labels,
            loc="center",
            ncol=4,
            frameon=False,
            columnspacing=1.4,
            handlelength=1.6,
        )
        heat_axes = [fig.add_subplot(gs[2 + i, :]) for i in range(3)]
    else:
        fig = plt.figure(figsize=(7.2, 5.4))
        gs = gridspec.GridSpec(
            3,
            1,
            height_ratios=[1, 1, 1],
            hspace=0.45,
            left=0.12,
            right=0.88,
            top=0.95,
            bottom=0.08,
        )
        heat_axes = [fig.add_subplot(gs[i]) for i in range(3)]

    for ax, pathogen, letter in zip(heat_axes, pathogens, letters):
        draw_heatmap(
            ax,
            matrix_fn(grid, pathogen),
            letter=letter,
            pathogen=pathogen,
            vmax=vmax,
            time_index=time_index,
            show_year_labels=(ax is heat_axes[-1]),
        )
    add_colorbar(fig, vmax=vmax, include_top=include_top)

    if resolution == "month":
        if pred2 is not None:
            export_monthly_source_csv(
                pred2, stem.with_name(stem.name + "_source_data.csv")
            )
        grid.to_csv(
            stem.with_name(stem.name + "_monthly_four_method_grid.csv"),
            index=False,
            encoding="utf-8-sig",
        )
    else:
        grid.to_csv(
            stem.with_name(stem.name + "_weekly_four_method_grid.csv"),
            index=False,
            encoding="utf-8-sig",
        )
    stem.with_name(stem.name + "_colorbar_vmax.txt").write_text(
        f"{vmax}\n", encoding="utf-8"
    )

    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    if tiff:
        fig.savefig(stem.with_suffix(".tiff"), dpi=600)
    plt.close(fig)
    print(f"Wrote {stem.with_suffix('.pdf')}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiff", action="store_true")
    args = parser.parse_args()

    pred = load_predictions()
    pred2, month_grid = monthly_four_method_mean(pred)
    week_grid = weekly_four_method_mean(pred)
    vmax_month = color_limit(month_grid)
    vmax_week = color_limit(week_grid)
    # Keep monthly main/SI on one shared scale; weekly SI uses its own scale.
    print(f"monthly colorbar vmax = {vmax_month}", flush=True)
    print(f"weekly colorbar vmax = {vmax_week}", flush=True)

    plot_composite(
        pathogens=HEATMAP_MAIN,
        letters=["c", "d", "e"],
        stem=OUT_DIR / "fig_neural_multitask_spatiotemporal_six",
        include_top=True,
        tiff=args.tiff,
        resolution="month",
        grid=month_grid,
        vmax=vmax_month,
        pred2=pred2,
    )
    plot_composite(
        pathogens=HEATMAP_SI,
        letters=["a", "b", "c"],
        stem=OUT_DIR / "fig_neural_multitask_spatiotemporal_remaining_six",
        include_top=False,
        tiff=args.tiff,
        resolution="month",
        grid=month_grid,
        vmax=vmax_month,
    )
    plot_composite(
        pathogens=HEATMAP_MAIN,
        letters=["a", "b", "c"],
        stem=OUT_DIR / "fig_neural_multitask_spatiotemporal_weekly_six",
        include_top=False,
        tiff=args.tiff,
        resolution="week",
        grid=week_grid,
        vmax=vmax_week,
    )
    plot_composite(
        pathogens=HEATMAP_SI,
        letters=["a", "b", "c"],
        stem=OUT_DIR / "fig_neural_multitask_spatiotemporal_weekly_remaining_six",
        include_top=False,
        tiff=args.tiff,
        resolution="week",
        grid=week_grid,
        vmax=vmax_week,
    )


if __name__ == "__main__":
    main()
