#!/usr/bin/env python3
"""Modular Smooth-3-target main Figure 2 and displaced SI panel.

Figure contract
---------------
Core conclusion: neural parameter sharing improves Smooth-3 prediction across
pathogens and the best mean-performing Shared network follows representative
Beijing trajectories more closely than the pathogen-specific baseline.
Archetype: quantitative grid with a trajectory validation panel.
Panel map: a pathogen lifts; b mean lifts; c Beijing observed/predicted
Shared-network trajectories for IFV/RSV/HRV.
The former main-text IFV error heatmap is exported as a standalone SI figure.

Each panel is also exported independently under ``smooth3_target/panels`` so a
future panel replacement does not require changing the other panel drawers.
Routine exports are PDF, SVG and PNG. TIFF is deliberately disabled.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OUT_DIR = HERE / "smooth3_target"
PANEL_DIR = OUT_DIR / "panels"
PRED_CSV = (
    ROOT / "output" / "tables" / "weekly"
    / "multitask_rate_mae_six_smooth3_target" / "timeseries"
    / "test_predictions_own_four_nn_modes.csv"
)
SOURCE_CSV = (
    ROOT / "docs" / "multitask_rate_mae" / "snapshots"
    / "six_smooth3_target" / "nn_sharing_mask_own.csv"
)
WEEKLY_DIR = OUT_DIR / "weekly_simple_si"
MAIN_STEM = OUT_DIR / "fig_neural_multitask_spatiotemporal_six_smooth3"
SI_IFV_STEM = OUT_DIR / "fig_neural_multitask_spatiotemporal_ifv_smooth3"
MONTHLY_VMAX = 5.0
COLOR_OBSERVED = "#252525"
COLOR_PREDICTED = "#1B5A96"
COLOR_BASELINE = "#9A4D8E"
COLOR_GRID = "#E3E7EA"
COLOR_AXIS = "#65707A"
MAX_GAP_DAYS = 28


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


st = _load_module(
    "plot_neural_multitask_spatiotemporal_six",
    HERE / "plot_neural_multitask_spatiotemporal_six.py",
)
modes = _load_module(
    "plot_neural_multitask_modes_six",
    HERE / "plot_neural_multitask_modes_six.py",
)
weekly = _load_module(
    "plot_weekly_city_six_simple_si",
    HERE / "plot_weekly_city_six_simple_si.py",
)


def save_figure(fig: plt.Figure, stem: Path, *, pad: float = 0.04) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    common = {"bbox_inches": "tight", "pad_inches": pad, "facecolor": "white"}
    fig.savefig(stem.with_suffix(".pdf"), **common)
    fig.savefig(stem.with_suffix(".svg"), **common)
    fig.savefig(stem.with_suffix(".png"), dpi=300, **common)
    plt.close(fig)
    print(f"Wrote {stem.with_suffix('.pdf')}", flush=True)


def load_predictions() -> pd.DataFrame:
    committed = MAIN_STEM.with_name(MAIN_STEM.name + "_source_data.csv")
    input_csv = PRED_CSV if PRED_CSV.exists() else committed
    if not input_csv.exists():
        raise FileNotFoundError(
            f"Missing predictions and committed source data: {PRED_CSV}, {committed}"
        )
    if input_csv == committed:
        print(f"Reusing committed prediction-level source: {committed}", flush=True)
    pred = pd.read_csv(input_csv).rename(
        columns={
            "prediction": "prediction_method",
            "own_absolute_error": "abs_error_own",
            "method_absolute_error": "abs_error_method",
        }
    )
    pred["week"] = pd.to_datetime(pred["week"])
    pred = pred[pred["method"].isin(st.METHOD_KEYS)].copy()
    pred["method_display"] = pred["method"].map(st.DISPLAY)
    pred["month"] = pred["week"].dt.to_period("M").dt.to_timestamp()
    required = [
        "city", "week", "pathogen", "method", "observed", "prediction_own",
        "prediction_method", "error_advantage", "abs_error_own",
        "abs_error_method", "n_tested",
    ]
    missing = [column for column in required if column not in pred]
    if missing:
        raise KeyError(f"Prediction source missing columns: {missing}")
    optional = [column for column in ["year", "mask", "seed"] if column in pred]
    return pred[required + ["method_display", "month"] + optional].copy()


def load_bar_source() -> pd.DataFrame:
    source = pd.read_csv(SOURCE_CSV)
    source = source[source["mask"].eq("mask_own")].copy()
    return source.set_index("target").loc[modes.PATHOGENS].reset_index()


def load_weekly_source(predictions: pd.DataFrame) -> pd.DataFrame:
    source = predictions[predictions["method"].eq("nn_hard_share")].copy()
    source = source.rename(
        columns={
            "prediction_method": "multitask_prediction",
            "method": "multitask_method",
        }
    )
    source = source[
        ["city", "week", "pathogen", "observed", "prediction_own",
         "multitask_prediction", "n_tested", "multitask_method"]
    ].drop_duplicates(["city", "week", "pathogen"])
    source = source.sort_values(["city", "pathogen", "week"]).reset_index(drop=True)
    if set(source["multitask_method"].unique()) != {"nn_hard_share"}:
        raise ValueError("Shared-network prediction source is empty or mixed")
    source = weekly.add_plot_values(source, smooth_weeks=1)
    source["baseline_plot"] = source["prediction_own"]
    return source


def configure_bar_axes(ax_a: plt.Axes, ax_b: plt.Axes, source: pd.DataFrame) -> None:
    modes.draw_pathogen_lifts(ax_a, source)
    modes.draw_mean_lift(ax_b, source)
    # Keep the metric explicit without repeating the baseline in two long,
    # vertical labels. The comparison with the Own model is defined in the
    # caption and source-data field ``lift_vs_own_pct``.
    ax_a.set_ylabel("MAE improvement (%)")
    ax_b.set_ylabel("Mean MAE improvement (%)")
    for ax, letter, x_position in (
        (ax_a, "a", -0.095),
        (ax_b, "b", -0.125),
    ):
        for artist in ax.texts:
            if artist.get_text() == letter:
                artist.set_position((x_position, 1.055))

    lifts = modes.pathogen_lifts(source)
    stacked = np.concatenate([lifts[method] for method in modes.METHODS])
    lo = min(-2.0, float(np.nanmin(stacked)) - 2.0)
    hi = max(16.0, float(np.nanmax(stacked)) + 3.0)
    ax_a.set_ylim(lo, hi)
    ax_a.set_yticks(np.arange(0, int(np.ceil(hi / 10.0) * 10) + 1, 10))
    mean_hi = max(6.0, max(modes.mean_lifts(source).values()) + 4.0)
    ax_b.set_ylim(-0.5, mean_hi)
    step = 10 if mean_hi > 20 else 2
    ax_b.set_yticks(np.arange(0, int(np.ceil(mean_hi / step) * step) + 1, step))


def add_panel_letter(
    ax: plt.Axes, letter: str, *, x: float = -0.075, y: float = 1.03
) -> None:
    ax.text(
        x, y, letter, transform=ax.transAxes, fontsize=8, fontweight="bold",
        va="bottom", ha="left",
    )


def draw_trajectory(
    ax: plt.Axes,
    dates,
    values,
    *,
    color: str,
    linewidth: float,
    alpha: float,
    zorder: float,
) -> None:
    """Draw sampled runs solid and long-gap connections pale and dashed."""
    dates = pd.to_datetime(np.asarray(dates))
    values = np.asarray(values, dtype=float)
    if len(dates) == 0:
        return

    run_start = 0
    for index in range(1, len(dates)):
        gap_days = (dates[index] - dates[index - 1]).days
        if gap_days > MAX_GAP_DAYS:
            if index - run_start >= 2:
                ax.plot(
                    dates[run_start:index], values[run_start:index],
                    color=color, linewidth=linewidth, alpha=alpha,
                    zorder=zorder,
                )
            ax.plot(
                dates[index - 1:index + 1], values[index - 1:index + 1],
                color=color, linewidth=max(0.38, linewidth * 0.72),
                alpha=0.23, linestyle=(0, (2.2, 2.4)), zorder=zorder - 0.2,
            )
            run_start = index

    if len(dates) - run_start >= 2:
        ax.plot(
            dates[run_start:], values[run_start:], color=color,
            linewidth=linewidth, alpha=alpha, zorder=zorder,
        )


def draw_weekly_panel(
    axes: list[plt.Axes],
    source: pd.DataFrame,
    *,
    letter: str | None,
    show_baseline: bool = False,
) -> pd.DataFrame:
    pathogens = ["IFV", "RSV", "HRV"]
    limits = weekly.pathogen_limits(source)
    selected = []
    for index, (ax, pathogen) in enumerate(zip(axes, pathogens)):
        sub = source[
            source["city"].eq("beijing") & source["pathogen"].eq(pathogen)
        ].sort_values("week").copy()
        selected.append(sub)
        plot_sub = sub.dropna(subset=["observed_plot", "prediction_plot"])
        draw_trajectory(
            ax, plot_sub["week"], plot_sub["observed_plot"],
            color=COLOR_OBSERVED, linewidth=0.60, alpha=0.55, zorder=2.0,
        )
        if show_baseline:
            draw_trajectory(
                ax, plot_sub["week"], plot_sub["baseline_plot"],
                color=COLOR_BASELINE, linewidth=0.82, alpha=0.88, zorder=2.2,
            )
        draw_trajectory(
            ax, plot_sub["week"], plot_sub["prediction_plot"],
            color=COLOR_PREDICTED, linewidth=0.90, alpha=0.92, zorder=2.4,
        )
        ax.scatter(plot_sub["week"], plot_sub["observed_plot"], s=6, marker="o",
                   color=COLOR_OBSERVED, linewidths=0, alpha=0.88, zorder=3)
        ax.set_ylim(*limits[pathogen])
        ax.set_xlim(np.datetime64("2016-01-01"), np.datetime64("2020-01-10"))
        ax.set_xticks([np.datetime64(f"{year}-01-01") for year in range(2016, 2020)])
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=(4, 7, 10)))
        ax.tick_params(axis="both", which="major", length=2.5, width=0.55,
                       color=COLOR_AXIS, labelcolor="#333333")
        ax.tick_params(axis="x", which="minor", length=1.5, width=0.45,
                       color="#AAAAAA")
        ax.grid(axis="y", color=COLOR_GRID, linewidth=0.50, zorder=0)
        ax.set_axisbelow(True)
        ax.set_title(pathogen, loc="left", fontweight="bold", pad=3)
        ax.set_ylabel(
            "Moving-average positivity" if index == 1 else ""
        )
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(COLOR_AXIS)
            ax.spines[spine].set_linewidth(0.55)
        if index < 2:
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.set_xlabel("Week")
    axes[0].text(0.0, 1.16, "Beijing", transform=axes[0].transAxes,
                 fontsize=8, fontweight="bold", ha="left", va="bottom")
    if letter:
        add_panel_letter(axes[0], letter, x=-0.075, y=1.13)
    legend_handles = [
            Line2D([0], [0], marker="o", color=COLOR_OBSERVED,
                   markeredgewidth=0, linewidth=0.70, markersize=3.3,
                   label="Observed"),
    ]
    if show_baseline:
        legend_handles.append(
            Line2D([0], [0], color=COLOR_BASELINE, linewidth=0.9,
                   label="Pathogen-specific baseline")
        )
    legend_handles.append(
        Line2D([0], [0], color=COLOR_PREDICTED, linewidth=1.0,
               label="Shared network prediction")
    )
    axes[0].legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.13),
        ncol=len(legend_handles), columnspacing=1.0,
        handletextpad=0.35,
        borderaxespad=0.0,
    )
    return pd.concat(selected, ignore_index=True)


def draw_monthly_heatmap(
    ax: plt.Axes,
    month_grid: pd.DataFrame,
    pathogen: str,
    *,
    letter: str | None,
    show_year_labels: bool,
) -> None:
    st.draw_heatmap(
        ax,
        st.heatmap_matrix_monthly(month_grid, pathogen),
        letter=letter or "",
        pathogen=pathogen,
        vmax=MONTHLY_VMAX,
        time_index=st.MONTH_INDEX,
        show_year_labels=show_year_labels,
    )
    if letter is None:
        for artist in ax.texts:
            if artist.get_text() == "":
                artist.set_visible(False)


def add_error_colorbar(fig: plt.Figure, rect: list[float]) -> None:
    norm = mcolors.TwoSlopeNorm(vmin=-MONTHLY_VMAX, vcenter=0.0, vmax=MONTHLY_VMAX)
    scalar = plt.cm.ScalarMappable(cmap=st.make_cmap(), norm=norm)
    scalar.set_array([])
    cax = fig.add_axes(rect)
    cbar = fig.colorbar(scalar, cax=cax)
    cbar.set_label(
        "Mean reduction in absolute error\nacross four methods (percentage points)",
        fontsize=6.2,
    )
    cbar.ax.tick_params(labelsize=6)


def export_panel_c(weekly_source: pd.DataFrame) -> None:
    """Export Beijing observations and both predictors as Figure 2c."""
    fig, axes_arr = plt.subplots(3, 1, figsize=(7.2, 5.5),
                                 gridspec_kw={"hspace": 0.24})
    selected = draw_weekly_panel(
        list(axes_arr), weekly_source, letter="c", show_baseline=True
    )
    fig.subplots_adjust(left=0.105, right=0.985, top=0.92, bottom=0.09)
    save_figure(fig, PANEL_DIR / "fig2_c_beijing_weekly_prediction")
    selected[["city", "week", "pathogen", "observed", "prediction_own",
              "multitask_prediction", "n_tested", "multitask_method"]].rename(
        columns={
            "prediction_own": "pathogen_specific_baseline_prediction",
            "multitask_prediction": "shared_network_prediction",
        }
    ).to_csv(
        PANEL_DIR / "fig2_c_beijing_weekly_prediction_source_data.csv",
        index=False, encoding="utf-8-sig",
    )


def export_beijing_baseline_preview(weekly_source: pd.DataFrame) -> None:
    """Export an alternative Beijing panel including the single-task baseline."""
    stem = PANEL_DIR / "fig2_c_beijing_weekly_prediction_with_baseline"
    fig, axes_arr = plt.subplots(
        3,
        1,
        figsize=(7.2, 5.5),
        gridspec_kw={"hspace": 0.24},
    )
    selected = draw_weekly_panel(
        list(axes_arr), weekly_source, letter=None, show_baseline=True
    )
    fig.subplots_adjust(left=0.105, right=0.985, top=0.92, bottom=0.09)
    save_figure(fig, stem)
    selected[
        [
            "city",
            "week",
            "pathogen",
            "observed",
            "prediction_own",
            "multitask_prediction",
            "n_tested",
            "multitask_method",
        ]
    ].rename(
        columns={
            "prediction_own": "pathogen_specific_baseline_prediction",
            "multitask_prediction": "shared_network_prediction",
        }
    ).to_csv(
        stem.with_name(stem.name + "_source_data.csv"),
        index=False,
        encoding="utf-8-sig",
    )


def export_panel_assets(
    bar_source: pd.DataFrame, weekly_source: pd.DataFrame
) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 2.25))
    dummy = fig.add_axes([0.78, 0.2, 0.18, 0.65], frameon=False)
    configure_bar_axes(ax, dummy, bar_source)
    dummy.remove()
    add_panel_letter(ax, "a")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles,
        labels,
        title="Multitask learning strategies:",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=4,
        columnspacing=1.0,
        handlelength=1.4,
    )
    save_figure(fig, PANEL_DIR / "fig2_a_pathogen_lift")

    fig, ax = plt.subplots(figsize=(2.7, 2.25))
    dummy = fig.add_axes([0.02, 0.02, 0.02, 0.02], frameon=False)
    configure_bar_axes(dummy, ax, bar_source)
    dummy.remove()
    add_panel_letter(ax, "b", x=-0.18)
    save_figure(fig, PANEL_DIR / "fig2_b_mean_lift")

    export_panel_c(weekly_source)

def plot_main(bar_source: pd.DataFrame, weekly_source: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(7.2, 7.0))
    outer = st.gridspec.GridSpec(
        3, 2,
        height_ratios=[1.05, 0.07, 2.75],
        width_ratios=[1.85, 1.0],
        hspace=0.24, wspace=0.28,
        left=0.12, right=0.985, top=0.94, bottom=0.075,
    )
    ax_a = fig.add_subplot(outer[0, 0])
    ax_b = fig.add_subplot(outer[0, 1])
    configure_bar_axes(ax_a, ax_b, bar_source)
    handles, labels = ax_a.get_legend_handles_labels()
    legend_ax = fig.add_subplot(outer[1, :])
    legend_ax.axis("off")
    legend_ax.text(
        0.0,
        0.5,
        "Multitask learning strategies:",
        transform=legend_ax.transAxes,
        ha="left",
        va="center",
        fontsize=6.2,
    )
    legend_ax.legend(
        handles,
        labels,
        loc="center left",
        bbox_to_anchor=(0.205, 0.5),
        ncol=4,
        columnspacing=0.9,
        handlelength=1.35,
        handletextpad=0.45,
        borderaxespad=0,
    )

    nested = st.gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[2, :],
                                                 hspace=0.23)
    weekly_axes = [fig.add_subplot(nested[index, 0]) for index in range(3)]
    selected = draw_weekly_panel(
        weekly_axes, weekly_source, letter="c", show_baseline=True
    )

    save_figure(fig, MAIN_STEM, pad=0.02)
    selected[["city", "week", "pathogen", "observed", "prediction_own",
              "multitask_prediction", "n_tested", "multitask_method"]].rename(
        columns={
            "prediction_own": "pathogen_specific_baseline_prediction",
            "multitask_prediction": "shared_network_prediction",
        }
    ).to_csv(
        MAIN_STEM.with_name(MAIN_STEM.name + "_panel_c_source_data.csv"),
        index=False, encoding="utf-8-sig",
    )


def plot_displaced_ifv_si(month_grid: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.05))
    draw_monthly_heatmap(ax, month_grid, "IFV", letter=None, show_year_labels=True)
    fig.subplots_adjust(left=0.12, right=0.86, top=0.86, bottom=0.24)
    add_error_colorbar(fig, [0.90, 0.24, 0.018, 0.59])
    save_figure(fig, SI_IFV_STEM)
    month_grid[month_grid["pathogen"].eq("IFV")].to_csv(
        SI_IFV_STEM.with_name(SI_IFV_STEM.name + "_source_data.csv"),
        index=False, encoding="utf-8-sig",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-panel-assets", action="store_true")
    parser.add_argument(
        "--refresh-main-and-panel-c",
        action="store_true",
        help="Refresh only independent panel c and the composed Figure 2",
    )
    parser.add_argument(
        "--export-beijing-baseline-preview",
        action="store_true",
        help=(
            "Export a separate Beijing observed-versus-predicted panel that "
            "also includes the pathogen-specific baseline"
        ),
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    predictions = load_predictions()
    weekly_source = load_weekly_source(predictions)
    if args.export_beijing_baseline_preview:
        export_beijing_baseline_preview(weekly_source)
        return

    pred2, month_grid = st.monthly_four_method_mean(predictions)
    st.export_monthly_source_csv(
        pred2, MAIN_STEM.with_name(MAIN_STEM.name + "_source_data.csv")
    )
    month_grid.to_csv(
        MAIN_STEM.with_name(MAIN_STEM.name + "_monthly_four_method_grid.csv"),
        index=False, encoding="utf-8-sig",
    )
    MAIN_STEM.with_name(MAIN_STEM.name + "_colorbar_vmax.txt").write_text(
        f"{MONTHLY_VMAX}\n", encoding="utf-8"
    )

    bar_source = load_bar_source()
    if args.refresh_main_and_panel_c:
        export_panel_c(weekly_source)
        plot_main(bar_source, weekly_source)
        return
    if not args.skip_panel_assets:
        export_panel_assets(bar_source, weekly_source)
    plot_main(bar_source, weekly_source)
    plot_displaced_ifv_si(month_grid)


if __name__ == "__main__":
    main()
