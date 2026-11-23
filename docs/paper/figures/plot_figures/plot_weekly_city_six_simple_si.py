#!/usr/bin/env python3
"""Create paired 3 x 1 weekly prediction figures for the Supplementary Information.

Figure contract
---------------
Core conclusion: the selected multitask model follows
the observed weekly positivity patterns of all six core pathogens in each city,
while retaining the actual evaluable observation dates.
Evidence: two three-pathogen figures per city, each showing only observed
positivity and the corresponding similarity-guided prediction at evaluable
test weeks. The split gives every weekly series the full available width.
Archetype: quantitative grid for supplementary validation.
Backend: Python (matplotlib).

The source prediction column is named ``multitask_prediction`` and the recorded
method is stored in ``multitask_method``. By default, thin solid lines connect
observations separated by no more than 28 days; ``--connect-all`` instead joins
all successive evaluable observations, including across longer gaps. Across
each city's paired figures, only panel f carries the legend so that the six
panels remain visually quiet. ``--smooth-weeks N`` applies a trailing rolling
mean to both raw observations and raw predictions before plotting. For N = 3,
the displayed value is s_t = (o_t + o_(t-1) + o_(t-2)) / 3; the first two
values in each city--pathogen sequence are omitted because the full window is
unavailable.
Routine exports are PDF, SVG and PNG; TIFF remains available through --tiff but
is disabled by default.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parent
DEFAULT_SOURCE = HERE / "weekly" / "fig_timeseries_all_cities_source_data.csv"
DEFAULT_OUT_DIR = HERE / "weekly_simple_si"

CITIES = ["beijing", "shanghai", "guangzhou", "chongqing", "wuhan"]
CITY_LABELS = {
    "beijing": "Beijing",
    "shanghai": "Shanghai",
    "guangzhou": "Guangzhou",
    "chongqing": "Chongqing",
    "wuhan": "Wuhan",
}
PATHOGENS = ["IFV", "RSV", "HRV", "HAdV", "HMPV", "HPIV"]
PATHOGEN_GROUPS = [PATHOGENS[:3], PATHOGENS[3:]]

COLOR_OBSERVED = "#202020"
COLOR_PREDICTED = "#0072B2"
COLOR_GRID = "#E8E8E8"
MAX_CONNECT_DAYS = 28
EXPECTED_METHOD = "nn_contrastive"
PREDICTION_LABEL = "Similarity-guided prediction"
SOURCE_PREDICTION_PREFIX = "similarity_guided_prediction"


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 8,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
        "axes.unicode_minus": False,
        "figure.dpi": 150,
        "savefig.dpi": 600,
    }
)


def load_source(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["week"])
    required = {
        "city",
        "week",
        "pathogen",
        "observed",
        "multitask_prediction",
        "n_tested",
        "multitask_method",
    }
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Source CSV missing columns: {sorted(missing)}")

    df = df[
        df["city"].isin(CITIES)
        & df["pathogen"].isin(PATHOGENS)
        & df["week"].dt.year.between(2016, 2019)
    ].copy()
    methods = set(df["multitask_method"].dropna().astype(str))
    if methods != {EXPECTED_METHOD}:
        raise SystemExit(
            f"Expected only {EXPECTED_METHOD} predictions, found: "
            f"{sorted(methods)}"
        )
    return df.sort_values(["city", "pathogen", "week"]).reset_index(drop=True)


def pathogen_limits(df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Use one scale per pathogen, shared across cities for comparability."""
    limits = {}
    for pathogen in PATHOGENS:
        sub = df[df["pathogen"] == pathogen]
        values = sub[["observed_plot", "prediction_plot"]].to_numpy(float)
        finite = values[np.isfinite(values)]
        high = float(np.nanmax(finite)) if finite.size else 0.05
        limits[pathogen] = (0.0, max(0.05, high * 1.10))
    return limits


def add_plot_values(df: pd.DataFrame, smooth_weeks: int) -> pd.DataFrame:
    """Add trailing means from the current and preceding raw sequence values."""
    if smooth_weeks < 1:
        raise SystemExit("--smooth-weeks must be a positive integer")

    result = df.copy()
    result["observed_plot"] = np.nan
    result["prediction_plot"] = np.nan
    raw_columns = ["observed", "multitask_prediction"]

    for _, sub in result.groupby(["city", "pathogen"], sort=False):
        sub = sub.sort_values("week")
        smoothed = sub[raw_columns].rolling(
            window=smooth_weeks,
            min_periods=smooth_weeks,
        ).mean()
        result.loc[sub.index, "observed_plot"] = smoothed["observed"].to_numpy()
        result.loc[sub.index, "prediction_plot"] = smoothed[
            "multitask_prediction"
        ].to_numpy()
    return result


def series_with_breaks(
    weeks,
    values,
    max_gap_days: int | None = MAX_CONNECT_DAYS,
):
    """Optionally insert NaNs so lines do not cross long surveillance gaps."""
    dates = np.asarray(weeks, dtype="datetime64[ns]")
    vals = np.asarray(values, dtype=float)
    if dates.size == 0 or max_gap_days is None:
        return dates, vals

    out_dates = [dates[0]]
    out_values = [vals[0]]
    for index in range(1, len(dates)):
        gap_days = (dates[index] - dates[index - 1]) / np.timedelta64(1, "D")
        if gap_days > max_gap_days:
            out_dates.append(dates[index - 1] + np.timedelta64(1, "D"))
            out_values.append(np.nan)
        out_dates.append(dates[index])
        out_values.append(vals[index])
    return np.asarray(out_dates), np.asarray(out_values, dtype=float)


def legend_handles(smooth_weeks: int) -> list[Line2D]:
    suffix = f" ({smooth_weeks}-week trailing mean)" if smooth_weeks > 1 else ""
    return [
        Line2D(
            [0],
            [0],
            marker="o",
            color=COLOR_OBSERVED,
            linewidth=0.70,
            markerfacecolor=COLOR_OBSERVED,
            markeredgecolor=COLOR_OBSERVED,
            markersize=4.0,
            label=f"Observed{suffix}",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color=COLOR_PREDICTED,
            linewidth=0.70,
            markerfacecolor="white",
            markeredgecolor=COLOR_PREDICTED,
            markeredgewidth=0.95,
            markersize=4.5,
            label=f"{PREDICTION_LABEL}{suffix}",
        ),
    ]


def plot_city_group(
    df: pd.DataFrame,
    city: str,
    group_index: int,
    pathogens: list[str],
    limits: dict[str, tuple[float, float]],
    out_dir: Path,
    export_tiff: bool,
    connect_all: bool,
    smooth_weeks: int,
) -> None:
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(7.2, 7.65),
        gridspec_kw={"hspace": 0.25},
    )
    axes_flat = np.atleast_1d(axes).ravel()
    city_parts = []
    panel_offset = group_index * 3

    for group_position, (ax, pathogen) in enumerate(zip(axes_flat, pathogens)):
        panel_index = panel_offset + group_position
        sub = df[(df["city"] == city) & (df["pathogen"] == pathogen)].copy()
        sub = sub.sort_values("week")
        if sub.empty:
            raise SystemExit(f"No data for {city} / {pathogen}")
        city_parts.append(sub)
        plot_sub = sub.dropna(subset=["observed_plot", "prediction_plot"])
        if plot_sub.empty:
            raise SystemExit(
                f"No complete {smooth_weeks}-value windows for {city} / {pathogen}"
            )

        observed_dates, observed_values = series_with_breaks(
            plot_sub["week"].to_numpy(),
            plot_sub["observed_plot"].to_numpy(float),
            max_gap_days=None if connect_all else MAX_CONNECT_DAYS,
        )
        predicted_dates, predicted_values = series_with_breaks(
            plot_sub["week"].to_numpy(),
            plot_sub["prediction_plot"].to_numpy(float),
            max_gap_days=None if connect_all else MAX_CONNECT_DAYS,
        )
        ax.plot(
            observed_dates,
            observed_values,
            color=COLOR_OBSERVED,
            linewidth=0.55,
            alpha=0.45,
            zorder=1,
        )
        ax.plot(
            predicted_dates,
            predicted_values,
            color=COLOR_PREDICTED,
            linewidth=0.60,
            alpha=0.52,
            zorder=1,
        )
        ax.scatter(
            plot_sub["week"],
            plot_sub["prediction_plot"],
            s=13,
            marker="s",
            facecolors="white",
            edgecolors=COLOR_PREDICTED,
            linewidths=0.75,
            zorder=2,
        )
        ax.scatter(
            plot_sub["week"],
            plot_sub["observed_plot"],
            s=7,
            marker="o",
            color=COLOR_OBSERVED,
            linewidths=0,
            zorder=3,
        )
        ax.set_ylim(*limits[pathogen])
        ax.set_xlim(np.datetime64("2016-01-01"), np.datetime64("2020-01-10"))
        ax.set_xticks(
            [np.datetime64(f"{year}-01-01") for year in range(2016, 2020)]
        )
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=(4, 7, 10)))
        ax.tick_params(axis="x", which="major", length=3)
        ax.tick_params(axis="x", which="minor", length=1.8)
        ax.grid(axis="y", color=COLOR_GRID, linewidth=0.45, zorder=0)
        ax.set_axisbelow(True)
        ax.set_title(pathogen, fontweight="bold", pad=4)
        ax.text(
            -0.075,
            1.03,
            chr(ord("a") + panel_index),
            transform=ax.transAxes,
            fontsize=8,
            fontweight="bold",
            va="bottom",
            ha="left",
        )

        if smooth_weeks > 1:
            ax.set_ylabel(f"{smooth_weeks}-week trailing mean positivity rate")
        else:
            ax.set_ylabel("Weekly positivity rate")
        if group_position < 2:
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.set_xlabel("Week")

        # Per the SI layout request, only the sixth panel carries the legend.
        if panel_index == 5:
            ax.legend(
                handles=legend_handles(smooth_weeks),
                loc="upper left",
                handletextpad=0.35,
                borderaxespad=0.35,
            )

    fig.suptitle(CITY_LABELS[city], fontsize=9, fontweight="bold", y=0.992)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.955, bottom=0.070)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_stem = out_dir / f"fig_weekly_{city}_group{group_index + 1}_simple"
    common = {
        "bbox_inches": "tight",
        "pad_inches": 0.06,
        "facecolor": "white",
    }
    fig.savefig(out_stem.with_suffix(".pdf"), **common)
    fig.savefig(out_stem.with_suffix(".svg"), **common)
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, **common)
    if export_tiff:
        fig.savefig(
            out_stem.with_suffix(".tiff"),
            dpi=600,
            pil_kwargs={"compression": "tiff_lzw"},
            **common,
        )
    plt.close(fig)

    source = pd.concat(city_parts, ignore_index=True)
    source[
        [
            "city",
            "week",
            "pathogen",
            "observed",
            "multitask_prediction",
            "observed_plot",
            "prediction_plot",
            "n_tested",
            "multitask_method",
        ]
    ].rename(
        columns={
            "observed": "observed_raw",
            "multitask_prediction": f"{SOURCE_PREDICTION_PREFIX}_raw",
            "observed_plot": "observed_displayed",
            "prediction_plot": f"{SOURCE_PREDICTION_PREFIX}_displayed",
        }
    ).to_csv(
        out_stem.with_name(out_stem.name + "_source_data.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    print(f"Wrote {out_stem.with_suffix('.pdf')}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--tiff", action="store_true", help="Also export TIFF")
    parser.add_argument(
        "--connect-all",
        action="store_true",
        help="Connect every successive evaluable observation across long gaps",
    )
    parser.add_argument(
        "--smooth-weeks",
        type=int,
        default=1,
        metavar="N",
        help="Apply a trailing mean over the current and preceding N-1 values",
    )
    args = parser.parse_args()
    if not args.source.exists():
        raise SystemExit(f"Missing source data: {args.source}")
    df = add_plot_values(load_source(args.source), args.smooth_weeks)
    limits = pathogen_limits(df)
    for city in CITIES:
        for group_index, pathogens in enumerate(PATHOGEN_GROUPS):
            plot_city_group(
                df,
                city,
                group_index,
                pathogens,
                limits,
                args.out_dir,
                export_tiff=args.tiff,
                connect_all=args.connect_all,
                smooth_weeks=args.smooth_weeks,
            )


if __name__ == "__main__":
    main()
