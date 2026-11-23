"""Shared panel / mask / climate helpers for multitask rate MAE."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from multitask_rate.config import climate_dir, counts_weekly_path

# Evaluation / training target column prefix.
# Default ``rate`` = raw weekly positivity Y/N (main analysis).
# Smooth-k target protocol sets this to ``rate_smooth{k}`` so pack/eval/GLM
# train and score against the moving-average positivity, not raw Y/N.
RATE_PREFIX = "rate"


def rate_col(pathogen: str, prefix: str | None = None) -> str:
    """Column name for the training/evaluation positivity target."""
    p = RATE_PREFIX if prefix is None else prefix
    return f"{p}_{pathogen}"


def smooth_rate_prefix(k: int) -> str:
    return f"rate_smooth{int(k)}"


@contextmanager
def rate_target_prefix(prefix: str) -> Iterator[str]:
    """Temporarily set the global training/evaluation rate column prefix."""
    global RATE_PREFIX
    old = RATE_PREFIX
    RATE_PREFIX = str(prefix)
    try:
        yield RATE_PREFIX
    finally:
        RATE_PREFIX = old


def uses_smooth_target() -> bool:
    return RATE_PREFIX.startswith("rate_smooth")

# Canonical five-city set for published multitask / pair-transfer results.
CITIES_CORE5 = [
    ("beijing", "北京市", "北京市"),
    ("shanghai", "上海市", "上海市"),
    ("guangzhou", "广东省", "广州市"),
    ("chongqing", "重庆市", "重庆市"),
    ("wuhan", "湖北省", "武汉市"),
]
# Medium-missingness expansion cities (climate weekly files available).
CITIES_NEW4 = [
    ("hangzhou", "浙江省", "杭州市"),
    ("jinan", "山东省", "济南市"),
    ("kunming", "云南省", "昆明市"),
    ("lanzhou", "甘肃省", "兰州市"),
]
CITIES_CORE5_PLUS_NEW4 = CITIES_CORE5 + CITIES_NEW4
# Default for legacy runners: keep CORE5 so old scripts do not silently ingest NEW4.
CITIES = list(CITIES_CORE5)
# Combined set for supplementary eight-pathogen joint analyses.
# Primary paper results use PATHOGENS_SIX below; HBoV and HCoV are the two
# downstream targets in the main 6 -> 2 pathogen-transfer design.
PATHOGENS_EIGHT = [
    "IFV",
    "RSV",
    "HRV",
    "HAdV",
    "HMPV",
    "HPIV",
    "HBoV",
    "HCoV",
]
# Canonical core set for primary multitask analyses and paper displays.
PATHOGENS_SIX = ["IFV", "RSV", "HRV", "HAdV", "HMPV", "HPIV"]
CLIMATE_CANDIDATES = ["temp_c", "rh_pct", "wdsp_ms", "prcp_mm"]
# Prefer order for collinearity pruning (temp first). Order-dependent greedy.
CLIMATE_PREFER = ["temp_c", "rh_pct", "wdsp_ms", "prcp_mm"]
TRAIN_YEARS = set(range(2009, 2016))
TEST_YEARS = set(range(2016, 2020))
MIN_TESTED = 20
LAGS = (1, 2, 3)
PERIOD = 52.1775
SEED = 20260728


def empirical_logit(y: np.ndarray, n: np.ndarray) -> np.ndarray:
    return np.log(((y + 0.5) / (n + 1.0)) / (1.0 - (y + 0.5) / (n + 1.0)))


def _city_table(
    cities: list[tuple[str, str, str]] | None = None,
) -> list[tuple[str, str, str]]:
    return list(cities) if cities is not None else list(CITIES)


def _complete_week_grid(observed: pd.Series) -> pd.DatetimeIndex:
    """Return the complete 7-day calendar spanned by observed city weeks.

    Entirely absent city-weeks must remain explicit rows with missing values;
    otherwise row-based lags can silently jump across a calendar gap.
    """
    weeks = pd.DatetimeIndex(pd.to_datetime(observed.dropna().unique())).sort_values()
    if weeks.empty:
        return weeks
    day_offsets = (weeks - weeks[0]).days
    if np.any(day_offsets % 7 != 0):
        raise ValueError("Observed weeks do not lie on a common 7-day calendar grid")
    return pd.date_range(weeks.min(), weeks.max(), freq="7D")


def load_counts(
    pathogens: list[str],
    counts_path: Path | None = None,
    *,
    cities: list[tuple[str, str, str]] | None = None,
) -> pd.DataFrame:
    path = counts_path or counts_weekly_path()
    frame = pd.read_csv(path, parse_dates=["week"])
    city_rows = _city_table(cities)
    province = {cid: prov for cid, prov, _ in city_rows}
    rows = []
    for cid, _, city in city_rows:
        sub = frame[frame["city"].eq(city) & frame["pathogen"].isin(pathogens)].copy()
        sub["city_id"] = cid
        sub["province"] = province[cid]
        rows.append(sub)
    return pd.concat(rows, ignore_index=True)


def load_climate(
    clim_dir: Path | None = None,
    *,
    cities: list[tuple[str, str, str]] | None = None,
) -> pd.DataFrame:
    base = clim_dir or climate_dir()
    frames = []
    for cid, province, city in _city_table(cities):
        path = base / f"{province}__{city}_W.csv"
        clim = pd.read_csv(path)
        date_col = "index" if "index" in clim.columns else clim.columns[0]
        clim = clim.rename(columns={date_col: "week"})
        clim["week"] = pd.to_datetime(clim["week"], errors="coerce")
        clim["city_id"] = cid
        keep = ["city_id", "week"] + [c for c in CLIMATE_CANDIDATES if c in clim.columns]
        frames.append(clim[keep])
    return pd.concat(frames, ignore_index=True)


def build_panel(
    pathogens: list[str],
    *,
    cities: list[tuple[str, str, str]] | None = None,
    min_tested: int | None = None,
) -> pd.DataFrame:
    """Build a complete city-week panel.

    ``min_tested`` gates logit/lag features (default MIN_TESTED). Weeks absent
    for every pathogen in a city are inserted as explicit missing rows before
    lag construction, so L1--L3 always mean 1--3 calendar weeks.
    """
    n_min = MIN_TESTED if min_tested is None else int(min_tested)
    city_rows = _city_table(cities)
    long = load_counts(pathogens, cities=city_rows)
    climate = load_climate(cities=city_rows)
    parts = []
    for cid, _, _ in city_rows:
        city_long = long[long["city_id"].eq(cid)].copy()
        weeks = pd.DataFrame({"week": _complete_week_grid(city_long["week"])})
        wide = weeks.copy()
        wide["city_id"] = cid
        for pathogen in pathogens:
            sub = city_long[city_long["pathogen"].eq(pathogen)][
                ["week", "n_tested", "n_positive"]
            ].rename(
                columns={
                    "n_tested": f"N_{pathogen}",
                    "n_positive": f"Y_{pathogen}",
                }
            )
            wide = wide.merge(sub, on="week", how="left")
            n = wide[f"N_{pathogen}"].to_numpy(dtype=float)
            y = wide[f"Y_{pathogen}"].to_numpy(dtype=float)
            valid = np.isfinite(n) & (n >= n_min) & np.isfinite(y)
            x = np.full(len(wide), np.nan)
            x[valid] = empirical_logit(y[valid], n[valid])
            wide[f"x_{pathogen}"] = x
            wide[f"valid_{pathogen}"] = valid
            wide[f"rate_{pathogen}"] = np.where(n > 0, y / n, np.nan)
            for lag in LAGS:
                wide[f"x_{pathogen}_L{lag}"] = wide[f"x_{pathogen}"].shift(lag)
        wide = wide.merge(climate[climate["city_id"].eq(cid)], on=["city_id", "week"], how="left")
        parts.append(wide)
    panel = pd.concat(parts, ignore_index=True)
    panel["week"] = pd.to_datetime(panel["week"])
    panel["year"] = panel["week"].dt.year.astype(int)
    woy = panel["week"].dt.isocalendar().week.astype(int).clip(1, 52)
    panel["week_of_year"] = woy
    panel["sin1"] = np.sin(2 * np.pi * woy / PERIOD)
    panel["cos1"] = np.cos(2 * np.pi * woy / PERIOD)
    panel["sin2"] = np.sin(4 * np.pi * woy / PERIOD)
    panel["cos2"] = np.cos(4 * np.pi * woy / PERIOD)
    panel["city_f"] = panel["city_id"].astype("category")
    panel["year_f"] = panel["year"].astype("category")
    return panel.sort_values(["city_id", "week"]).reset_index(drop=True)


def apply_positivity_ma_predictors(
    panel: pd.DataFrame,
    pathogens: list[str],
    *,
    k: int = 3,
    eps: float = 1e-4,
) -> pd.DataFrame:
    """Legacy: smooth-k predictors with raw weekly target kept in ``rate_*``.

    Matches ``R/17_weekly_joint_short_pooled.R::apply_positivity_ma_predictors``:
    ``rate_{pathogen}`` stays raw ``Y/N``; ``x`` becomes
    ``logit(mean(r_t..r_{t-k+1}))`` when all k rates are finite; own-lag columns
    are rebuilt from the new ``x``. Also writes ``rate_raw_*`` and
    ``rate_smooth{k}_*`` for clarity. Protocol tag:
    ``legacy: smooth predictors with raw weekly target``.
    """
    return apply_smooth_k_panel(panel, pathogens, k=k, eps=eps, set_rate_to_smooth=False)


def apply_smooth_k_panel(
    panel: pd.DataFrame,
    pathogens: list[str],
    *,
    k: int = 3,
    eps: float = 1e-4,
    set_rate_to_smooth: bool = False,
) -> pd.DataFrame:
    """Trailing k-week MA positivity for predictors (and optionally targets).

    Definition (no centred window, no future weeks, no fill across gaps)::

        smooth_k_rate(t) = mean(raw_rate(t-k+1), ..., raw_rate(t))

    only when all k raw rates in the window are finite. Predictors use
    ``x = logit(smooth)`` and lags ``x_L1..L3`` (lags of past smooth logits only).

    Columns written per pathogen:
      - ``rate_raw_{pathogen}``: raw weekly positivity Y/N
      - ``rate_smooth{k}_{pathogen}``: trailing MA target/predictor scale
      - ``rate_{pathogen}``: raw (default) or smooth if ``set_rate_to_smooth``
        (prefer ``rate_target_prefix(smooth_rate_prefix(k))`` instead of
        overwriting ``rate_*``)
      - ``x_{pathogen}``, ``x_*_L*``: logit of smooth and its lags
    """
    if int(k) < 2:
        raise ValueError("smooth window k must be >= 2")
    k = int(k)
    out = panel.sort_values(["city_id", "week"]).copy()
    parts: list[pd.DataFrame] = []
    for _, city in out.groupby("city_id", sort=False):
        city = city.sort_values("week").copy()
        day_gaps = city["week"].diff().dt.days.dropna()
        if not day_gaps.eq(7).all():
            raise ValueError(
                "apply_smooth_k_panel requires a complete 7-day city-week grid"
            )
        n = len(city)
        for pathogen in pathogens:
            y = city[f"Y_{pathogen}"].to_numpy(float)
            nn = city[f"N_{pathogen}"].to_numpy(float)
            valid = city[f"valid_{pathogen}"].to_numpy(bool)
            raw_ok = valid & np.isfinite(y) & np.isfinite(nn) & (nn > 0)
            rate = np.where(raw_ok, y / nn, np.nan)
            smooth = np.full(n, np.nan)
            if n >= k:
                for i in range(k - 1, n):
                    window = rate[(i - k + 1) : (i + 1)]
                    if np.all(np.isfinite(window)):
                        smooth[i] = float(np.mean(window))
            clipped = np.clip(smooth, eps, 1.0 - eps)
            x = np.where(np.isfinite(smooth), np.log(clipped / (1.0 - clipped)), np.nan)
            city[f"x_{pathogen}"] = x
            city[f"valid_{pathogen}"] = np.isfinite(x)
            city[f"rate_raw_{pathogen}"] = rate
            city[f"rate_smooth{k}_{pathogen}"] = smooth
            city[f"rate_{pathogen}"] = smooth if set_rate_to_smooth else rate
            for lag in LAGS:
                city[f"x_{pathogen}_L{lag}"] = city[f"x_{pathogen}"].shift(lag)
        parts.append(city)
    return pd.concat(parts, ignore_index=True).sort_values(["city_id", "week"]).reset_index(
        drop=True
    )


def apply_smooth_k_predictors_and_target(
    panel: pd.DataFrame,
    pathogens: list[str],
    *,
    k: int = 3,
    eps: float = 1e-4,
) -> pd.DataFrame:
    """Smooth-k predictors + Smooth-k target columns (``rate_*`` remains raw).

    Use with ``rate_target_prefix(smooth_rate_prefix(k))`` so training loss and
    MAE use ``rate_smooth{k}_*``. Protocol:
    ``smooth predictors with smooth-k target and smooth-k evaluation``.
    """
    return apply_smooth_k_panel(
        panel, pathogens, k=k, eps=eps, set_rate_to_smooth=False
    )


def select_climate(panel: pd.DataFrame, train_years: set[int] | None = None) -> list[str]:
    """Greedy collinearity prune in CLIMATE_PREFER order.

    Still used by all multitask runners. Walk candidates in prefer order;
    keep a column if train coverage >= 0.8 and |corr| with any kept column < 0.85.
    With the default order (temp_c first) this is stable; swapping prefer order
    can change which of a collinear pair survives.
    """
    years = train_years or TRAIN_YEARS
    available = [c for c in CLIMATE_PREFER if c in panel.columns]
    train = panel[panel["year"].isin(years)]
    keep: list[str] = []
    for col in available:
        if train[col].notna().mean() < 0.8:
            continue
        drop = False
        for prev in keep:
            corr = train[[col, prev]].corr().iloc[0, 1]
            if np.isfinite(corr) and abs(corr) >= 0.85:
                drop = True
                break
        if not drop:
            keep.append(col)
    return keep or available[:1]


def mask_own(
    panel: pd.DataFrame,
    target: str,
    climate_vars: list[str],
    years: set[int],
    *,
    require_l3: bool = True,
    min_tested: int | None = None,
    rate_prefix: str | None = None,
) -> pd.Series:
    """Own-lag complete cases only (do not require other pathogens).

    When a smooth-target prefix is active (or passed), also require a finite
    target rate so training/eval rows always have a defined Smooth-k outcome.
    """
    n_min = MIN_TESTED if min_tested is None else int(min_tested)
    prefix = RATE_PREFIX if rate_prefix is None else rate_prefix
    ok = (
        panel["year"].isin(years)
        & panel[f"N_{target}"].ge(n_min)
        & panel[f"Y_{target}"].notna()
        & panel[f"x_{target}_L1"].notna()
        & panel[f"x_{target}_L2"].notna()
    )
    if require_l3:
        ok &= panel[f"x_{target}_L3"].notna()
    target_col = f"{prefix}_{target}"
    if target_col in panel.columns:
        ok &= panel[target_col].notna() & np.isfinite(panel[target_col].to_numpy(float))
    for col in climate_vars:
        ok &= panel[col].notna()
    return ok


def mask_all(
    panel: pd.DataFrame,
    target: str,
    climate_vars: list[str],
    years: set[int],
    pathogens: list[str],
    *,
    require_l3: bool = True,
    min_tested: int | None = None,
) -> pd.Series:
    """Intersection: own lags + all other pathogens' lags present."""
    ok = mask_own(
        panel,
        target,
        climate_vars,
        years,
        require_l3=require_l3,
        min_tested=min_tested,
    )
    for pathogen in pathogens:
        if pathogen == target:
            continue
        for lag in LAGS:
            ok &= panel[f"x_{pathogen}_L{lag}"].notna()
    return ok


def score(obs: np.ndarray, hat: np.ndarray, n: np.ndarray) -> dict:
    ok = np.isfinite(obs) & np.isfinite(hat) & np.isfinite(n) & (n > 0)
    err = hat[ok] - obs[ok]
    return {
        "n": int(ok.sum()),
        "mae": float(np.mean(np.abs(err))) if ok.any() else float("nan"),
        "rmse": float(np.sqrt(np.mean(err**2))) if ok.any() else float("nan"),
        "bias": float(np.mean(err)) if ok.any() else float("nan"),
    }
