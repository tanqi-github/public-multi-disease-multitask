"""Binomial GLM M0 / multi_glm / shared linear-multitask helpers."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix

from multitask_rate.data import LAGS


class GLMDidNotConverge(RuntimeError):
    """Raised when a binomial GLM fails to converge.

    Callers stop before writing partial outputs. ``target`` is the pathogen
    for per-target fits and ``pooled`` for stacked shared fits.
    """

    def __init__(self, method: str, target: str | None = None):
        self.method = method
        self.target = target if target is not None else "pooled"
        super().__init__(
            f"GLM did not converge: method={self.method} target={self.target}"
        )


def _converged_flag(result) -> bool:
    if hasattr(result, "converged"):
        return bool(result.converged)
    ret = getattr(result, "mle_retvals", None) or {}
    if isinstance(ret, dict) and "converged" in ret:
        return bool(ret["converged"])
    return False


def _require_converged(result, *, method: str, target: str | None = None) -> None:
    if not _converged_flag(result):
        raise GLMDidNotConverge(method, target)


def formula(target: str, climate_vars: list[str], pathogens: list[str], multi: bool) -> str:
    # No year FE: train/test years are disjoint (2009–2015 vs 2016–2019),
    # so year dummies cannot transfer without an extrapolation hack.
    # Own history uses the same L1–L3 lags as the neural models (LAGS).
    terms = [
        "city_f",
        "sin1:city_f",
        "cos1:city_f",
        "sin2:city_f",
        "cos2:city_f",
        *climate_vars,
        *[f"x_{target}_L{lag}" for lag in LAGS],
    ]
    if multi:
        for pathogen in pathogens:
            if pathogen == target:
                continue
            for lag in LAGS:
                terms.append(f"x_{pathogen}_L{lag}")
    return " + ".join(terms)


def shared_formula(climate_vars: list[str], *, with_pathogen: bool = True) -> str:
    """Pooled linear multitask: optional pathogen FE + shared city/season/climate/own-lag slopes."""
    terms: list[str] = []
    if with_pathogen:
        terms.append("pathogen_f")
    terms.extend(
        [
            "city_f",
            "sin1:city_f",
            "cos1:city_f",
            "sin2:city_f",
            "cos2:city_f",
            *climate_vars,
            *[f"own_L{lag}" for lag in LAGS],
        ]
    )
    return " + ".join(terms)


def _eta_from_design(result, design_columns: list[str], X: pd.DataFrame) -> np.ndarray:
    beta = result.params
    eta = np.zeros(len(X), dtype=float)
    for col in design_columns:
        if col in X.columns:
            eta += X[col].to_numpy(float) * float(beta.get(col, 0.0))
    return eta


def _fit_binomial_design(
    train_long: pd.DataFrame,
    rhs: str,
    *,
    freq_weights: np.ndarray | None = None,
    offset: np.ndarray | None = None,
    method: str = "linear_shared",
    target: str | None = None,
):
    from multitask_rate.data import uses_smooth_target

    X = dmatrix(rhs, train_long, return_type="dataframe")
    n = train_long["N"].to_numpy(float)
    if uses_smooth_target() and "rate" in train_long.columns:
        # Fractional logit: train directly on Smooth-k positivity in (0,1).
        endog = np.clip(train_long["rate"].to_numpy(float), 1e-6, 1.0 - 1e-6)
        vw = n.astype(float)
        if freq_weights is not None:
            vw = vw * np.asarray(freq_weights, dtype=float)
        model = sm.GLM(
            endog,
            X,
            family=sm.families.Binomial(),
            var_weights=vw,
            offset=offset,
        )
    else:
        y = train_long["Y"].to_numpy(float)
        endog = np.column_stack([y, np.maximum(n - y, 0.0)])
        model = sm.GLM(
            endog,
            X,
            family=sm.families.Binomial(),
            freq_weights=freq_weights,
            offset=offset,
        )
    result = model.fit(maxiter=200, disp=0)
    _require_converged(result, method=method, target=target)
    return result, list(X.columns), rhs


def stack_own_lag_tasks(
    panel: pd.DataFrame,
    pathogens: list[str],
    climate_vars: list[str],
    years: set[int],
    row_mask: Callable[[pd.DataFrame, str], pd.Series],
) -> pd.DataFrame:
    """Long-format rows for shared GLM: one row per (city, week, pathogen)."""
    from multitask_rate.data import rate_col, uses_smooth_target

    chunks: list[pd.DataFrame] = []
    keep = ["city_id", "week", "year", "sin1", "cos1", "sin2", "cos2", *climate_vars]
    for pathogen in pathogens:
        mask = row_mask(panel, pathogen) & panel["year"].isin(years)
        sub = panel.loc[mask, keep].copy()
        sub["pathogen"] = pathogen
        sub["Y"] = panel.loc[mask, f"Y_{pathogen}"].to_numpy(float)
        sub["N"] = panel.loc[mask, f"N_{pathogen}"].to_numpy(float)
        if uses_smooth_target():
            sub["rate"] = panel.loc[mask, rate_col(pathogen)].to_numpy(float)
        for lag in LAGS:
            sub[f"own_L{lag}"] = panel.loc[mask, f"x_{pathogen}_L{lag}"].to_numpy(float)
        chunks.append(sub)
    out = pd.concat(chunks, ignore_index=True)
    out["city_f"] = out["city_id"].astype(str)
    out["pathogen_f"] = out["pathogen"].astype(str)
    return out


def fit_binomial(
    train: pd.DataFrame,
    target: str,
    climate_vars: list[str],
    pathogens: list[str],
    multi: bool,
):
    from multitask_rate.data import rate_col, uses_smooth_target

    rhs = formula(target, climate_vars, pathogens, multi)
    X = dmatrix(rhs, train, return_type="dataframe")
    n = train[f"N_{target}"].to_numpy(float)
    if uses_smooth_target():
        endog = np.clip(train[rate_col(target)].to_numpy(float), 1e-6, 1.0 - 1e-6)
        model = sm.GLM(
            endog, X, family=sm.families.Binomial(), var_weights=n
        )
    else:
        y = train[f"Y_{target}"].to_numpy(float)
        endog = np.column_stack([y, np.maximum(n - y, 0.0)])
        model = sm.GLM(endog, X, family=sm.families.Binomial())
    result = model.fit(maxiter=200, disp=0)
    _require_converged(
        result,
        method="linear_cross" if multi else "linear_own",
        target=target,
    )
    return result, list(X.columns), rhs


def predict_binomial(
    result,
    design_columns: list[str],
    rhs: str,
    frame: pd.DataFrame,
) -> np.ndarray:
    """Predict rates using train design columns only (no year FE / year_fill)."""
    data = frame.copy()
    data["city_f"] = (
        data["city_f"].astype(str) if "city_f" in data.columns else data["city_id"].astype(str)
    )
    X = dmatrix(rhs, data, return_type="dataframe")
    beta = result.params
    eta = np.zeros(len(X), dtype=float)
    for col in design_columns:
        if col in X.columns:
            eta += X[col].to_numpy(float) * float(beta.get(col, 0.0))
    return 1.0 / (1.0 + np.exp(-np.clip(eta, -20, 20)))


def fit_shared_binomial(
    train_long: pd.DataFrame,
    climate_vars: list[str],
    *,
    freq_weights: np.ndarray | None = None,
    method: str = "linear_multitask",
):
    """Hard-share linear multitask: one Binomial GLM on stacked pathogen tasks."""
    rhs = shared_formula(climate_vars, with_pathogen=True)
    return _fit_binomial_design(
        train_long, rhs, freq_weights=freq_weights, method=method
    )


def fit_shared_binomial_kendall(
    train_long: pd.DataFrame,
    climate_vars: list[str],
    *,
    n_rounds: int = 2,
):
    """Linear Kendall-style task reweighting.

    Fit hard-share, estimate per-pathogen residual scale on the rate scale,
    then refit with freq_weights ∝ 1/σ² (homoscedastic uncertainty weighting).
    Hypernetwork has no linear counterpart; this is the linear multitask-balancing analog.
    """
    result, cols, rhs = fit_shared_binomial(
        train_long, climate_vars, method="linear_kendall"
    )
    for _ in range(n_rounds):
        X = dmatrix(rhs, train_long, return_type="dataframe")
        eta = _eta_from_design(result, cols, X)
        pred = 1.0 / (1.0 + np.exp(-np.clip(eta, -20, 20)))
        if "rate" in train_long.columns:
            rate = train_long["rate"].to_numpy(float)
        else:
            rate = train_long["Y"].to_numpy(float) / np.maximum(
                train_long["N"].to_numpy(float), 1.0
            )
        abs_err = np.abs(pred - rate)
        sig2 = train_long.assign(_e=abs_err).groupby("pathogen")["_e"].transform(
            lambda s: float(np.maximum(np.mean(s**2), 1e-8))
        )
        # Equalize task influence: within-pathogen mean weight ≈ 1/σ², then renormalize.
        w = (1.0 / sig2.to_numpy(float)).astype(float)
        w = w * (len(w) / w.sum())
        result, cols, rhs = fit_shared_binomial(
            train_long, climate_vars, freq_weights=w, method="linear_kendall"
        )
    return result, cols, rhs


def fit_shared_binomial_staged(train_long: pd.DataFrame, climate_vars: list[str]):
    """Linear staged city→pathogen sharing.

    Stage A: shared city/season/climate/own-lag slopes, no pathogen FE.
    Stage B: keep Stage-A predictor as offset; estimate pathogen FE only.
    """
    rhs_a = shared_formula(climate_vars, with_pathogen=False)
    result_a, cols_a, _ = _fit_binomial_design(
        train_long, rhs_a, method="linear_staged"
    )
    X_a = dmatrix(rhs_a, train_long, return_type="dataframe")
    offset = _eta_from_design(result_a, cols_a, X_a)
    result_b, cols_b, rhs_b = _fit_binomial_design(
        train_long, "pathogen_f", offset=offset, method="linear_staged"
    )
    return {
        "stage_a": (result_a, cols_a, rhs_a),
        "stage_b": (result_b, cols_b, rhs_b),
    }


def _prepare_shared_frame(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    data = frame.copy()
    data["city_f"] = (
        data["city_f"].astype(str) if "city_f" in data.columns else data["city_id"].astype(str)
    )
    data["pathogen_f"] = target
    for lag in LAGS:
        data[f"own_L{lag}"] = data[f"x_{target}_L{lag}"].to_numpy(float)
    return data


def predict_shared_binomial(
    result,
    design_columns: list[str],
    rhs: str,
    frame: pd.DataFrame,
    target: str,
) -> np.ndarray:
    """Predict for one pathogen using the shared linear-multitask GLM."""
    data = _prepare_shared_frame(frame, target)
    X = dmatrix(rhs, data, return_type="dataframe")
    eta = _eta_from_design(result, design_columns, X)
    return 1.0 / (1.0 + np.exp(-np.clip(eta, -20, 20)))


def predict_shared_binomial_staged(
    staged: dict,
    frame: pd.DataFrame,
    target: str,
) -> np.ndarray:
    result_a, cols_a, rhs_a = staged["stage_a"]
    result_b, cols_b, rhs_b = staged["stage_b"]
    data = _prepare_shared_frame(frame, target)
    X_a = dmatrix(rhs_a, data, return_type="dataframe")
    offset = _eta_from_design(result_a, cols_a, X_a)
    X_b = dmatrix(rhs_b, data, return_type="dataframe")
    eta = offset + _eta_from_design(result_b, cols_b, X_b)
    return 1.0 / (1.0 + np.exp(-np.clip(eta, -20, 20)))
