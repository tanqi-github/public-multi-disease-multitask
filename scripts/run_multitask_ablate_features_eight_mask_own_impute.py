"""Sensitivity: feature fusion on mask_own with mean-imputed cross lags (8 pathogens).

Addresses whether Linear/NN +cross underperformance on mask_all could be an
artifact of dropping incomplete rows. Here:

  - All models use mask_own (own-lag + climate complete; other pathogens not required).
  - Cross-feature models mean-impute missing x_{other}_L* from *train* column means.
  - Own / multitask models never see cross lags (no impute needed).

Writes:
  output/tables/weekly/multitask_rate_mae_eight/ablation_mask_own_mean_impute/
  docs/multitask_rate_mae/snapshots/eight/ablation_by_pathogen_mask_own_mean_impute.csv
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from multitask_rate.config import output_root  # noqa: E402
from multitask_rate.data import (  # noqa: E402
    LAGS,
    PATHOGENS_EIGHT,
    SEED,
    TEST_YEARS,
    TRAIN_YEARS,
    build_panel,
    mask_own,
    score,
    select_climate,
)
from multitask_rate.glm import (  # noqa: E402
    fit_binomial,
    fit_shared_binomial,
    predict_binomial,
    predict_shared_binomial,
    stack_own_lag_tasks,
)
from multitask_rate.models import SharedRateForecaster  # noqa: E402

PATHOGENS = list(PATHOGENS_EIGHT)
OUT = output_root(
    "tables", "weekly", "multitask_rate_mae_eight", "ablation_mask_own_mean_impute"
)
SNAPSHOT = REPO_ROOT / "docs" / "multitask_rate_mae" / "snapshots" / "eight"


def _cross_lag_cols(target: str) -> list[str]:
    cols: list[str] = []
    for pathogen in PATHOGENS:
        if pathogen == target:
            continue
        for lag in LAGS:
            cols.append(f"x_{pathogen}_L{lag}")
    return cols


def _impute_cross_lags(
    train: pd.DataFrame, test: pd.DataFrame, target: str
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Fill missing other-pathogen lags with train column means (own lags untouched)."""
    train = train.copy()
    test = test.copy()
    means: dict[str, float] = {}
    for col in _cross_lag_cols(target):
        mu = float(np.nanmean(train[col].to_numpy(float)))
        if not np.isfinite(mu):
            mu = 0.0
        means[col] = mu
        train[col] = train[col].fillna(mu)
        test[col] = test[col].fillna(mu)
    return train, test, means


def _feature_matrix(frame, climate_vars, *, target, use_cross):
    cols: list[str] = []
    if use_cross:
        for pathogen in PATHOGENS:
            for lag in LAGS:
                cols.append(f"x_{pathogen}_L{lag}")
    else:
        for lag in LAGS:
            cols.append(f"x_{target}_L{lag}")
    cols.extend(["sin1", "cos1", "sin2", "cos2", *climate_vars])
    return frame[cols].to_numpy(float), cols


def _fill_cross_lags_inplace(frame: pd.DataFrame, target: str, means: dict[str, float]) -> None:
    for col, mu in means.items():
        frame[col] = frame[col].fillna(mu)


def _train_means_for_target(panel, mask, target: str) -> dict[str, float]:
    means: dict[str, float] = {}
    for col in _cross_lag_cols(target):
        mu = float(np.nanmean(panel.loc[mask, col].to_numpy(float)))
        means[col] = mu if np.isfinite(mu) else 0.0
    return means


def _train_shared_nn(panel, climate_vars, *, use_cross):
    city_ids = sorted(panel["city_id"].unique())
    city_map = {cid: i for i, cid in enumerate(city_ids)}
    pathogen_map = {name: i for i, name in enumerate(PATHOGENS)}
    chunks = []
    cross_means_by_target: dict[str, dict[str, float]] = {}
    for target in PATHOGENS:
        mask = mask_own(panel, target, climate_vars, TRAIN_YEARS)
        sub = panel.loc[mask].copy()
        if use_cross:
            means = _train_means_for_target(panel, mask, target)
            cross_means_by_target[target] = means
            _fill_cross_lags_inplace(sub, target, means)
        sub["target"] = target
        x, cols = _feature_matrix(sub, climate_vars, target=target, use_cross=use_cross)
        chunks.append((sub.reset_index(drop=True), x, cols))
    cols = chunks[0][2]
    train = pd.concat([c[0] for c in chunks], ignore_index=True)
    x = np.vstack([c[1] for c in chunks])
    # Safety fill (should be rare after mean impute / mask_own)
    mean_fill = np.nanmean(x, axis=0)
    mean_fill = np.where(np.isfinite(mean_fill), mean_fill, 0.0)
    x = np.where(np.isfinite(x), x, mean_fill)
    mean = x.mean(axis=0)
    std = np.where(x.std(axis=0) > 1e-6, x.std(axis=0), 1.0)
    x = ((x - mean) / std).astype("float32")
    from multitask_rate.data import rate_col

    y = np.array(
        [getattr(row, rate_col(row.target)) for row in train.itertuples(index=False)],
        dtype="float32",
    )
    city = train["city_id"].map(city_map).to_numpy("int64")
    pathogen = train["target"].map(pathogen_map).to_numpy("int64")
    weight = np.sqrt(
        np.array(
            [getattr(row, f"N_{row.target}") for row in train.itertuples(index=False)],
            dtype="float32",
        ).clip(1, 400)
    )
    torch.manual_seed(SEED)
    model = SharedRateForecaster(x.shape[1], len(city_ids), len(PATHOGENS))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    xt, yt, ct, pt, wt = map(torch.tensor, (x, y, city, pathogen, weight))
    model.train()
    for _ in range(40):
        perm = torch.randperm(len(xt))
        for start in range(0, len(xt), 512):
            idx = perm[start : start + 512]
            pred = model(xt[idx], ct[idx], pt[idx])
            loss = (wt[idx] * (pred - yt[idx]).abs()).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model, {
        "cols": cols,
        "mean_fill": mean_fill,
        "mean": mean,
        "std": std,
        "city_map": city_map,
        "pathogen_map": pathogen_map,
        "use_cross": use_cross,
        "cross_means_by_target": cross_means_by_target,
    }


def _train_single_nn(panel, climate_vars, target: str):
    city_ids = sorted(panel["city_id"].unique())
    city_map = {cid: i for i, cid in enumerate(city_ids)}
    mask = mask_own(panel, target, climate_vars, TRAIN_YEARS)
    sub = panel.loc[mask].copy()
    x, cols = _feature_matrix(sub, climate_vars, target=target, use_cross=False)
    mean_fill = np.nanmean(x, axis=0)
    mean_fill = np.where(np.isfinite(mean_fill), mean_fill, 0.0)
    x = np.where(np.isfinite(x), x, mean_fill)
    mean = x.mean(axis=0)
    std = np.where(x.std(axis=0) > 1e-6, x.std(axis=0), 1.0)
    x = ((x - mean) / std).astype("float32")
    from multitask_rate.data import rate_col

    y = sub[rate_col(target)].to_numpy("float32")
    city = sub["city_id"].map(city_map).to_numpy("int64")
    pathogen = np.zeros(len(sub), dtype="int64")
    weight = np.sqrt(sub[f"N_{target}"].to_numpy("float32").clip(1, 400))
    torch.manual_seed(SEED)
    model = SharedRateForecaster(x.shape[1], len(city_ids), 1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    xt, yt, ct, pt, wt = map(torch.tensor, (x, y, city, pathogen, weight))
    model.train()
    for _ in range(40):
        perm = torch.randperm(len(xt))
        for start in range(0, len(xt), 512):
            idx = perm[start : start + 512]
            pred = model(xt[idx], ct[idx], pt[idx])
            loss = (wt[idx] * (pred - yt[idx]).abs()).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model, {
        "mean_fill": mean_fill,
        "mean": mean,
        "std": std,
        "city_map": city_map,
        "use_cross": False,
        "single_target": target,
    }


def _predict(model, stats, frame, target, climate_vars, *, single: bool):
    frame = frame.copy()
    if stats["use_cross"]:
        _fill_cross_lags_inplace(frame, target, stats["cross_means_by_target"][target])
    x, _ = _feature_matrix(
        frame, climate_vars, target=target, use_cross=bool(stats["use_cross"])
    )
    x = np.where(np.isfinite(x), x, stats["mean_fill"])
    x = ((x - stats["mean"]) / stats["std"]).astype("float32")
    city = frame["city_id"].map(stats["city_map"]).fillna(0).to_numpy("int64")
    if single:
        pathogen = np.zeros(len(frame), dtype="int64")
    else:
        pathogen = np.full(len(frame), stats["pathogen_map"][target], dtype="int64")
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(x), torch.tensor(city), torch.tensor(pathogen)).numpy()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.mkdir(parents=True, exist_ok=True)
    panel = build_panel(PATHOGENS)
    climate = select_climate(panel)
    print("climate:", climate, flush=True)
    print("pathogens:", PATHOGENS, flush=True)
    print("protocol: mask_own + mean impute cross lags", flush=True)

    n_train = {
        t: int(mask_own(panel, t, climate, TRAIN_YEARS).sum()) for t in PATHOGENS
    }
    n_test = {t: int(mask_own(panel, t, climate, TEST_YEARS).sum()) for t in PATHOGENS}
    print("n_train mask_own:", n_train, flush=True)
    print("n_test mask_own:", n_test, flush=True)

    print("train nn_multitask (shared, own lags)", flush=True)
    nn_mt, stats_mt = _train_shared_nn(panel, climate, use_cross=False)
    print("train nn_multi (shared, cross lags, mean-imputed)", flush=True)
    nn_cross, stats_cross = _train_shared_nn(panel, climate, use_cross=True)

    singles = {}
    for target in PATHOGENS:
        print(f"train nn_single {target}", flush=True)
        singles[target] = _train_single_nn(panel, climate, target)

    def train_mask(frame, target):
        return mask_own(frame, target, climate, TRAIN_YEARS)

    train_long = stack_own_lag_tasks(
        panel, PATHOGENS, climate, TRAIN_YEARS, train_mask
    )
    shared_fit, shared_cols, shared_rhs = fit_shared_binomial(train_long, climate)
    print(f"linear multitask n_train={len(train_long)}", flush=True)

    rows: list[dict] = []
    pred_rows: list[dict] = []
    for target in PATHOGENS:
        train = panel.loc[mask_own(panel, target, climate, TRAIN_YEARS)].copy()
        test = panel.loc[mask_own(panel, target, climate, TEST_YEARS)].copy()
        train["city_f"] = train["city_id"].astype(str)
        test["city_f"] = test["city_id"].astype(str)

        train_x, test_x, impute_means = _impute_cross_lags(train, test, target)
        n_miss_train = sum(
            int(panel.loc[mask_own(panel, target, climate, TRAIN_YEARS), col].isna().sum())
            for col in _cross_lag_cols(target)
        )
        n_miss_test = sum(
            int(panel.loc[mask_own(panel, target, climate, TEST_YEARS), col].isna().sum())
            for col in _cross_lag_cols(target)
        )

        fit0, c0, r0 = fit_binomial(train, target, climate, PATHOGENS, multi=False)
        fit1, c1, r1 = fit_binomial(train_x, target, climate, PATHOGENS, multi=True)
        p_m0 = predict_binomial(fit0, c0, r0, test)
        p_glm = predict_binomial(fit1, c1, r1, test_x)
        p_lin_mt = predict_shared_binomial(
            shared_fit, shared_cols, shared_rhs, test, target
        )
        m_s, st_s = singles[target]
        p_nn_single = _predict(m_s, st_s, test, target, climate, single=True)
        p_nn_mt = _predict(nn_mt, stats_mt, test, target, climate, single=False)
        p_nn_cross = _predict(nn_cross, stats_cross, test, target, climate, single=False)

        from multitask_rate.data import rate_col

        obs = test[rate_col(target)].to_numpy(float)
        n = test[f"N_{target}"].to_numpy(float)

        def lift(base, other):
            return (base - other) / base if base else float("nan")

        s0, s_glm, s_lmt = score(obs, p_m0, n), score(obs, p_glm, n), score(obs, p_lin_mt, n)
        s_ns, s_nmt, s_nc = (
            score(obs, p_nn_single, n),
            score(obs, p_nn_mt, n),
            score(obs, p_nn_cross, n),
        )
        assert s0["n"] == s_glm["n"] == s_lmt["n"] == s_ns["n"] == s_nmt["n"] == s_nc["n"]
        row = {
            "target": target,
            "n_train": n_train[target],
            "n_test": s0["n"],
            "n_cross_miss_cells_train": n_miss_train,
            "n_cross_miss_cells_test": n_miss_test,
            "mae_m0": s0["mae"],
            "mae_multi_glm": s_glm["mae"],
            "mae_linear_multitask": s_lmt["mae"],
            "mae_nn_single": s_ns["mae"],
            "mae_nn_multi": s_nc["mae"],
            "mae_nn_shared": s_nmt["mae"],
            "lift_feature_linear": lift(s0["mae"], s_glm["mae"]),
            "lift_linear_multitask_vs_m0": lift(s0["mae"], s_lmt["mae"]),
            "lift_nn_multi_vs_single": lift(s_ns["mae"], s_nc["mae"]),
            "lift_nn_shared_vs_single": lift(s_ns["mae"], s_nmt["mae"]),
            "lift_feature_nonlinear": lift(s_nmt["mae"], s_nc["mae"]),
            "n_impute_means": len(impute_means),
        }
        rows.append(row)
        for method, pred in (
            ("linear_own", p_m0),
            ("linear_cross", p_glm),
            ("linear_multitask", p_lin_mt),
            ("nn_own", p_nn_single),
            ("nn_cross", p_nn_cross),
            ("nn_multitask", p_nn_mt),
        ):
            pred_rows.append(
                {
                    "target": target,
                    "city_id": test["city_id"].to_numpy(),
                    "week": test["week"].to_numpy(),
                    "method": method,
                    "y_true": obs,
                    "y_pred": np.asarray(pred, dtype=float),
                    "N": n,
                }
            )
        print(json.dumps(row, indent=2, default=float), flush=True)

    summary = pd.DataFrame(rows)
    out_csv = OUT / "ablation_by_pathogen_mask_own_mean_impute.csv"
    summary.to_csv(out_csv, index=False, encoding="utf-8-sig")
    shutil.copy2(out_csv, SNAPSHOT / out_csv.name)
    method_summary = pd.DataFrame(
        [
            {
                "comparison": "Linear + cross features",
                "mean_lift": float(summary["lift_feature_linear"].mean()),
            },
            {
                "comparison": "Linear + multitask",
                "mean_lift": float(summary["lift_linear_multitask_vs_m0"].mean()),
            },
            {
                "comparison": "Neural + cross features",
                "mean_lift": float(summary["lift_nn_multi_vs_single"].mean()),
            },
            {
                "comparison": "Neural + multitask",
                "mean_lift": float(summary["lift_nn_shared_vs_single"].mean()),
            },
        ]
    )
    method_summary.to_csv(OUT / "method_summary.csv", index=False, encoding="utf-8-sig")
    shutil.copy2(OUT / "method_summary.csv", SNAPSHOT / "method_summary.csv")
    pred_frames = [pd.DataFrame(chunk) for chunk in pred_rows]
    preds = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
    preds.to_csv(OUT / "raw_predictions_by_method.csv", index=False, encoding="utf-8-sig")
    shutil.copy2(OUT / "raw_predictions_by_method.csv", SNAPSHOT / "raw_predictions_by_method.csv")
    pairing = summary[
        ["target", "n_train", "n_test", "n_cross_miss_cells_train", "n_cross_miss_cells_test"]
    ].copy()
    pairing["imputation"] = "train_column_mean_cross_lags_only"
    pairing["same_test_rows"] = True
    pairing.to_csv(OUT / "pairing_diagnostics.csv", index=False, encoding="utf-8-sig")
    shutil.copy2(OUT / "pairing_diagnostics.csv", SNAPSHOT / "pairing_diagnostics.csv")
    payload = {
        "protocol": "feature_fusion_vs_multitask_eight_mask_own_mean_impute",
        "pathogens": PATHOGENS,
        "mask": "mask_own",
        "cross_impute": "train_column_mean",
        "imputation": "train_period_column_mean_for_cross_lags; no test-period means",
        "climate_vars": climate,
        "seed": SEED,
        "n_train_total": int(sum(n_train.values())),
        "n_test_total": int(sum(n_test.values())),
        "mean_lifts": {
            "linear_cross_vs_own": float(summary["lift_feature_linear"].mean()),
            "linear_multitask_vs_own": float(
                summary["lift_linear_multitask_vs_m0"].mean()
            ),
            "nn_cross_vs_single": float(summary["lift_nn_multi_vs_single"].mean()),
            "nn_multitask_vs_single": float(summary["lift_nn_shared_vs_single"].mean()),
        },
        "note": (
            "Own vs +cross compared on identical mask_own rows; missing cross-lag "
            "cells filled with train means. Not a substitute for mask_all Table 1."
        ),
        "source_script": (
            "scripts/run_multitask_ablate_features_eight_mask_own_impute.py"
        ),
    }
    (OUT / "protocol.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    shutil.copy2(
        OUT / "protocol.json",
        SNAPSHOT / "ablation_mask_own_mean_impute_protocol.json",
    )
    print(summary.to_string(index=False), flush=True)
    print(json.dumps(payload["mean_lifts"], indent=2), flush=True)
    print(f"Wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
