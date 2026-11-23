"""Ablate whether multi_nn MAE lift comes from cross-pathogen features or the NN.

Models on the SAME rows (mask_all / intersection), so cross-lag models
are comparable. Primary own-lag metrics (mask_own) live in the 6p main script.

  M0                 : own lags only, Binomial GLM
  multi_glm          : own + cross lags, Binomial GLM
  linear_multitask   : stacked tasks; shared-slope Binomial GLM (own lags)
  nn_own             : own lags only, shared MLP rate head
  nn_multi           : own + cross lags, shared MLP rate head  (previous multi_nn)

Then:
  feature effect (linear)     = lift(multi_glm vs M0)
  feature effect (nonlinear)  = lift(nn_multi vs nn_own)
  model effect (no cross)     = lift(nn_own vs M0)
  model effect (with cross)   = lift(nn_multi vs multi_glm)
  linear multitask vs M0      = lift(linear_multitask vs M0)

"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import numpy as np
import pandas as pd
import torch

from multitask_rate.data import (
    LAGS,
    SEED,
    TEST_YEARS,
    TRAIN_YEARS,
    mask_all,
    score,
    select_climate,
)
from multitask_rate.glm import (
    fit_binomial,
    fit_shared_binomial,
    predict_binomial,
    predict_shared_binomial,
    stack_own_lag_tasks,
)
from multitask_rate.models import SharedRateForecaster
from run_multitask_rate_mae_6pathogens import OUT_ROOT, PATHOGENS
from multitask_rate.data import build_panel as _build_panel

def build_panel():
    return _build_panel(PATHOGENS)


# Feature ablation compares four models on the SAME rows -> mask_all
# (intersection). Own-lag-only primary metrics live in the main 6p script.


ABLATION_ROOT = OUT_ROOT / "ablation_model_vs_features"


def _feature_matrix(
    frame: pd.DataFrame,
    climate_vars: list[str],
    *,
    target: str | None,
    use_cross: bool,
) -> tuple[np.ndarray, list[str]]:
    cols: list[str] = []
    if use_cross:
        for pathogen in PATHOGENS:
            for lag in LAGS:
                cols.append(f"x_{pathogen}_L{lag}")
    else:
        if target is None:
            raise ValueError("target is required when use_cross=False")
        for lag in LAGS:
            cols.append(f"x_{target}_L{lag}")
    cols.extend(["sin1", "cos1", "sin2", "cos2", *climate_vars])
    return frame[cols].to_numpy(float), cols


def train_nn(
    panel: pd.DataFrame,
    climate_vars: list[str],
    *,
    use_cross: bool,
) -> tuple[SharedRateForecaster, dict]:
    city_ids = sorted(panel["city_id"].unique())
    city_map = {cid: i for i, cid in enumerate(city_ids)}
    pathogen_map = {name: i for i, name in enumerate(PATHOGENS)}
    chunks = []
    for target in PATHOGENS:
        mask = mask_all(panel, target, climate_vars, TRAIN_YEARS, PATHOGENS)
        sub = panel.loc[mask].copy()
        sub["target"] = target
        x, cols = _feature_matrix(
            sub, climate_vars, target=target, use_cross=use_cross
        )
        sub = sub.reset_index(drop=True)
        chunks.append((sub, x, cols))

    # All targets must share the same column layout.
    cols = chunks[0][2]
    train = pd.concat([chunk[0] for chunk in chunks], ignore_index=True)
    x = np.vstack([chunk[1] for chunk in chunks])
    median = np.nanmedian(x, axis=0)
    median = np.where(np.isfinite(median), median, 0.0)
    x = np.where(np.isfinite(x), x, median)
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
        "median": median,
        "mean": mean,
        "std": std,
        "city_map": city_map,
        "pathogen_map": pathogen_map,
        "use_cross": use_cross,
    }


def predict_nn(model, stats, frame, target, climate_vars) -> np.ndarray:
    x, _ = _feature_matrix(
        frame,
        climate_vars,
        target=target,
        use_cross=bool(stats["use_cross"]),
    )
    x = np.where(np.isfinite(x), x, stats["median"])
    x = ((x - stats["mean"]) / stats["std"]).astype("float32")
    city = frame["city_id"].map(stats["city_map"]).fillna(0).to_numpy("int64")
    pathogen = np.full(len(frame), stats["pathogen_map"][target], dtype="int64")
    model.eval()
    with torch.no_grad():
        return model(
            torch.tensor(x), torch.tensor(city), torch.tensor(pathogen)
        ).numpy()


def main() -> None:
    ABLATION_ROOT.mkdir(parents=True, exist_ok=True)
    panel = build_panel()
    climate_vars = select_climate(panel)
    print("climate:", climate_vars, flush=True)

    nn_own, stats_own = train_nn(panel, climate_vars, use_cross=False)
    nn_multi, stats_multi = train_nn(panel, climate_vars, use_cross=True)

    def shared_train_mask(frame: pd.DataFrame, target: str) -> pd.Series:
        return mask_all(frame, target, climate_vars, TRAIN_YEARS, PATHOGENS)

    train_long = stack_own_lag_tasks(
        panel, PATHOGENS, climate_vars, TRAIN_YEARS, shared_train_mask
    )
    shared_fit, shared_cols, shared_rhs = fit_shared_binomial(train_long, climate_vars)

    rows = []
    for target in PATHOGENS:
        train_mask = mask_all(panel, target, climate_vars, TRAIN_YEARS, PATHOGENS)
        test_mask = mask_all(panel, target, climate_vars, TEST_YEARS, PATHOGENS)
        train = panel.loc[train_mask].copy()
        test = panel.loc[test_mask].copy()
        train["city_f"] = train["city_id"].astype(str)
        train["year_f"] = train["year"].astype(str)
        test["city_f"] = test["city_id"].astype(str)
        test["year_f"] = test["year"].astype(str)

        fit0, cols0, rhs0 = fit_binomial(train, target, climate_vars, PATHOGENS, multi=False)
        fit1, cols1, rhs1 = fit_binomial(train, target, climate_vars, PATHOGENS, multi=True)
        p_m0 = predict_binomial(fit0, cols0, rhs0, test)
        p_glm = predict_binomial(fit1, cols1, rhs1, test)
        p_lin_mt = predict_shared_binomial(
            shared_fit, shared_cols, shared_rhs, test, target
        )
        p_nn_own = predict_nn(nn_own, stats_own, test, target, climate_vars)
        p_nn_multi = predict_nn(nn_multi, stats_multi, test, target, climate_vars)

        from multitask_rate.data import rate_col

        obs = test[rate_col(target)].to_numpy(float)
        n = test[f"N_{target}"].to_numpy(float)
        s_m0 = score(obs, p_m0, n)
        s_glm = score(obs, p_glm, n)
        s_lin_mt = score(obs, p_lin_mt, n)
        s_own = score(obs, p_nn_own, n)
        s_multi = score(obs, p_nn_multi, n)

        def lift(base, other):
            return (base - other) / base if base else float("nan")

        row = {
            "target": target,
            "n_test": s_m0["n"],
            "mae_m0": s_m0["mae"],
            "mae_multi_glm": s_glm["mae"],
            "mae_linear_multitask": s_lin_mt["mae"],
            "mae_nn_own": s_own["mae"],
            "mae_nn_multi": s_multi["mae"],
            "lift_feature_linear": lift(s_m0["mae"], s_glm["mae"]),
            "lift_linear_multitask_vs_m0": lift(s_m0["mae"], s_lin_mt["mae"]),
            "lift_feature_nonlinear": lift(s_own["mae"], s_multi["mae"]),
            "lift_model_no_cross": lift(s_m0["mae"], s_own["mae"]),
            "lift_model_with_cross": lift(s_glm["mae"], s_multi["mae"]),
            "lift_nn_multi_vs_m0": lift(s_m0["mae"], s_multi["mae"]),
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False, indent=2), flush=True)

    summary = pd.DataFrame(rows)
    summary.to_csv(
        ABLATION_ROOT / "ablation_by_pathogen.csv",
        index=False,
        encoding="utf-8-sig",
    )
    # Focus pathogens that previously showed NN gains.
    focus = summary[summary["target"].isin(["HRV", "HMPV", "HPIV", "IFV", "RSV", "HAdV"])]
    verdict = {
        "question": "Is the multi_nn MAE lift from features or from the model?",
        "eval_mask": "mask_all (intersection) so cross-feature models are comparable",
        "design": {
            "M0": "own lags, linear GLM",
            "multi_glm": "own+cross lags, linear GLM",
            "linear_multitask": "stacked tasks; shared-slope linear GLM, own lags",
            "nn_own": "own lags only, shared MLP",
            "nn_multi": "own+cross lags, shared MLP",
        },
        "mean_lifts": {
            "feature_linear_mean": float(summary["lift_feature_linear"].mean()),
            "linear_multitask_vs_m0_mean": float(
                summary["lift_linear_multitask_vs_m0"].mean()
            ),
            "feature_nonlinear_mean": float(summary["lift_feature_nonlinear"].mean()),
            "model_no_cross_mean": float(summary["lift_model_no_cross"].mean()),
            "model_with_cross_mean": float(summary["lift_model_with_cross"].mean()),
            "nn_multi_vs_m0_mean": float(summary["lift_nn_multi_vs_m0"].mean()),
        },
        "hrv": summary.loc[summary["target"].eq("HRV")].iloc[0].to_dict(),
        "interpretation_rule": (
            "If multi_glm≈M0 but nn_multi<<M0, lift is mostly model/nonlinearity/"
            "shared learning, not merely adding cross-pathogen columns. "
            "If nn_multi≈nn_own, cross features add little inside the NN."
        ),
    }
    (ABLATION_ROOT / "verdict.json").write_text(
        json.dumps(verdict, ensure_ascii=False, indent=2, default=float),
        encoding="utf-8",
    )
    print(summary.to_string(index=False), flush=True)
    print("mean lifts:", json.dumps(verdict["mean_lifts"], indent=2), flush=True)
    print(f"Wrote {ABLATION_ROOT}", flush=True)


if __name__ == "__main__":
    main()
