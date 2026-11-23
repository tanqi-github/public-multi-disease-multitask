"""Weekly positivity-rate MAE: M0 vs multitask neural models (six pathogens).

Masks
-----
- mask_own: target own lags + climate (used for M0 and own-lag NNs)
- mask_all: intersection requiring all pathogens' lags (used only for
  multi_glm / cross-feature NN so those models have complete covariates)

Primary reported comparison is own-lag: M0 vs shared NN (nn_own), both on
mask_own. Cross-feature variants are secondary and evaluated on mask_all;
see also run_multitask_rate_mae_ablate_features.py for the 4-way ablation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from multitask_rate.config import output_root  # noqa: E402
from multitask_rate.data import (  # noqa: E402
    CITIES,
    LAGS,
    SEED,
    TEST_YEARS,
    TRAIN_YEARS,
    build_panel,
    mask_all,
    mask_own,
    score,
    select_climate,
)
from multitask_rate.glm import fit_binomial, predict_binomial  # noqa: E402
from multitask_rate.models import SharedRateForecaster  # noqa: E402

OUT_ROOT = output_root("tables", "weekly", "multitask_rate_mae_six")
PATHOGENS = ["IFV", "RSV", "HRV", "HAdV", "HMPV", "HPIV"]

# Back-compat aliases for ablation scripts that imported these names.
CLIMATE_CANDIDATES = ["temp_c", "rh_pct", "wdsp_ms", "prcp_mm"]


def mask_rows(panel, target, climate_vars, years):
    """Deprecated alias: historical intersection mask (mask_all)."""
    return mask_all(panel, target, climate_vars, years, PATHOGENS, require_l3=True)


def _prep_cats(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["city_f"] = out["city_id"].astype(str)
    out["year_f"] = out["year"].astype(str)
    return out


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
            raise ValueError("target required when use_cross=False")
        for lag in LAGS:
            cols.append(f"x_{target}_L{lag}")
    cols.extend(["sin1", "cos1", "sin2", "cos2", *climate_vars])
    return frame[cols].to_numpy(float), cols


def train_shared_rate_model(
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
        if use_cross:
            mask = mask_all(panel, target, climate_vars, TRAIN_YEARS, PATHOGENS)
        else:
            mask = mask_own(panel, target, climate_vars, TRAIN_YEARS)
        sub = panel.loc[mask].copy()
        sub["target"] = target
        x, cols = _feature_matrix(sub, climate_vars, target=target, use_cross=use_cross)
        chunks.append((sub.reset_index(drop=True), x, cols))
    cols = chunks[0][2]
    train = pd.concat([c[0] for c in chunks], ignore_index=True)
    x = np.vstack([c[1] for c in chunks])
    median = np.nanmedian(x, axis=0)
    median = np.where(np.isfinite(median), median, 0.0)
    x = np.where(np.isfinite(x), x, median)
    mean = x.mean(axis=0)
    std = np.where(x.std(axis=0) > 1e-6, x.std(axis=0), 1.0)
    x = ((x - mean) / std).astype("float32")
    y = np.array(
        [getattr(row, f"rate_{row.target}") for row in train.itertuples(index=False)],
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


def predict_shared(model, stats, frame, target, climate_vars) -> np.ndarray:
    x, _ = _feature_matrix(
        frame, climate_vars, target=target, use_cross=bool(stats["use_cross"])
    )
    x = np.where(np.isfinite(x), x, stats["median"])
    x = ((x - stats["mean"]) / stats["std"]).astype("float32")
    city = frame["city_id"].map(stats["city_map"]).fillna(0).to_numpy("int64")
    pathogen = np.full(len(frame), stats["pathogen_map"][target], dtype="int64")
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(x), torch.tensor(city), torch.tensor(pathogen)).numpy()


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    panel = build_panel(PATHOGENS)
    climate_vars = select_climate(panel)
    print("climate_vars:", climate_vars, flush=True)

    nn_own, stats_own = train_shared_rate_model(panel, climate_vars, use_cross=False)
    nn_multi, stats_multi = train_shared_rate_model(panel, climate_vars, use_cross=True)

    rows = []
    pred_frames = []
    for target in PATHOGENS:
        train_own = _prep_cats(panel.loc[mask_own(panel, target, climate_vars, TRAIN_YEARS)])
        test_own = _prep_cats(panel.loc[mask_own(panel, target, climate_vars, TEST_YEARS)])
        train_all = _prep_cats(
            panel.loc[mask_all(panel, target, climate_vars, TRAIN_YEARS, PATHOGENS)]
        )
        test_all = _prep_cats(
            panel.loc[mask_all(panel, target, climate_vars, TEST_YEARS, PATHOGENS)]
        )
        print(
            f"{target}: train_own={len(train_own)} test_own={len(test_own)} "
            f"train_all={len(train_all)} test_all={len(test_all)}",
            flush=True,
        )

        fit0, cols0, rhs0 = fit_binomial(
            train_own, target, climate_vars, PATHOGENS, multi=False
        )
        fit1, cols1, rhs1 = fit_binomial(
            train_all, target, climate_vars, PATHOGENS, multi=True
        )
        # Fair multi_glm vs M0 on intersection:
        fit0_all, cols0_all, rhs0_all = fit_binomial(
            train_all, target, climate_vars, PATHOGENS, multi=False
        )

        p0_own = predict_binomial(fit0, cols0, rhs0, test_own)
        p_nn_own = predict_shared(nn_own, stats_own, test_own, target, climate_vars)
        p0_all = predict_binomial(fit0_all, cols0_all, rhs0_all, test_all)
        p1_all = predict_binomial(fit1, cols1, rhs1, test_all)
        p_nn_multi = predict_shared(nn_multi, stats_multi, test_all, target, climate_vars)

        obs_own = test_own[f"rate_{target}"].to_numpy(float)
        n_own = test_own[f"N_{target}"].to_numpy(float)
        obs_all = test_all[f"rate_{target}"].to_numpy(float)
        n_all = test_all[f"N_{target}"].to_numpy(float)

        s0 = score(obs_own, p0_own, n_own)
        sn_own = score(obs_own, p_nn_own, n_own)
        s0_all = score(obs_all, p0_all, n_all)
        s1 = score(obs_all, p1_all, n_all)
        sn_multi = score(obs_all, p_nn_multi, n_all)

        def lift(base, other):
            return (base - other) / base if base else float("nan")

        row = {
            "target": target,
            "n_test_own": s0["n"],
            "n_test_all": s0_all["n"],
            "mae_m0": s0["mae"],
            "mae_nn_own": sn_own["mae"],
            "mae_lift_nn_own_vs_m0": lift(s0["mae"], sn_own["mae"]),
            "mae_m0_on_intersection": s0_all["mae"],
            "mae_multi_glm": s1["mae"],
            "mae_multi_nn": sn_multi["mae"],
            "mae_lift_multi_glm": lift(s0_all["mae"], s1["mae"]),
            "mae_lift_multi_nn": lift(s0_all["mae"], sn_multi["mae"]),
            "rmse_m0": s0["rmse"],
            "rmse_nn_own": sn_own["rmse"],
            "rmse_multi_glm": s1["rmse"],
            "rmse_multi_nn": sn_multi["rmse"],
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False, indent=2), flush=True)
        pred_frames.append(
            pd.DataFrame(
                {
                    "target": target,
                    "city_id": test_own["city_id"].to_numpy(),
                    "week": test_own["week"].to_numpy(),
                    "year": test_own["year"].to_numpy(),
                    "y_rate": obs_own,
                    "N": n_own,
                    "p_m0": p0_own,
                    "p_nn_own": p_nn_own,
                    "eval_mask": "own",
                }
            )
        )

    summary = pd.DataFrame(rows).sort_values("mae_lift_nn_own_vs_m0", ascending=False)
    preds = pd.concat(pred_frames, ignore_index=True)
    summary.to_csv(OUT_ROOT / "test_mae_by_pathogen.csv", index=False, encoding="utf-8-sig")
    preds.to_csv(OUT_ROOT / "test_predictions.csv", index=False, encoding="utf-8-sig")
    (OUT_ROOT / "protocol.json").write_text(
        json.dumps(
            {
                "protocol": "train_2009_2015_test_2016_2019_weekly_rate_mae",
                "masks": {
                    "mask_own": "M0 and nn_own (primary)",
                    "mask_all": "multi_glm / multi_nn and M0_on_intersection (secondary)",
                },
                "m0": "Binomial GLM: city + Fourier×city + climate + own L1-L3 (no year FE)",
                "nn_own": "shared MLP, own lags only, mask_own",
                "multi_glm": "M0 + other-pathogen L1-L3, mask_all",
                "multi_nn": "shared MLP + cross lags, mask_all",
                "year_fe_note": "No year FE in GLM or NN (train/test years disjoint).",
                "climate_note": (
                    "select_climate: greedy prune in prefer order "
                    "[temp_c, rh_pct, wdsp_ms, prcp_mm], drop if |corr|>=0.85"
                ),
                "cities": [c[0] for c in CITIES],
                "pathogens": PATHOGENS,
                "climate_vars": climate_vars,
                "legacy_snapshots_note": (
                    "docs/multitask_rate_mae/snapshots/six/* were produced under "
                    "the pre-fix intersection mask for all models; numbers remain "
                    "citable as that protocol. Re-run this script for mask_own primary."
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(summary.to_string(index=False), flush=True)
    print(f"Wrote {OUT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
