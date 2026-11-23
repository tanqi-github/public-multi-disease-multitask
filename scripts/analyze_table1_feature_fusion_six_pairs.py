"""Pair-level significance for paper Table 1 (six pathogens, mask_all).

Table 1 = feature fusion vs multitask on the intersection sample:
  Linear Own / +cross / +multitask / NN Own (single) / NN+cross / NN+multitask

Retrains under the same protocol / seed as
``run_multitask_rate_mae_ablate_features.py`` (+ per-pathogen NN Own as in
``run_multitask_ablate_features_eight.py``), pairs week-level predictions,
reproduces committed pathogen MAE / Lift, and reports asymptotic 95% CIs for
mean(loss_diff) = AE_baseline − AE_method.

Does **not** overwrite committed snapshots under
``docs/multitask_rate_mae/snapshots/six/``.

Writes:
  docs/multitask_rate_mae/snapshots/table1_feature_fusion_six_pair_analysis/
  output/tables/weekly/multitask_table1_feature_fusion_six_pair_analysis/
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
from multitask_rate.data import (
    rate_col,  # noqa: E402
    LAGS,
    PATHOGENS_SIX,
    SEED,
    TEST_YEARS,
    TRAIN_YEARS,
    build_panel,
    mask_all,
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

PATHOGENS = list(PATHOGENS_SIX)
OUT = output_root("tables", "weekly", "multitask_table1_feature_fusion_six_pair_analysis")
SNAPSHOT = (
    REPO_ROOT
    / "docs"
    / "multitask_rate_mae"
    / "snapshots"
    / "table1_feature_fusion_six_pair_analysis"
)
COMMITTED_ABLATION = (
    REPO_ROOT / "docs" / "multitask_rate_mae" / "snapshots" / "six" / "ablation_by_pathogen.csv"
)
COMMITTED_SINGLE = (
    REPO_ROOT
    / "docs"
    / "multitask_rate_mae"
    / "snapshots"
    / "six"
    / "all_pathogens_single_vs_shared.csv"
)
MAE_ATOL = 1e-10
LIFT_ATOL = 1e-10
Z95 = 1.96

# method -> (baseline_key, paper column)
COMPARISONS = {
    "linear_cross": ("linear_own", "Linear + cross features"),
    "linear_multitask": ("linear_own", "Linear + multitask"),
    "nn_cross": ("nn_own_single", "NN + cross features"),
    "nn_multitask": ("nn_own_single", "NN + multitask"),
}

BASELINE_LABEL = {
    "linear_own": "Linear Own",
    "nn_own_single": "NN Own",
}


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


def _train_shared_nn(panel, climate_vars, *, use_cross):
    city_ids = sorted(panel["city_id"].unique())
    city_map = {cid: i for i, cid in enumerate(city_ids)}
    pathogen_map = {name: i for i, name in enumerate(PATHOGENS)}
    chunks = []
    for target in PATHOGENS:
        mask = mask_all(panel, target, climate_vars, TRAIN_YEARS, PATHOGENS)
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


def _train_single_nn(panel, climate_vars, target: str):
    city_ids = sorted(panel["city_id"].unique())
    city_map = {cid: i for i, cid in enumerate(city_ids)}
    mask = mask_all(panel, target, climate_vars, TRAIN_YEARS, PATHOGENS)
    sub = panel.loc[mask].copy()
    x, cols = _feature_matrix(sub, climate_vars, target=target, use_cross=False)
    median = np.nanmedian(x, axis=0)
    median = np.where(np.isfinite(median), median, 0.0)
    x = np.where(np.isfinite(x), x, median)
    mean = x.mean(axis=0)
    std = np.where(x.std(axis=0) > 1e-6, x.std(axis=0), 1.0)
    x = ((x - mean) / std).astype("float32")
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
        "median": median,
        "mean": mean,
        "std": std,
        "city_map": city_map,
        "use_cross": False,
        "single_target": target,
    }


def _predict_nn(model, stats, frame, target, climate_vars, *, single: bool):
    x, _ = _feature_matrix(
        frame, climate_vars, target=target, use_cross=bool(stats["use_cross"])
    )
    x = np.where(np.isfinite(x), x, stats["median"])
    x = ((x - stats["mean"]) / stats["std"]).astype("float32")
    city = frame["city_id"].map(stats["city_map"]).fillna(0).to_numpy("int64")
    if single:
        pathogen = np.zeros(len(frame), dtype="int64")
    else:
        pathogen = np.full(len(frame), stats["pathogen_map"][target], dtype="int64")
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(x), torch.tensor(city), torch.tensor(pathogen)).numpy()


def asymptotic_mean_ci(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return {
            "mean": float("nan"),
            "se": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "n": 0,
        }
    mean = float(np.mean(x))
    if n == 1:
        return {
            "mean": mean,
            "se": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "n": 1,
        }
    se = float(np.std(x, ddof=1) / np.sqrt(n))
    return {
        "mean": mean,
        "se": se,
        "ci95_low": mean - Z95 * se,
        "ci95_high": mean + Z95 * se,
        "n": n,
    }


def verdict_from_ci(lo: float, hi: float) -> str:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "unknown"
    if lo > 0:
        return "better"
    if hi < 0:
        return "worse"
    return "ns"


def equal_weight_pathogen_mae(abs_err: pd.Series, pathogen: pd.Series) -> tuple[float, int, int]:
    maes = []
    ns = []
    for _, g in abs_err.groupby(pathogen):
        v = g.to_numpy(float)
        v = v[np.isfinite(v)]
        if len(v) == 0:
            continue
        maes.append(float(np.mean(v)))
        ns.append(len(v))
    if not maes:
        return float("nan"), 0, 0
    return float(np.mean(maes)), int(sum(ns)), len(maes)


def pair_frames(base: pd.DataFrame, meth: pd.DataFrame, method: str, baseline: str):
    key = ["pathogen", "city", "week"]
    b = base[key + ["y_true", "pred", "n_tested"]].rename(
        columns={"pred": "pred_baseline", "y_true": "y_true_b"}
    )
    m = meth[key + ["y_true", "pred", "n_tested"]].rename(
        columns={"pred": "pred_method", "y_true": "y_true_m", "n_tested": "n_tested_m"}
    )
    merged = b.merge(m, on=key, how="outer", indicator=True)
    only_b = int((merged["_merge"] == "left_only").sum())
    only_m = int((merged["_merge"] == "right_only").sum())
    both = merged[merged["_merge"] == "both"].copy()
    y_mismatch = int(
        (~np.isclose(both["y_true_b"], both["y_true_m"], equal_nan=True)).sum()
    )
    both["y_true"] = both["y_true_b"]
    both["method"] = method
    both["baseline"] = baseline
    both["error_baseline"] = both["pred_baseline"] - both["y_true"]
    both["error_method"] = both["pred_method"] - both["y_true"]
    both["abs_error_baseline"] = both["error_baseline"].abs()
    both["abs_error_method"] = both["error_method"].abs()
    both["loss_diff"] = both["abs_error_baseline"] - both["abs_error_method"]
    both["method_better"] = both["loss_diff"] > 0
    both["baseline_better"] = both["loss_diff"] < 0
    both["tied"] = both["loss_diff"] == 0
    dup = int(both.duplicated(key).sum())
    n_nan = int(
        (
            ~np.isfinite(both["pred_baseline"])
            | ~np.isfinite(both["pred_method"])
            | ~np.isfinite(both["y_true"])
        ).sum()
    )
    diag = {
        "method": method,
        "baseline": baseline,
        "n_baseline_rows": len(base),
        "n_method_rows": len(meth),
        "n_paired": len(both),
        "n_only_baseline": only_b,
        "n_only_method": only_m,
        "n_y_true_mismatch": y_mismatch,
        "n_duplicate_keys": dup,
        "n_nonfinite": n_nan,
    }
    cols = [
        "pathogen",
        "city",
        "week",
        "method",
        "baseline",
        "y_true",
        "pred_baseline",
        "pred_method",
        "error_baseline",
        "error_method",
        "abs_error_baseline",
        "abs_error_method",
        "loss_diff",
        "method_better",
        "baseline_better",
        "tied",
        "n_tested",
    ]
    return both[cols].reset_index(drop=True), diag


def summarize_method(pairs: pd.DataFrame) -> dict:
    mae_b, n_test, n_path = equal_weight_pathogen_mae(
        pairs["abs_error_baseline"], pairs["pathogen"]
    )
    mae_m, _, _ = equal_weight_pathogen_mae(pairs["abs_error_method"], pairs["pathogen"])
    lift = (mae_b - mae_m) / mae_b if mae_b and np.isfinite(mae_b) else float("nan")
    ld = pairs["loss_diff"].to_numpy(float)
    ld = ld[np.isfinite(ld)]
    ci = asymptotic_mean_ci(ld)
    qs = (
        np.quantile(ld, [0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975])
        if len(ld)
        else [np.nan] * 7
    )
    verdict = verdict_from_ci(ci["ci95_low"], ci["ci95_high"])
    return {
        "method": pairs["method"].iloc[0],
        "baseline": pairs["baseline"].iloc[0],
        "baseline_label": BASELINE_LABEL[pairs["baseline"].iloc[0]],
        "paper_column": COMPARISONS[pairs["method"].iloc[0]][1],
        "n_pairs": len(pairs),
        "n_pathogens": n_path,
        "n_test": n_test,
        "mae_baseline": mae_b,
        "mae_method": mae_m,
        "lift": lift,
        "lift_percent": 100.0 * lift if np.isfinite(lift) else float("nan"),
        "n_method_better": int(pairs["method_better"].sum()),
        "proportion_method_better": float(pairs["method_better"].mean()),
        "n_baseline_better": int(pairs["baseline_better"].sum()),
        "proportion_baseline_better": float(pairs["baseline_better"].mean()),
        "n_tied": int(pairs["tied"].sum()),
        "mean_loss_diff": ci["mean"],
        "mean_loss_diff_se": ci["se"],
        "mean_loss_diff_ci95_low": ci["ci95_low"],
        "mean_loss_diff_ci95_high": ci["ci95_high"],
        "verdict": verdict,
        "median_loss_diff": float(qs[3]) if len(ld) else float("nan"),
        "std_loss_diff": float(np.std(ld, ddof=1)) if len(ld) > 1 else float("nan"),
        "q025_loss_diff": float(qs[0]) if len(ld) else float("nan"),
        "q975_loss_diff": float(qs[6]) if len(ld) else float("nan"),
    }


def summarize_pathogen(pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n_path = pairs["pathogen"].nunique()
    for (method, pathogen), g in pairs.groupby(["method", "pathogen"]):
        ae_b = g["abs_error_baseline"].to_numpy(float)
        ae_m = g["abs_error_method"].to_numpy(float)
        ok = np.isfinite(ae_b) & np.isfinite(ae_m)
        mae_b = float(np.mean(ae_b[ok])) if ok.any() else float("nan")
        mae_m = float(np.mean(ae_m[ok])) if ok.any() else float("nan")
        lift = (mae_b - mae_m) / mae_b if mae_b and np.isfinite(mae_b) else float("nan")
        contrib = (mae_b - mae_m) / n_path if n_path else float("nan")
        ld = g["loss_diff"].to_numpy(float)
        ld = ld[np.isfinite(ld)]
        ci = asymptotic_mean_ci(ld)
        rows.append(
            {
                "method": method,
                "baseline": g["baseline"].iloc[0],
                "pathogen": pathogen,
                "n_pairs": int(ok.sum()),
                "mae_baseline": mae_b,
                "mae_method": mae_m,
                "absolute_mae_difference": mae_b - mae_m,
                "pathogen_lift": lift,
                "pathogen_lift_percent": 100.0 * lift if np.isfinite(lift) else float("nan"),
                "pathogen_contribution": contrib,
                "n_method_better": int(g["method_better"].sum()),
                "proportion_method_better": float(g["method_better"].mean()),
                "mean_loss_diff": ci["mean"],
                "mean_loss_diff_ci95_low": ci["ci95_low"],
                "mean_loss_diff_ci95_high": ci["ci95_high"],
                "verdict": verdict_from_ci(ci["ci95_low"], ci["ci95_high"]),
            }
        )
    return pd.DataFrame(rows)


def load_committed() -> pd.DataFrame:
    abl = pd.read_csv(COMMITTED_ABLATION)
    sin = pd.read_csv(COMMITTED_SINGLE)
    out = abl[
        [
            "target",
            "n_test",
            "mae_m0",
            "mae_multi_glm",
            "mae_linear_multitask",
            "mae_nn_multi",
            "mae_nn_own",
        ]
    ].rename(
        columns={
            "target": "pathogen",
            "mae_m0": "mae_linear_own",
            "mae_multi_glm": "mae_linear_cross",
            "mae_nn_multi": "mae_nn_cross",
            "mae_nn_own": "mae_nn_multitask",
        }
    )
    out = out.merge(
        sin[["target", "mae_nn_single"]].rename(
            columns={"target": "pathogen", "mae_nn_single": "mae_nn_own_single"}
        ),
        on="pathogen",
        how="left",
    )
    # Prefer shared MAE from single-vs-shared if present (same numbers historically).
    if "mae_nn_shared" in sin.columns:
        shared = sin.set_index("target")["mae_nn_shared"]
        out["mae_nn_multitask"] = out["pathogen"].map(shared).fillna(out["mae_nn_multitask"])
    return out


def repro_check(path_sum: pd.DataFrame, committed: pd.DataFrame) -> pd.DataFrame:
    rows = []
    method_to_committed = {
        "linear_cross": ("mae_linear_own", "mae_linear_cross"),
        "linear_multitask": ("mae_linear_own", "mae_linear_multitask"),
        "nn_cross": ("mae_nn_own_single", "mae_nn_cross"),
        "nn_multitask": ("mae_nn_own_single", "mae_nn_multitask"),
    }
    c = committed.set_index("pathogen")
    for method, (bcol, mcol) in method_to_committed.items():
        g = path_sum[path_sum["method"].eq(method)]
        for _, r in g.iterrows():
            p = r["pathogen"]
            mae_b_c = float(c.loc[p, bcol])
            mae_m_c = float(c.loc[p, mcol])
            lift_c = (mae_b_c - mae_m_c) / mae_b_c if mae_b_c else float("nan")
            rows.append(
                {
                    "method": method,
                    "pathogen": p,
                    "mae_baseline_recomputed": r["mae_baseline"],
                    "mae_baseline_committed": mae_b_c,
                    "mae_method_recomputed": r["mae_method"],
                    "mae_method_committed": mae_m_c,
                    "lift_recomputed": r["pathogen_lift"],
                    "lift_committed": lift_c,
                    "mae_baseline_match": abs(r["mae_baseline"] - mae_b_c) <= MAE_ATOL,
                    "mae_method_match": abs(r["mae_method"] - mae_m_c) <= MAE_ATOL,
                    "lift_match": abs(r["pathogen_lift"] - lift_c) <= LIFT_ATOL,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.mkdir(parents=True, exist_ok=True)

    panel = build_panel(PATHOGENS)
    climate = select_climate(panel)
    print("climate:", climate, flush=True)
    print("pathogens:", PATHOGENS, flush=True)

    print("train nn_multitask (shared, own lags)", flush=True)
    nn_mt, stats_mt = _train_shared_nn(panel, climate, use_cross=False)
    print("train nn_cross (shared, cross lags)", flush=True)
    nn_cross, stats_cross = _train_shared_nn(panel, climate, use_cross=True)

    singles = {}
    for target in PATHOGENS:
        print(f"train nn_single {target}", flush=True)
        singles[target] = _train_single_nn(panel, climate, target)

    def train_mask(frame, target):
        return mask_all(frame, target, climate, TRAIN_YEARS, PATHOGENS)

    train_long = stack_own_lag_tasks(panel, PATHOGENS, climate, TRAIN_YEARS, train_mask)
    shared_fit, shared_cols, shared_rhs = fit_shared_binomial(train_long, climate)
    print(f"linear multitask n_train={len(train_long)}", flush=True)

    pred_by_model: dict[str, list[pd.DataFrame]] = {
        "linear_own": [],
        "linear_cross": [],
        "linear_multitask": [],
        "nn_own_single": [],
        "nn_cross": [],
        "nn_multitask": [],
    }

    for target in PATHOGENS:
        train = panel.loc[mask_all(panel, target, climate, TRAIN_YEARS, PATHOGENS)].copy()
        test = panel.loc[mask_all(panel, target, climate, TEST_YEARS, PATHOGENS)].copy()
        train["city_f"] = train["city_id"].astype(str)
        test["city_f"] = test["city_id"].astype(str)

        fit0, c0, r0 = fit_binomial(train, target, climate, PATHOGENS, multi=False)
        fit1, c1, r1 = fit_binomial(train, target, climate, PATHOGENS, multi=True)
        p_m0 = predict_binomial(fit0, c0, r0, test)
        p_glm = predict_binomial(fit1, c1, r1, test)
        p_lin_mt = predict_shared_binomial(
            shared_fit, shared_cols, shared_rhs, test, target
        )
        m_s, st_s = singles[target]
        p_nn_single = _predict_nn(m_s, st_s, test, target, climate, single=True)
        p_nn_mt = _predict_nn(nn_mt, stats_mt, test, target, climate, single=False)
        p_nn_cross = _predict_nn(nn_cross, stats_cross, test, target, climate, single=False)

        obs = test[rate_col(target)].to_numpy(float)
        n = test[f"N_{target}"].to_numpy(float)
        base = {
            "pathogen": target,
            "city": test["city_id"].to_numpy(),
            "week": pd.to_datetime(test["week"]).to_numpy(),
            "year": test["year"].to_numpy(),
            "y_true": obs,
            "n_tested": n,
            "training_seed": SEED,
        }
        for key, pred in [
            ("linear_own", p_m0),
            ("linear_cross", p_glm),
            ("linear_multitask", p_lin_mt),
            ("nn_own_single", p_nn_single),
            ("nn_cross", p_nn_cross),
            ("nn_multitask", p_nn_mt),
        ]:
            pred_by_model[key].append(pd.DataFrame({**base, "method": key, "pred": pred}))

    raw = pd.concat(
        [pd.concat(v, ignore_index=True) for v in pred_by_model.values()],
        ignore_index=True,
    )

    pair_frames_list = []
    diags = []
    for method, (baseline, _) in COMPARISONS.items():
        print(f"pair {method} vs {baseline}", flush=True)
        base = raw[raw["method"].eq(baseline)].copy()
        meth = raw[raw["method"].eq(method)].copy()
        pairs, diag = pair_frames(base, meth, method, baseline)
        pair_frames_list.append(pairs)
        diags.append(diag)

    pairs_all = pd.concat(pair_frames_list, ignore_index=True)
    path_sum = summarize_pathogen(pairs_all)
    method_sum = pd.DataFrame(
        [summarize_method(pairs_all[pairs_all["method"].eq(m)]) for m in COMPARISONS]
    )

    committed = load_committed()
    repro = repro_check(path_sum, committed)
    all_match = bool(
        repro[["mae_baseline_match", "mae_method_match", "lift_match"]].all().all()
    )

    # Mean-row committed vs recomputed
    mean_repro_rows = []
    for method, (baseline, paper_col) in COMPARISONS.items():
        g = path_sum[path_sum["method"].eq(method)]
        mae_b = float(g["mae_baseline"].mean())
        mae_m = float(g["mae_method"].mean())
        lift = (mae_b - mae_m) / mae_b if mae_b else float("nan")
        if baseline == "linear_own":
            bcol, mcol = (
                ("mae_linear_own", "mae_linear_cross")
                if method == "linear_cross"
                else ("mae_linear_own", "mae_linear_multitask")
            )
        else:
            bcol, mcol = (
                ("mae_nn_own_single", "mae_nn_cross")
                if method == "nn_cross"
                else ("mae_nn_own_single", "mae_nn_multitask")
            )
        mae_b_c = float(committed[bcol].mean())
        mae_m_c = float(committed[mcol].mean())
        lift_c = (mae_b_c - mae_m_c) / mae_b_c if mae_b_c else float("nan")
        mean_repro_rows.append(
            {
                "method": method,
                "paper_column": paper_col,
                "mae_baseline_recomputed": mae_b,
                "mae_baseline_committed": mae_b_c,
                "mae_method_recomputed": mae_m,
                "mae_method_committed": mae_m_c,
                "lift_recomputed": lift,
                "lift_committed": lift_c,
                "match": abs(lift - lift_c) <= LIFT_ATOL
                and abs(mae_b - mae_b_c) <= MAE_ATOL
                and abs(mae_m - mae_m_c) <= MAE_ATOL,
            }
        )
    mean_repro = pd.DataFrame(mean_repro_rows)

    protocol = {
        "analysis": "table1_feature_fusion_vs_multitask_six_pair_level",
        "paper_table": "main.tex tab:feature-fusion / draft Table 1",
        "pathogens": PATHOGENS,
        "mask": "mask_all",
        "train_years": list(TRAIN_YEARS),
        "test_years": list(TEST_YEARS),
        "seed": SEED,
        "climate_vars": climate,
        "baselines": {
            "linear_own": "per-pathogen Binomial GLM, own lags",
            "nn_own_single": "per-pathogen MLP, own lags, no weight sharing",
        },
        "methods": {
            "linear_cross": "Binomial GLM + cross-pathogen lags",
            "linear_multitask": "shared-slope Binomial GLM, own lags",
            "nn_cross": "shared MLP + cross-pathogen lags",
            "nn_multitask": "shared MLP, own lags (hard full-share)",
        },
        "lift_definition": "(MAE_baseline - MAE_method) / MAE_baseline; pathogen MAE then equal-weight mean",
        "ci_definition": (
            "asymptotic 95% CI for mean(loss_diff), "
            "loss_diff = AE_baseline - AE_method; NOT a CI for the Lift ratio"
        ),
        "significance_rule": "better if CI entirely >0; worse if entirely <0; else ns",
        "committed_sources": {
            "ablation": str(COMMITTED_ABLATION.relative_to(REPO_ROOT)),
            "single_vs_shared": str(COMMITTED_SINGLE.relative_to(REPO_ROOT)),
        },
        "all_pairs_match_committed": all_match,
        "n_pairing_issues": int(
            sum(
                d["n_only_baseline"]
                + d["n_only_method"]
                + d["n_y_true_mismatch"]
                + d["n_duplicate_keys"]
                + d["n_nonfinite"]
                for d in diags
            )
        ),
        "source_script": "scripts/analyze_table1_feature_fusion_six_pairs.py",
    }

    files = {
        "raw_predictions_by_method.csv": raw,
        "paired_predictions.csv": pairs_all,
        "pairing_diagnostics.csv": pd.DataFrame(diags),
        "pathogen_method_summary.csv": path_sum,
        "method_summary.csv": method_sum,
        "committed_repro_check.csv": repro,
        "committed_mean_repro_check.csv": mean_repro,
    }
    for name, df in files.items():
        df.to_csv(OUT / name, index=False, encoding="utf-8-sig")
        df.to_csv(SNAPSHOT / name, index=False, encoding="utf-8-sig")
    (OUT / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (SNAPSHOT / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    readme = """# Pair-level analysis outputs (Table 1)

Narrative write-up:
[`../../../multitask_table1_feature_fusion_six_pair_analysis.md`](../../../multitask_table1_feature_fusion_six_pair_analysis.md)

Independent of committed MAE snapshots under [`../six/`](../six/).

## Files

| File | Content |
|------|---------|
| `paired_predictions.csv` | Week-level paired preds + errors |
| `method_summary.csv` | Mean-row MAE/Lift + mean(loss_diff) CI |
| `pathogen_method_summary.csv` | Pathogen decomposition + CI |
| `committed_repro_check.csv` | Match vs committed snapshots |
| `pairing_diagnostics.csv` | Pairing integrity |
| `protocol.json` | Protocol + CI definition |

## Quick facts

- Committed pathogen MAE/Lift reproduced within 1e-10 when seed/protocol match.
- Pairing issues: see `protocol.json` → `n_pairing_issues`.
- Significance: CI for mean(loss_diff) entirely >0 / <0 / contains 0.
"""
    (SNAPSHOT / "README.md").write_text(readme, encoding="utf-8")

    print(method_sum.to_string(index=False), flush=True)
    print("all_pairs_match_committed:", all_match, flush=True)
    print("pairing issues:", protocol["n_pairing_issues"], flush=True)
    print(f"Wrote {SNAPSHOT}", flush=True)
    print(f"Wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
