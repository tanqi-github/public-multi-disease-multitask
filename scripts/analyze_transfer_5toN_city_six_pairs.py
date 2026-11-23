"""Pair-level analysis for CORE5→NEW4 × six-pathogen city transfer.

Retrains under the same protocol as ``run_multitask_transfer_5toN_city_six.py``
(fixed seed, mask_own_min N≥10, 2009–2015 / 2016–2019), exports week-level
paired predictions (B0 Own vs each other method), recomputes city Lift exactly
as the paper (equal-weight mean of pathogen MAEs), and summarizes pair-level
error differences with asymptotic 95% CIs for mean(loss_diff).

Does **not** overwrite committed snapshots under
``docs/multitask_rate_mae/snapshots/transfer_5toN_city_six/``.

Writes:
  docs/multitask_rate_mae/snapshots/transfer_5toN_city_six_pair_analysis/
  output/tables/weekly/multitask_transfer_5toN_city_six_pair_analysis/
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
    CITIES_CORE5,
    CITIES_CORE5_PLUS_NEW4,
    CITIES_NEW4,
    PATHOGENS_SIX,
    SEED,
    TEST_YEARS,
    build_panel,
    select_climate,
)
from multitask_rate.pair_transfer import FullShare, predict, train_standard  # noqa: E402
from multitask_rate.transfer_5toN_city import (  # noqa: E402
    CITY_TRANSFER_MIN_TESTED,
    GEO_SOURCE,
    adapt_m1_freeze,
    adapt_m2_finetune,
    adapt_m3_stage_b,
    adapt_m5_city_probe,
    clone_model,
    expand_city_embedding,
    geo_city_init,
    mask_own_min,
    mean_city_init,
    pack_cities,
    pack_with_stats,
    pretrain_fullshare,
    pretrain_hypernet,
    stage_a_freeze_city,
)

PATHOGENS = list(PATHOGENS_SIX)
CORE5 = [c[0] for c in CITIES_CORE5]
NEW4 = [c[0] for c in CITIES_NEW4]
OUT = output_root("tables", "weekly", "multitask_transfer_5toN_city_six_pair_analysis")
SNAPSHOT = (
    REPO_ROOT
    / "docs"
    / "multitask_rate_mae"
    / "snapshots"
    / "transfer_5toN_city_six_pair_analysis"
)
COMMITTED = (
    REPO_ROOT
    / "docs"
    / "multitask_rate_mae"
    / "snapshots"
    / "transfer_5toN_city_six"
)
MAE_ATOL = 1e-10
LIFT_ATOL = 1e-10
Z95 = 1.96

METHOD_FAMILY = {
    "B0_own": "baseline_own",
    "B1_scratch_5plus1": "scratch_baseline",
    "B2_scratch_9": "scratch_baseline",
    "M1_freeze": "sequential_transfer",
    "M2_finetune": "sequential_transfer",
    "M3_staged_city_transfer": "sequential_transfer",
    "M4_geo_init": "sequential_transfer",
    "M5_hypernet_city_probe": "sequential_transfer",
}


def predict_city_weeks(
    model,
    data: dict,
    panel: pd.DataFrame,
    climate: list[str],
    city: str,
    pathogens: list[str],
    *,
    method: str,
) -> pd.DataFrame:
    """Week-level predictions on the transfer test mask for one city."""
    rows = []
    for target in pathogens:
        frame = panel.loc[
            mask_own_min(
                panel,
                target,
                climate,
                TEST_YEARS,
                min_tested=CITY_TRANSFER_MIN_TESTED,
            )
        ].copy()
        frame = frame[frame["city_id"].eq(city)]
        if frame.empty or target not in data["pmap"]:
            continue
        pred = predict(model, data, frame, climate, target)
        obs = frame[rate_col(target)].to_numpy(float)
        n = frame[f"N_{target}"].to_numpy(float)
        rows.append(
            pd.DataFrame(
                {
                    "city": city,
                    "pathogen": target,
                    "week": pd.to_datetime(frame["week"]).to_numpy(),
                    "year": frame["year"].to_numpy(),
                    "method": method,
                    "method_family": METHOD_FAMILY[method],
                    "training_seed": SEED,
                    "y_true": obs,
                    "pred": pred,
                    "n_tested": n,
                }
            )
        )
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def city_mae_from_pairs(abs_err: pd.Series, pathogen: pd.Series) -> tuple[float, int, int]:
    """Equal-weight mean of per-pathogen MAEs (paper city metric)."""
    maes = []
    ns = []
    for p, g in abs_err.groupby(pathogen):
        v = g.to_numpy(float)
        v = v[np.isfinite(v)]
        if len(v) == 0:
            continue
        maes.append(float(np.mean(v)))
        ns.append(len(v))
    if not maes:
        return float("nan"), 0, 0
    return float(np.mean(maes)), int(sum(ns)), len(maes)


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


def pair_method_with_baseline(
    base: pd.DataFrame, meth: pd.DataFrame, method: str
) -> tuple[pd.DataFrame, dict]:
    """Inner-join on city×pathogen×week; report pairing diagnostics."""
    key = ["city", "pathogen", "week"]
    b = base[key + ["y_true", "pred", "n_tested"]].rename(
        columns={"pred": "pred_baseline", "y_true": "y_true_b"}
    )
    m = meth[key + ["y_true", "pred", "n_tested", "method_family", "training_seed"]].rename(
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
        (~np.isfinite(both["pred_baseline"]) | ~np.isfinite(both["pred_method"])
         | ~np.isfinite(both["y_true"])).sum()
    )
    diag = {
        "city": base["city"].iloc[0] if len(base) else "",
        "method": method,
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
        "city",
        "pathogen",
        "week",
        "method",
        "method_family",
        "training_seed",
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


def summarize_city_method(pairs: pd.DataFrame) -> dict:
    mae_b, n_test, n_path = city_mae_from_pairs(
        pairs["abs_error_baseline"], pairs["pathogen"]
    )
    mae_m, _, _ = city_mae_from_pairs(pairs["abs_error_method"], pairs["pathogen"])
    lift = (mae_b - mae_m) / mae_b if mae_b and np.isfinite(mae_b) else float("nan")
    ld = pairs["loss_diff"].to_numpy(float)
    ld = ld[np.isfinite(ld)]
    ci = asymptotic_mean_ci(ld)
    qs = np.quantile(ld, [0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975]) if len(ld) else [np.nan] * 7
    return {
        "city": pairs["city"].iloc[0],
        "method": pairs["method"].iloc[0],
        "method_family": pairs["method_family"].iloc[0],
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
        "proportion_tied": float(pairs["tied"].mean()),
        "mean_loss_diff": ci["mean"],
        "mean_loss_diff_se": ci["se"],
        "mean_loss_diff_ci95_low": ci["ci95_low"],
        "mean_loss_diff_ci95_high": ci["ci95_high"],
        "median_loss_diff": float(qs[3]) if len(ld) else float("nan"),
        "std_loss_diff": float(np.std(ld, ddof=1)) if len(ld) > 1 else float("nan"),
        "min_loss_diff": float(np.min(ld)) if len(ld) else float("nan"),
        "q025_loss_diff": float(qs[0]) if len(ld) else float("nan"),
        "q05_loss_diff": float(qs[1]) if len(ld) else float("nan"),
        "q25_loss_diff": float(qs[2]) if len(ld) else float("nan"),
        "q75_loss_diff": float(qs[4]) if len(ld) else float("nan"),
        "q95_loss_diff": float(qs[5]) if len(ld) else float("nan"),
        "q975_loss_diff": float(qs[6]) if len(ld) else float("nan"),
        "max_loss_diff": float(np.max(ld)) if len(ld) else float("nan"),
    }


def summarize_pathogen(pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n_path = pairs["pathogen"].nunique()
    for (city, method, pathogen), g in pairs.groupby(["city", "method", "pathogen"]):
        ae_b = g["abs_error_baseline"].to_numpy(float)
        ae_m = g["abs_error_method"].to_numpy(float)
        ok = np.isfinite(ae_b) & np.isfinite(ae_m)
        mae_b = float(np.mean(ae_b[ok])) if ok.any() else float("nan")
        mae_m = float(np.mean(ae_m[ok])) if ok.any() else float("nan")
        lift = (mae_b - mae_m) / mae_b if mae_b and np.isfinite(mae_b) else float("nan")
        contrib = (mae_b - mae_m) / n_path if n_path else float("nan")
        ld = g["loss_diff"].to_numpy(float)
        ld = ld[np.isfinite(ld)]
        qs = np.quantile(ld, [0.025, 0.5, 0.975]) if len(ld) else [np.nan] * 3
        ci = asymptotic_mean_ci(ld)
        rows.append(
            {
                "city": city,
                "method": method,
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
                "n_baseline_better": int(g["baseline_better"].sum()),
                "proportion_baseline_better": float(g["baseline_better"].mean()),
                "median_loss_diff": float(qs[1]) if len(ld) else float("nan"),
                "q025_loss_diff": float(qs[0]) if len(ld) else float("nan"),
                "q975_loss_diff": float(qs[2]) if len(ld) else float("nan"),
                "mean_loss_diff": ci["mean"],
                "mean_loss_diff_ci95_low": ci["ci95_low"],
                "mean_loss_diff_ci95_high": ci["ci95_high"],
            }
        )
    return pd.DataFrame(rows)


def hangzhou_report(path_sum: pd.DataFrame, city_sum: pd.DataFrame) -> dict:
    hz = path_sum[path_sum["city"].eq("hangzhou")].copy()
    hz_city = city_sum[city_sum["city"].eq("hangzhou")].copy()
    out: dict = {"city": "hangzhou", "by_method": {}}
    for method, g in hz.groupby("method"):
        pos = g.loc[g["pathogen_lift"] > 0, "pathogen"].tolist()
        neg = g.loc[g["pathogen_lift"] < 0, "pathogen"].tolist()
        # Contribution to overall MAE gap: more negative contribution worsens lift.
        worst = g.loc[g["pathogen_contribution"].idxmin()]
        best = g.loc[g["pathogen_contribution"].idxmax()]
        n_pos, n_neg = len(pos), len(neg)
        pattern = (
            "mostly_mild_worsening"
            if n_neg >= 4 and g["pathogen_lift"].abs().max() < 0.15
            else (
                "mixed_offset"
                if n_pos and n_neg
                else ("mostly_improved" if n_pos >= 4 else "mostly_worsened")
            )
        )
        city_row = hz_city[hz_city["method"].eq(method)]
        out["by_method"][method] = {
            "pathogens_positive_lift": pos,
            "pathogens_negative_lift": neg,
            "largest_negative_contributor": {
                "pathogen": str(worst["pathogen"]),
                "pathogen_lift_percent": float(worst["pathogen_lift_percent"]),
                "pathogen_contribution": float(worst["pathogen_contribution"]),
            },
            "largest_positive_contributor": {
                "pathogen": str(best["pathogen"]),
                "pathogen_lift_percent": float(best["pathogen_lift_percent"]),
                "pathogen_contribution": float(best["pathogen_contribution"]),
            },
            "pattern": pattern,
            "city_lift_percent": float(city_row["lift_percent"].iloc[0])
            if len(city_row)
            else float("nan"),
        }
    trans = hz_city[hz_city["method_family"].eq("sequential_transfer")]
    if len(trans):
        best_m = trans.loc[trans["lift"].idxmax()]
        out["best_transfer_method"] = {
            "method": str(best_m["method"]),
            "lift_percent": float(best_m["lift_percent"]),
            "is_m1_freeze": str(best_m["method"]) == "M1_freeze",
        }
    m1 = hz_city[hz_city["method"].eq("M1_freeze")]
    if len(m1):
        lp = float(m1["lift_percent"].iloc[0])
        out["m1_freeze_lift_percent"] = lp
        out["m1_still_about_minus_0_8_percent"] = abs(lp - (-0.8)) < 0.15
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.mkdir(parents=True, exist_ok=True)

    panel = build_panel(
        PATHOGENS,
        cities=CITIES_CORE5_PLUS_NEW4,
        min_tested=CITY_TRANSFER_MIN_TESTED,
    )
    panel["prcp_mm"] = panel["prcp_mm"].fillna(0.0)
    climate = select_climate(panel)
    print("climate:", climate, flush=True)

    data5 = pack_cities(panel, climate, pathogens=PATHOGENS, cities=CORE5)
    print(f"CORE5 pack n={len(data5['y'])}", flush=True)
    print("pretrain fullshare CORE5", flush=True)
    fs5 = pretrain_fullshare(data5, epochs=40)
    print("pretrain staged Stage-A CORE5", flush=True)
    stage_a = stage_a_freeze_city(data5, epochs=20)
    print("pretrain hypernet CORE5", flush=True)
    hyp5 = pretrain_hypernet(data5, epochs=40)

    pred_frames: list[pd.DataFrame] = []
    pair_frames: list[pd.DataFrame] = []
    pair_diags: list[dict] = []

    for city in NEW4:
        print(f"\n=== target city {city} ===", flush=True)
        cities6 = CORE5 + [city]
        city_map6 = {**data5["city_map"], city: 5}

        print("  B0 Own", flush=True)
        data_own = pack_cities(panel, climate, pathogens=PATHOGENS, cities=[city])
        torch.manual_seed(SEED)
        m_own = FullShare(data_own["n_features"], 1, data_own["n_pathogens"])
        train_standard(m_own, data_own, epochs=40, lr=1e-3)
        pred_b0 = predict_city_weeks(
            m_own, data_own, panel, climate, city, PATHOGENS, method="B0_own"
        )
        pred_frames.append(pred_b0)

        print("  B1 scratch 5+1", flush=True)
        data6 = pack_cities(panel, climate, pathogens=PATHOGENS, cities=cities6)
        torch.manual_seed(SEED)
        m_b1 = FullShare(data6["n_features"], data6["n_cities"], data6["n_pathogens"])
        train_standard(m_b1, data6, epochs=40, lr=1e-3)

        data_tgt = pack_with_stats(
            panel,
            climate,
            pathogens=PATHOGENS,
            cities=[city],
            mean=data5["mean"],
            std=data5["std"],
            median=data5["median"],
            city_map=city_map6,
        )
        eval_map = {**data5, "city_map": city_map6, "n_cities": 6, "cities": cities6}

        models: list[tuple[str, object, dict]] = [
            ("B1_scratch_5plus1", m_b1, data6),
        ]

        print("  M1 freeze", flush=True)
        m1 = clone_model(fs5)
        expand_city_embedding(m1, init_row=mean_city_init(m1))
        adapt_m1_freeze(m1, data_tgt, epochs=20)
        models.append(("M1_freeze", m1, eval_map))

        print("  M2 finetune", flush=True)
        m2 = clone_model(fs5)
        expand_city_embedding(m2, init_row=mean_city_init(m2))
        adapt_m2_finetune(m2, data6, epochs=20)
        models.append(("M2_finetune", m2, data6))

        print("  M3 staged-city-transfer", flush=True)
        m3 = clone_model(stage_a)
        expand_city_embedding(m3, init_row=mean_city_init(m3))
        adapt_m3_stage_b(m3, data6, epochs=20)
        models.append(("M3_staged_city_transfer", m3, data6))

        print("  M4 geo-init", flush=True)
        m4 = clone_model(fs5)
        expand_city_embedding(m4, init_row=geo_city_init(m4, city, data5["city_map"]))
        adapt_m1_freeze(m4, data_tgt, epochs=20)
        models.append(("M4_geo_init", m4, eval_map))

        print("  M5 hypernet city-probe", flush=True)
        m5 = clone_model(hyp5)
        expand_city_embedding(m5, init_row=mean_city_init(m5))
        adapt_m5_city_probe(m5, data_tgt, epochs=20)
        models.append(("M5_hypernet_city_probe", m5, eval_map))

        city_preds = {"B0_own": pred_b0}
        for method, model, data in models:
            pred = predict_city_weeks(
                model, data, panel, climate, city, PATHOGENS, method=method
            )
            pred_frames.append(pred)
            city_preds[method] = pred
            paired, diag = pair_method_with_baseline(pred_b0, pred, method)
            pair_frames.append(paired)
            pair_diags.append(diag)
            print(
                f"    paired {method}: n={diag['n_paired']} "
                f"only_b={diag['n_only_baseline']} only_m={diag['n_only_method']} "
                f"y_mismatch={diag['n_y_true_mismatch']}",
                flush=True,
            )

    # B2 scratch 9
    print("\n=== B2 scratch CORE5+NEW4 ===", flush=True)
    all9 = CORE5 + NEW4
    data9 = pack_cities(panel, climate, pathogens=PATHOGENS, cities=all9)
    torch.manual_seed(SEED)
    m_b2 = FullShare(data9["n_features"], data9["n_cities"], data9["n_pathogens"])
    train_standard(m_b2, data9, epochs=40, lr=1e-3)
    b0_by_city = {}
    for f in pred_frames:
        if len(f) and f["method"].iloc[0] == "B0_own":
            b0_by_city[f["city"].iloc[0]] = f

    for city in NEW4:
        pred = predict_city_weeks(
            m_b2, data9, panel, climate, city, PATHOGENS, method="B2_scratch_9"
        )
        pred_frames.append(pred)
        paired, diag = pair_method_with_baseline(b0_by_city[city], pred, "B2_scratch_9")
        pair_frames.append(paired)
        pair_diags.append(diag)
        print(
            f"  {city} B2 paired n={diag['n_paired']} "
            f"only_b={diag['n_only_baseline']} only_m={diag['n_only_method']}",
            flush=True,
        )

    all_pred = pd.concat(pred_frames, ignore_index=True)
    all_pairs = pd.concat(pair_frames, ignore_index=True)
    diag_df = pd.DataFrame(pair_diags)

    city_sum = pd.DataFrame(
        [summarize_city_method(g) for _, g in all_pairs.groupby(["city", "method"])]
    )
    path_sum = summarize_pathogen(all_pairs)

    # Contribution check: sum pathogen_contribution == city MAE gap
    contrib_check = []
    for (city, method), g in path_sum.groupby(["city", "method"]):
        s = float(g["pathogen_contribution"].sum())
        crow = city_sum[
            city_sum["city"].eq(city) & city_sum["method"].eq(method)
        ].iloc[0]
        gap = float(crow["mae_baseline"] - crow["mae_method"])
        contrib_check.append(
            {
                "city": city,
                "method": method,
                "sum_pathogen_contribution": s,
                "city_mae_gap": gap,
                "abs_diff": abs(s - gap),
                "ok": abs(s - gap) <= 1e-12,
            }
        )
    contrib_df = pd.DataFrame(contrib_check)

    # Match committed snapshot
    committed = pd.read_csv(COMMITTED / "transfer_5toN_by_city_method.csv")
    compare_rows = []
    for _, row in city_sum.iterrows():
        c = committed[
            committed["city"].eq(row["city"]) & committed["method"].eq(row["method"])
        ]
        if c.empty:
            compare_rows.append(
                {
                    "city": row["city"],
                    "method": row["method"],
                    "matches_committed": False,
                    "note": "missing_in_committed",
                }
            )
            continue
        cr = c.iloc[0]
        mae_diff = float(row["mae_method"] - cr["mae"])
        lift_diff = float(row["lift"] - cr["lift_vs_own"])
        n_ok = int(row["n_test"]) == int(cr["n_test"])
        compare_rows.append(
            {
                "city": row["city"],
                "method": row["method"],
                "committed_n_test": int(cr["n_test"]),
                "recomputed_n_test": int(row["n_test"]),
                "committed_mae": float(cr["mae"]),
                "recomputed_mae": float(row["mae_method"]),
                "mae_difference": mae_diff,
                "committed_lift": float(cr["lift_vs_own"]),
                "recomputed_lift": float(row["lift"]),
                "lift_difference": lift_diff,
                "matches_committed": (
                    n_ok
                    and abs(mae_diff) <= MAE_ATOL
                    and abs(lift_diff) <= LIFT_ATOL
                ),
            }
        )
    compare = pd.DataFrame(compare_rows)

    hz = hangzhou_report(path_sum, city_sum)

    # Write outputs
    all_pred.to_csv(OUT / "raw_predictions_by_method.csv", index=False, encoding="utf-8-sig")
    all_pairs.to_csv(OUT / "paired_predictions.csv", index=False, encoding="utf-8-sig")
    city_sum.to_csv(OUT / "city_method_summary.csv", index=False, encoding="utf-8-sig")
    path_sum.to_csv(
        OUT / "city_method_pathogen_summary.csv", index=False, encoding="utf-8-sig"
    )
    diag_df.to_csv(OUT / "pairing_diagnostics.csv", index=False, encoding="utf-8-sig")
    compare.to_csv(OUT / "committed_repro_check.csv", index=False, encoding="utf-8-sig")
    contrib_df.to_csv(
        OUT / "pathogen_contribution_check.csv", index=False, encoding="utf-8-sig"
    )
    (OUT / "hangzhou_pathogen_decomposition.json").write_text(
        json.dumps(hz, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    protocol = {
        "analysis": "transfer_5toN_city_six_pair_level",
        "source_script_protocol": "scripts/run_multitask_transfer_5toN_city_six.py",
        "seed": SEED,
        "mask": "mask_own_min",
        "min_tested": CITY_TRANSFER_MIN_TESTED,
        "pathogens": PATHOGENS,
        "core5": CORE5,
        "new4": NEW4,
        "city_lift_definition": (
            "mean_over_pathogens(MAE_path) then "
            "lift=(MAE_own_city-MAE_method_city)/MAE_own_city"
        ),
        "ci_definition": (
            "Asymptotic 95% CI for mean(loss_diff) over paired test weeks "
            "(pooled across pathogens): mean ± 1.96*sd/sqrt(n). "
            "This is a CI for the mean absolute-error advantage, not a CI "
            "for the pathogen-equal-weight Lift ratio. Empirical quantiles "
            "of loss_diff are also reported (not labeled as CIs)."
        ),
        "no_bootstrap": True,
        "committed_snapshot": str(COMMITTED.relative_to(REPO_ROOT)),
        "all_pairs_match_committed": bool(compare["matches_committed"].all()),
        "n_pairing_issues": int(
            (diag_df["n_only_baseline"] + diag_df["n_only_method"]
             + diag_df["n_y_true_mismatch"] + diag_df["n_duplicate_keys"]
             + diag_df["n_nonfinite"]).sum()
        ),
        "hangzhou": hz,
    }
    (OUT / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    for name in (
        "raw_predictions_by_method.csv",
        "paired_predictions.csv",
        "city_method_summary.csv",
        "city_method_pathogen_summary.csv",
        "pairing_diagnostics.csv",
        "committed_repro_check.csv",
        "pathogen_contribution_check.csv",
        "hangzhou_pathogen_decomposition.json",
        "protocol.json",
    ):
        src = OUT / name
        if src.exists():
            (SNAPSHOT / name).write_bytes(src.read_bytes())

    readme = f"""# Pair-level analysis: CORE5 → NEW4 × six pathogens

Independent of the committed MAE snapshot
[`../transfer_5toN_city_six/`](../transfer_5toN_city_six/).

## What this is

1. Retrain under the **same** protocol / seed as
   `scripts/run_multitask_transfer_5toN_city_six.py`.
2. Save week-level predictions and **pair** each non-B0 method with B0 Own
   on identical `(city, pathogen, week)` keys.
3. Recompute city Lift exactly as the paper:
   pathogen MAE → equal-weight mean →
   `lift = (MAE_own - MAE_method) / MAE_own`.
4. Report pair-level `loss_diff = AE_own - AE_method` distribution and an
   **asymptotic 95% CI for mean(loss_diff)** (not a CI for the Lift ratio).

## Files

| File | Content |
|------|---------|
| `paired_predictions.csv` | Week-level paired preds + errors |
| `city_method_summary.csv` | City×method MAE/Lift + mean_loss_diff CI |
| `city_method_pathogen_summary.csv` | Pathogen decomposition + contributions |
| `committed_repro_check.csv` | Match vs committed snapshot |
| `hangzhou_pathogen_decomposition.json` | Hangzhou-focused answers |

## Repro check

`all_pairs_match_committed` = **{protocol['all_pairs_match_committed']}**
(tolerances MAE/Lift ≤ 1e-10).

## Hangzhou M1

Lift % = {hz.get('m1_freeze_lift_percent')}
(still ≈ −0.8%: {hz.get('m1_still_about_minus_0_8_percent')}).
"""
    (SNAPSHOT / "README.md").write_text(readme, encoding="utf-8")
    (OUT / "README.md").write_text(readme, encoding="utf-8")

    print("\n=== committed repro ===", flush=True)
    print(compare.to_string(index=False), flush=True)
    print("\n=== Hangzhou ===", flush=True)
    print(json.dumps(hz, indent=2), flush=True)
    print(f"\nWrote {OUT}\nCopied {SNAPSHOT}", flush=True)
    if not protocol["all_pairs_match_committed"]:
        raise SystemExit(
            "Committed MAE/Lift not reproduced within tolerance — stop and inspect."
        )


if __name__ == "__main__":
    main()
