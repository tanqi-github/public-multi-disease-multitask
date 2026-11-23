"""Pair-level analysis for core-6 → HBoV / HCoV sequential transfer.

Retrains under the same protocol as ``run_multitask_transfer_6to2.py``
(mask_own, seed 20260728, 2009–2015 / 2016–2019), exports week-level paired
predictions (B0 Own vs each other method), recomputes target MAE / Lift, and
summarizes pair-level error differences with asymptotic 95% CIs for
mean(loss_diff).

Does **not** overwrite committed snapshots under
``docs/multitask_rate_mae/snapshots/transfer_6to2/``.

Writes:
  docs/multitask_rate_mae/snapshots/transfer_6to2_pair_analysis/
  output/tables/weekly/multitask_transfer_6to2_pair_analysis/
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
    PATHOGENS_EIGHT,
    PATHOGENS_SIX,
    SEED,
    TEST_YEARS,
    build_panel,
    mask_own,
    select_climate,
)
from multitask_rate.pair_transfer import (  # noqa: E402
    FullShare,
    predict,
    train_mode,
    train_standard,
)
from multitask_rate.transfer_6to2 import (  # noqa: E402
    adapt_m1_freeze,
    adapt_m2_finetune,
    adapt_m3_stage_b,
    adapt_m5_hyper_emb,
    clone_model,
    expand_pathogen_embedding,
    mean_init_vector,
    pack_with_stats,
    pretrain_fullshare,
    pretrain_hypernet,
    related_init_vector,
    stage_a_fullshare,
)
from multitask_rate.pair_transfer import pack  # noqa: E402

CORE6 = list(PATHOGENS_SIX)
TARGETS = ["HBoV", "HCoV"]
EIGHT = list(PATHOGENS_EIGHT)
OUT = output_root("tables", "weekly", "multitask_transfer_6to2_pair_analysis")
SNAPSHOT = (
    REPO_ROOT
    / "docs"
    / "multitask_rate_mae"
    / "snapshots"
    / "transfer_6to2_pair_analysis"
)
COMMITTED = (
    REPO_ROOT / "docs" / "multitask_rate_mae" / "snapshots" / "transfer_6to2"
)
MAE_ATOL = 1e-10
LIFT_ATOL = 1e-10
Z95 = 1.96

METHOD_FAMILY = {
    "B0_own": "baseline_own",
    "B1_scratch_6plus1": "scratch_baseline",
    "B2_scratch_8": "scratch_baseline",
    "M1_freeze": "sequential_transfer",
    "M2_finetune": "sequential_transfer",
    "M3_staged_transfer": "sequential_transfer",
    "M4_related_init": "sequential_transfer",
    "M5_hypernet_expand": "sequential_transfer",
}

METHOD_ORDER = [
    "B0_own",
    "B1_scratch_6plus1",
    "B2_scratch_8",
    "M1_freeze",
    "M2_finetune",
    "M3_staged_transfer",
    "M4_related_init",
    "M5_hypernet_expand",
]


def predict_target_weeks(
    model,
    data: dict,
    panel: pd.DataFrame,
    climate: list[str],
    target: str,
    *,
    method: str,
) -> pd.DataFrame:
    frame = panel.loc[mask_own(panel, target, climate, TEST_YEARS)].copy()
    if frame.empty or target not in data["pmap"]:
        return pd.DataFrame()
    pred = predict(model, data, frame, climate, target)
    obs = frame[rate_col(target)].to_numpy(float)
    n = frame[f"N_{target}"].to_numpy(float)
    return pd.DataFrame(
        {
            "target": target,
            "city": frame["city_id"].to_numpy(),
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


def pair_method_with_baseline(
    base: pd.DataFrame, meth: pd.DataFrame, method: str
) -> tuple[pd.DataFrame, dict]:
    key = ["target", "city", "week"]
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
        (
            ~np.isfinite(both["pred_baseline"])
            | ~np.isfinite(both["pred_method"])
            | ~np.isfinite(both["y_true"])
        ).sum()
    )
    diag = {
        "target": base["target"].iloc[0] if len(base) else "",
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
        "target",
        "city",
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


def summarize_target_method(pairs: pd.DataFrame) -> dict:
    ae_b = pairs["abs_error_baseline"].to_numpy(float)
    ae_m = pairs["abs_error_method"].to_numpy(float)
    ok = np.isfinite(ae_b) & np.isfinite(ae_m)
    mae_b = float(np.mean(ae_b[ok])) if ok.any() else float("nan")
    mae_m = float(np.mean(ae_m[ok])) if ok.any() else float("nan")
    lift = (mae_b - mae_m) / mae_b if mae_b and np.isfinite(mae_b) else float("nan")
    ld = pairs["loss_diff"].to_numpy(float)
    ld = ld[np.isfinite(ld)]
    ci = asymptotic_mean_ci(ld)
    qs = (
        np.quantile(ld, [0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975])
        if len(ld)
        else [np.nan] * 7
    )
    return {
        "target": pairs["target"].iloc[0],
        "method": pairs["method"].iloc[0],
        "method_family": pairs["method_family"].iloc[0],
        "n_pairs": int(ok.sum()),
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
        "verdict": verdict_from_ci(ci["ci95_low"], ci["ci95_high"]),
        "median_loss_diff": float(qs[3]) if len(ld) else float("nan"),
        "std_loss_diff": float(np.std(ld, ddof=1)) if len(ld) > 1 else float("nan"),
        "q025_loss_diff": float(qs[0]) if len(ld) else float("nan"),
        "q975_loss_diff": float(qs[6]) if len(ld) else float("nan"),
    }


def summarize_by_city(pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (target, method, city), g in pairs.groupby(["target", "method", "city"]):
        ae_b = g["abs_error_baseline"].to_numpy(float)
        ae_m = g["abs_error_method"].to_numpy(float)
        ok = np.isfinite(ae_b) & np.isfinite(ae_m)
        mae_b = float(np.mean(ae_b[ok])) if ok.any() else float("nan")
        mae_m = float(np.mean(ae_m[ok])) if ok.any() else float("nan")
        lift = (mae_b - mae_m) / mae_b if mae_b and np.isfinite(mae_b) else float("nan")
        ld = g["loss_diff"].to_numpy(float)
        ld = ld[np.isfinite(ld)]
        ci = asymptotic_mean_ci(ld)
        rows.append(
            {
                "target": target,
                "method": method,
                "city": city,
                "n_pairs": int(ok.sum()),
                "mae_baseline": mae_b,
                "mae_method": mae_m,
                "lift": lift,
                "lift_percent": 100.0 * lift if np.isfinite(lift) else float("nan"),
                "mean_loss_diff": ci["mean"],
                "mean_loss_diff_ci95_low": ci["ci95_low"],
                "mean_loss_diff_ci95_high": ci["ci95_high"],
                "verdict": verdict_from_ci(ci["ci95_low"], ci["ci95_high"]),
                "proportion_method_better": float(g["method_better"].mean()),
            }
        )
    return pd.DataFrame(rows)


def repro_check(summary: pd.DataFrame) -> pd.DataFrame:
    committed = pd.read_csv(COMMITTED / "transfer_6to2_by_target_method.csv")
    c = committed.set_index(["target", "method"])
    rows = []
    for _, r in summary.iterrows():
        key = (r["target"], r["method"])
        if key not in c.index:
            continue
        mae_c = float(c.loc[key, "mae"])
        mae_own_c = float(c.loc[key, "mae_own"])
        lift_c = float(c.loc[key, "lift_vs_own"])
        rows.append(
            {
                "target": r["target"],
                "method": r["method"],
                "mae_recomputed": r["mae_method"],
                "mae_committed": mae_c,
                "mae_own_recomputed": r["mae_baseline"],
                "mae_own_committed": mae_own_c,
                "lift_recomputed": r["lift"],
                "lift_committed": lift_c,
                "mae_match": abs(r["mae_method"] - mae_c) <= MAE_ATOL,
                "mae_own_match": abs(r["mae_baseline"] - mae_own_c) <= MAE_ATOL,
                "lift_match": abs(r["lift"] - lift_c) <= LIFT_ATOL,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.mkdir(parents=True, exist_ok=True)

    panel = build_panel(EIGHT)
    climate = select_climate(panel)
    print("climate:", climate, flush=True)
    print("core6:", CORE6, "targets:", TARGETS, flush=True)

    data6 = pack(panel, climate, pathogens=CORE6)
    print(f"pretrain pack n={len(data6['y'])}", flush=True)
    print("pretrain fullshare on core6", flush=True)
    fs6 = pretrain_fullshare(data6, epochs=40)
    print("pretrain staged Stage-A on core6", flush=True)
    stage_a = stage_a_fullshare(data6, epochs=20)
    print("pretrain hypernet on core6", flush=True)
    hyp6 = pretrain_hypernet(data6, epochs=40)

    pred_frames: list[pd.DataFrame] = []
    pair_frames: list[pd.DataFrame] = []
    pair_diags: list[dict] = []
    b0_by_target: dict[str, pd.DataFrame] = {}

    for target in TARGETS:
        pathogens7 = CORE6 + [target]
        print(f"\n=== target {target} ===", flush=True)

        print("  B0 Own", flush=True)
        data_own = pack(panel, climate, pathogens=[target])
        torch.manual_seed(SEED)
        m_own = FullShare(data_own["n_features"], data_own["n_cities"], 1)
        train_standard(m_own, data_own, epochs=40, lr=1e-3)
        pred_b0 = predict_target_weeks(
            m_own, data_own, panel, climate, target, method="B0_own"
        )
        pred_frames.append(pred_b0)
        b0_by_target[target] = pred_b0

        print("  B1 scratch 6+1", flush=True)
        data7 = pack(panel, climate, pathogens=pathogens7)
        m_b1 = train_mode("nn_fullshare", data7)

        data_tgt_scaled = pack_with_stats(
            panel,
            climate,
            [target],
            mean=data6["mean"],
            std=data6["std"],
            median=data6["median"],
            city_map=data6["city_map"],
        )
        data_tgt_scaled["pathogen"] = np.full(
            len(data_tgt_scaled["y"]), 6, dtype="int64"
        )
        data_tgt_scaled["pmap"] = {target: 6}
        data_tgt_scaled["n_pathogens"] = 7
        data_tgt_scaled["pathogens"] = pathogens7

        data7_adapt = pack(panel, climate, pathogens=pathogens7)
        eval1 = {
            **data6,
            "pmap": {**data6["pmap"], target: 6},
            "n_pathogens": 7,
            "pathogens": pathogens7,
        }

        models: list[tuple[str, object, dict]] = [
            ("B1_scratch_6plus1", m_b1, data7),
        ]

        print("  M1 freeze", flush=True)
        m1 = clone_model(fs6)
        expand_pathogen_embedding(m1, init_row=mean_init_vector(m1))
        adapt_m1_freeze(m1, data_tgt_scaled, epochs=20)
        models.append(("M1_freeze", m1, eval1))

        print("  M2 finetune", flush=True)
        m2 = clone_model(fs6)
        expand_pathogen_embedding(m2, init_row=mean_init_vector(m2))
        adapt_m2_finetune(m2, data7_adapt, epochs=20)
        models.append(("M2_finetune", m2, data7_adapt))

        print("  M3 staged-transfer", flush=True)
        m3 = clone_model(stage_a)
        expand_pathogen_embedding(m3, init_row=mean_init_vector(m3))
        adapt_m3_stage_b(m3, data7_adapt, epochs=20)
        models.append(("M3_staged_transfer", m3, data7_adapt))

        print("  M4 related-init", flush=True)
        m4 = clone_model(fs6)
        init = related_init_vector(m4, target, data6["pmap"])
        expand_pathogen_embedding(m4, init_row=init)
        adapt_m1_freeze(m4, data_tgt_scaled, epochs=20)
        models.append(("M4_related_init", m4, eval1))

        print("  M5 hypernet-expand", flush=True)
        m5 = clone_model(hyp6)
        expand_pathogen_embedding(m5, init_row=mean_init_vector(m5))
        adapt_m5_hyper_emb(m5, data_tgt_scaled, epochs=20)
        models.append(("M5_hypernet_expand", m5, eval1))

        for method, model, data in models:
            pred = predict_target_weeks(
                model, data, panel, climate, target, method=method
            )
            pred_frames.append(pred)
            paired, diag = pair_method_with_baseline(pred_b0, pred, method)
            pair_frames.append(paired)
            pair_diags.append(diag)
            print(
                f"    paired {method}: n={diag['n_paired']} "
                f"only_b={diag['n_only_baseline']} only_m={diag['n_only_method']} "
                f"y_mismatch={diag['n_y_true_mismatch']}",
                flush=True,
            )

    print("\n=== B2 scratch 8 ===", flush=True)
    data8 = pack(panel, climate, pathogens=EIGHT)
    m_b2 = train_mode("nn_fullshare", data8)
    for target in TARGETS:
        pred = predict_target_weeks(
            m_b2, data8, panel, climate, target, method="B2_scratch_8"
        )
        pred_frames.append(pred)
        paired, diag = pair_method_with_baseline(b0_by_target[target], pred, "B2_scratch_8")
        pair_frames.append(paired)
        pair_diags.append(diag)
        print(
            f"  {target} B2 paired n={diag['n_paired']} "
            f"only_b={diag['n_only_baseline']} only_m={diag['n_only_method']}",
            flush=True,
        )

    all_pred = pd.concat(pred_frames, ignore_index=True)
    all_pairs = pd.concat(pair_frames, ignore_index=True)
    diag_df = pd.DataFrame(pair_diags)

    target_sum = pd.DataFrame(
        [
            summarize_target_method(g)
            for _, g in all_pairs.groupby(["target", "method"])
        ]
    )
    target_sum["method"] = pd.Categorical(
        target_sum["method"], categories=METHOD_ORDER, ordered=True
    )
    target_sum = target_sum.sort_values(["target", "method"]).reset_index(drop=True)

    city_sum = summarize_by_city(all_pairs)
    repro = repro_check(target_sum)
    all_match = bool(
        repro[["mae_match", "mae_own_match", "lift_match"]].all().all()
    ) if len(repro) else False

    # Mean lift across the two targets (paper-style)
    mean_rows = []
    for method, g in target_sum.groupby("method", observed=True):
        if method == "B0_own":
            continue
        # Pool loss_diff across both targets for a joint CI as well
        pooled = all_pairs[all_pairs["method"].eq(method)]
        ci = asymptotic_mean_ci(pooled["loss_diff"].to_numpy(float))
        mean_rows.append(
            {
                "method": method,
                "method_family": METHOD_FAMILY[method],
                "n_targets": int(g["target"].nunique()),
                "mean_lift": float(g["lift"].mean()),
                "mean_lift_percent": float(g["lift_percent"].mean()),
                "n_pairs_pooled": len(pooled),
                "mean_loss_diff_pooled": ci["mean"],
                "mean_loss_diff_ci95_low": ci["ci95_low"],
                "mean_loss_diff_ci95_high": ci["ci95_high"],
                "verdict_pooled": verdict_from_ci(ci["ci95_low"], ci["ci95_high"]),
            }
        )
    mean_sum = pd.DataFrame(mean_rows)

    protocol = {
        "analysis": "transfer_6to2_pathogen_pair_level",
        "paper": "main.tex sequential transfer to new pathogens / Supplementary Table 1",
        "core6": CORE6,
        "targets": TARGETS,
        "mask": "mask_own",
        "seed": SEED,
        "train_years": list(range(2009, 2016)),
        "test_years": list(TEST_YEARS),
        "climate_vars": climate,
        "baseline": "B0_own",
        "lift_definition": "(MAE_own - MAE_method) / MAE_own on target test weeks",
        "ci_definition": (
            "asymptotic 95% CI for mean(loss_diff), "
            "loss_diff = AE_own - AE_method; NOT a CI for the Lift ratio"
        ),
        "significance_rule": "better if CI entirely >0; worse if entirely <0; else ns",
        "committed_source": str(
            (COMMITTED / "transfer_6to2_by_target_method.csv").relative_to(REPO_ROOT)
        ),
        "all_pairs_match_committed": all_match,
        "n_pairing_issues": int(
            diag_df[
                [
                    "n_only_baseline",
                    "n_only_method",
                    "n_y_true_mismatch",
                    "n_duplicate_keys",
                    "n_nonfinite",
                ]
            ]
            .sum()
            .sum()
        ),
        "source_script": "scripts/analyze_transfer_6to2_pairs.py",
    }

    files = {
        "raw_predictions_by_method.csv": all_pred,
        "paired_predictions.csv": all_pairs,
        "pairing_diagnostics.csv": diag_df,
        "target_method_summary.csv": target_sum,
        "target_method_city_summary.csv": city_sum,
        "mean_method_summary.csv": mean_sum,
        "committed_repro_check.csv": repro,
    }
    for name, df in files.items():
        df.to_csv(OUT / name, index=False, encoding="utf-8-sig")
        df.to_csv(SNAPSHOT / name, index=False, encoding="utf-8-sig")
    for path in (OUT, SNAPSHOT):
        (path / "protocol.json").write_text(
            json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    readme = """# Pair-level analysis outputs (pathogen transfer 6→2)

Narrative write-up:
[`../../../multitask_transfer_6to2_pair_analysis.md`](../../../multitask_transfer_6to2_pair_analysis.md)

Independent of committed MAE snapshot [`../transfer_6to2/`](../transfer_6to2/).

## Files

| File | Content |
|------|---------|
| `paired_predictions.csv` | Week-level paired preds + errors |
| `target_method_summary.csv` | Target×method MAE/Lift + mean(loss_diff) CI |
| `mean_method_summary.csv` | Mean over HBoV/HCoV + pooled CI |
| `target_method_city_summary.csv` | Optional city decomposition |
| `committed_repro_check.csv` | Match vs committed snapshot |
| `pairing_diagnostics.csv` | Pairing integrity |
| `protocol.json` | Protocol + CI definition |

## Quick facts

- Committed MAE/Lift reproduced within 1e-10 when seed/protocol match.
- Pairing issues: see `protocol.json` → `n_pairing_issues`.
- Significance: CI for mean(loss_diff) entirely >0 / <0 / contains 0.
"""
    (SNAPSHOT / "README.md").write_text(readme, encoding="utf-8")

    print(target_sum.to_string(index=False), flush=True)
    print(mean_sum.to_string(index=False), flush=True)
    print("all_pairs_match_committed:", all_match, flush=True)
    print("pairing issues:", protocol["n_pairing_issues"], flush=True)
    print(f"Wrote {SNAPSHOT}", flush=True)


if __name__ == "__main__":
    main()
