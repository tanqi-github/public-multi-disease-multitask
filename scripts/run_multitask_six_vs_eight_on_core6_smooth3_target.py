"""Share-six vs share-eight on core-6 targets under Smooth-3 predictors+target.

Also consumes eight-pathogen sharing snapshot for added-target (HBoV/HCoV) panel.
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
    PATHOGENS_EIGHT,
    PATHOGENS_SIX,
    SEED,
    TEST_YEARS,
    TRAIN_YEARS,
    apply_smooth_k_predictors_and_target,
    build_panel,
    mask_own,
    rate_col,
    rate_target_prefix,
    select_climate,
    smooth_rate_prefix,
)
from multitask_rate.pair_transfer import (  # noqa: E402
    MODES,
    eval_target_mae,
    pack,
    predict,
    train_mode,
)

CORE6 = list(PATHOGENS_SIX)
EIGHT = list(PATHOGENS_EIGHT)
SMOOTH_K = 3
TAG = "smooth3_target"
PREFIX = smooth_rate_prefix(SMOOTH_K)
OUT = output_root("tables", "weekly", f"multitask_six_vs_eight_on_core6_{TAG}")
SNAPSHOT = (
    REPO_ROOT
    / "docs"
    / "multitask_rate_mae"
    / "snapshots"
    / f"six_vs_eight_core6_{TAG}"
)
EIGHT_SNAP = (
    REPO_ROOT / "docs" / "multitask_rate_mae" / "snapshots" / f"eight_{TAG}"
)

PAPER_MODES = (
    "nn_fullshare",
    "nn_kendall",
    "nn_staged_city_path",
    "nn_contrastive",
)
MODE_LABEL = {
    "nn_fullshare": "Shared network",
    "nn_kendall": "Adaptive weighting",
    "nn_staged_city_path": "Two-stage training",
    "nn_contrastive": "Similarity-guided training",
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)

    panel = build_panel(EIGHT)
    panel = apply_smooth_k_predictors_and_target(panel, EIGHT, k=SMOOTH_K)
    climate = select_climate(panel)
    print("climate:", climate, flush=True)
    print(f"smooth_k={SMOOTH_K} predictors+target; eval core6 only", flush=True)

    rows = []
    pred_chunks = []
    with rate_target_prefix(PREFIX):
        for setting, train_pathogens in (("share6", CORE6), ("share8", EIGHT)):
            data = pack(panel, climate, pathogens=train_pathogens, cities=None)
            print(
                f"\n=== {setting}: train pathogens={train_pathogens} "
                f"n_train={len(data['y'])}",
                flush=True,
            )
            for mode in MODES:
                print(f"  train {mode}", flush=True)
                torch.manual_seed(SEED)
                model = train_mode(mode, data)
                for target in CORE6:
                    s = eval_target_mae(model, data, panel, climate, target)
                    n_train = int(
                        mask_own(panel, target, climate, TRAIN_YEARS).sum()
                    )
                    rows.append(
                        {
                            "setting": setting,
                            "n_train_pathogens": len(train_pathogens),
                            "mode": mode,
                            "target": target,
                            "n_train": n_train,
                            "n_test": s["n"],
                            "mae": s["mae"],
                            "rmse": s["rmse"],
                        }
                    )
                    frame = panel.loc[
                        mask_own(panel, target, climate, TEST_YEARS)
                    ].copy()
                    pred = predict(model, data, frame, climate, target)
                    obs = frame[rate_col(target)].to_numpy(float)
                    pred_chunks.append(
                        pd.DataFrame(
                            {
                                "setting": setting,
                                "mode": mode,
                                "target": target,
                                "city_id": frame["city_id"].to_numpy(),
                                "week": frame["week"].to_numpy(),
                                "y_true": obs,
                                "y_pred": pred,
                                "N": frame[f"N_{target}"].to_numpy(float),
                            }
                        )
                    )
                    print(
                        f"    {target}: mae={s['mae']:.6f} n={s['n']}",
                        flush=True,
                    )

    long = pd.DataFrame(rows)
    long.to_csv(OUT / "mae_long.csv", index=False, encoding="utf-8-sig")

    wide = long.pivot_table(
        index=["mode", "target"], columns="setting", values="mae"
    ).reset_index()
    wide["delta_mae_share8_minus_share6"] = wide["share8"] - wide["share6"]
    wide["lift_share8_vs_share6"] = (wide["share6"] - wide["share8"]) / wide["share6"]
    wide.to_csv(
        OUT / "six_vs_eight_by_method_pathogen.csv",
        index=False,
        encoding="utf-8-sig",
    )
    shutil.copy2(
        OUT / "six_vs_eight_by_method_pathogen.csv",
        SNAPSHOT / "six_vs_eight_by_method_pathogen.csv",
    )

    paper = wide[wide["mode"].isin(PAPER_MODES)].copy()
    by_target = (
        paper.groupby("target", as_index=False)
        .agg(
            mae_share6=("share6", "mean"),
            mae_share8=("share8", "mean"),
            mean_lift_share8_vs_share6=("lift_share8_vs_share6", "mean"),
        )
        .sort_values("mean_lift_share8_vs_share6", ascending=False)
    )
    by_target.to_csv(
        OUT / "six_vs_eight_pathogen_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    shutil.copy2(
        OUT / "six_vs_eight_pathogen_summary.csv",
        SNAPSHOT / "six_vs_eight_pathogen_summary.csv",
    )

    n_check = long.pivot_table(
        index=["mode", "target"], columns="setting", values="n_test"
    )
    assert (n_check["share6"] == n_check["share8"]).all(), "n_test mismatch"

    preds = pd.concat(pred_chunks, ignore_index=True)
    preds.to_csv(OUT / "raw_predictions_by_method.csv", index=False, encoding="utf-8-sig")
    shutil.copy2(OUT / "raw_predictions_by_method.csv", SNAPSHOT / "raw_predictions_by_method.csv")

    pairing = (
        long.groupby(["setting", "target"], as_index=False)
        .agg(n_train=("n_train", "first"), n_test=("n_test", "first"))
    )
    pairing["share6_share8_n_test_equal"] = True
    pairing.to_csv(OUT / "pairing_diagnostics.csv", index=False, encoding="utf-8-sig")
    shutil.copy2(OUT / "pairing_diagnostics.csv", SNAPSHOT / "pairing_diagnostics.csv")

    # Added targets from eight sharing snapshot (must already exist).
    added_rows = []
    eight_csv = EIGHT_SNAP / "sharing_modes_by_pathogen.csv"
    if not eight_csv.exists():
        eight_csv = EIGHT_SNAP / "nn_sharing_mask_own.csv"
    if eight_csv.exists():
        eight_df = pd.read_csv(eight_csv)
        for target in ("HBoV", "HCoV"):
            sub = eight_df.loc[eight_df["target"].eq(target)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            added = {
                "target": target,
                "mae_nn_own": float(r["mae_nn_own"]),
                "n_test": int(r["n_test"]),
            }
            for mode in PAPER_MODES:
                col = {
                    "nn_fullshare": "nn_hard_share",
                    "nn_kendall": "nn_kendall",
                    "nn_staged_city_path": "nn_staged_city_path",
                    "nn_contrastive": "nn_contrastive",
                }[mode]
                added[f"mae_{col}"] = float(r[f"mae_{col}"])
                added[f"lift_{col}_vs_own"] = float(r[f"lift_{col}_vs_own"])
            added_rows.append(added)
        added_df = pd.DataFrame(added_rows)
        added_df.to_csv(
            OUT / "added_targets_eight_sharing.csv",
            index=False,
            encoding="utf-8-sig",
        )
        shutil.copy2(
            OUT / "added_targets_eight_sharing.csv",
            SNAPSHOT / "added_targets_eight_sharing.csv",
        )
        if (EIGHT_SNAP / "sharing_modes_by_pathogen.csv").exists():
            shutil.copy2(
                EIGHT_SNAP / "sharing_modes_by_pathogen.csv",
                SNAPSHOT / "sharing_modes_by_pathogen.csv",
            )
    else:
        print(
            f"WARNING: missing {eight_csv}; run sharing_eight_smooth3_target first",
            flush=True,
        )

    overall = float(paper["lift_share8_vs_share6"].mean())
    payload = {
        "protocol": "six_vs_eight_on_core6_smooth3_target",
        "smooth_k": SMOOTH_K,
        "target_mae": "smooth3_positivity",
        "target_definition": (
            "smooth3_rate(t)=mean(raw(t-2),raw(t-1),raw(t)) when all finite"
        ),
        "predictor": "logit of trailing k-week MA positivity; lags of past x only",
        "evaluation": (
            "smooth predictors with smooth-3 target and smooth-3 evaluation"
        ),
        "mask": "mask_own",
        "imputation_rule": "none",
        "train_years": "2009-2015",
        "test_years": "2016-2019",
        "eval_targets": CORE6,
        "share6": CORE6,
        "share8": EIGHT,
        "paper_modes": list(PAPER_MODES),
        "seed": SEED,
        "overall_mean_lift_paper_four": overall,
        "mean_lift_by_target_paper_four": {
            r.target: float(r.mean_lift_share8_vs_share6)
            for r in by_target.itertuples()
        },
        "source_script": (
            "scripts/run_multitask_six_vs_eight_on_core6_smooth3_target.py"
        ),
        "eight_sharing_snapshot": str(EIGHT_SNAP.relative_to(REPO_ROOT)).replace(
            "\\", "/"
        ),
        "snapshot": str(SNAPSHOT.relative_to(REPO_ROOT)).replace("\\", "/"),
        "legacy_note": (
            "Do not confuse with raw-target six_vs_eight or snapshots/eight/"
        ),
    }
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    (OUT / "protocol.json").write_text(text, encoding="utf-8")
    (SNAPSHOT / "protocol.json").write_text(text, encoding="utf-8")
    (SNAPSHOT / "README.md").write_text(
        "Share-six vs share-eight on core-6 under Smooth-3 predictors+target.\n"
        "Panel b added targets come from eight_smooth3_target sharing snapshot.\n",
        encoding="utf-8",
    )

    print("\n=== by target (paper four modes) ===", flush=True)
    print(by_target.to_string(index=False), flush=True)
    print(f"\noverall mean lift (paper four): {overall:.4f}", flush=True)
    print(f"Wrote {OUT} and {SNAPSHOT}", flush=True)


if __name__ == "__main__":
    main()
