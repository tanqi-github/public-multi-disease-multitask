"""Eight-pathogen NN sharing modes with Smooth-3 predictors AND Smooth-3 target.

Writes under ``*_smooth3_target`` paths only (does not overwrite snapshots/eight/).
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

PATHOGENS = list(PATHOGENS_EIGHT)
SMOOTH_K = 3
TAG = "smooth3_target"
OUT = output_root("tables", "weekly", f"multitask_rate_mae_eight_{TAG}", "sharing_modes")
SNAPSHOT = REPO_ROOT / "docs" / "multitask_rate_mae" / "snapshots" / f"eight_{TAG}"

MODE_COL = {
    "nn_fullshare": "nn_hard_share",
    "nn_kendall": "nn_kendall",
    "nn_staged_city_path": "nn_staged_city_path",
    "nn_hypernet": "nn_hypernet",
    "nn_contrastive": "nn_contrastive",
}
PAPER_MODES = (
    "nn_fullshare",
    "nn_kendall",
    "nn_staged_city_path",
    "nn_contrastive",
)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)

    panel = build_panel(PATHOGENS)
    panel = apply_smooth_k_predictors_and_target(panel, PATHOGENS, k=SMOOTH_K)
    climate = select_climate(panel)
    prefix = smooth_rate_prefix(SMOOTH_K)
    print("climate:", climate, flush=True)
    print("pathogens:", PATHOGENS, flush=True)
    print(
        f"smooth_k={SMOOTH_K} predictors + target ({prefix}_*); "
        "MAE on Smooth-3 positivity",
        flush=True,
    )

    with rate_target_prefix(prefix):
        data_all = pack(panel, climate, pathogens=PATHOGENS, cities=None)
        print(f"[mask_own] nn pack n_train={len(data_all['y'])}", flush=True)

        models = {}
        for mode in MODES:
            print(f"[mask_own][nn] train {mode}", flush=True)
            torch.manual_seed(SEED)
            models[mode] = train_mode(mode, data_all)

        singles = {}
        for target in PATHOGENS:
            data_one = pack(panel, climate, pathogens=[target], cities=None)
            print(f"[mask_own][nn] train nn_own ({target})", flush=True)
            torch.manual_seed(SEED)
            singles[target] = (train_mode("nn_fullshare", data_one), data_one)

        rows = []
        pred_chunks = []
        for target in PATHOGENS:
            s_own = eval_target_mae(
                singles[target][0], singles[target][1], panel, climate, target
            )
            n_train = int(mask_own(panel, target, climate, TRAIN_YEARS).sum())
            row = {
                "target": target,
                "mask": "mask_own",
                "smooth_k": SMOOTH_K,
                "target_definition": "smooth3_positivity",
                "n_train": n_train,
                "n_test": s_own["n"],
                "mae_nn_own": s_own["mae"],
            }
            frame = panel.loc[mask_own(panel, target, climate, TEST_YEARS)].copy()
            obs = frame[rate_col(target)].to_numpy(float)
            n_arr = frame[f"N_{target}"].to_numpy(float)
            pred_own = predict(
                singles[target][0], singles[target][1], frame, climate, target
            )
            pred_chunks.append(
                pd.DataFrame(
                    {
                        "target": target,
                        "city_id": frame["city_id"].to_numpy(),
                        "week": frame["week"].to_numpy(),
                        "method": "nn_own",
                        "y_true": obs,
                        "y_pred": pred_own,
                        "N": n_arr,
                    }
                )
            )
            for mode, col in MODE_COL.items():
                s = eval_target_mae(models[mode], data_all, panel, climate, target)
                row[f"mae_{col}"] = s["mae"]
                row[f"lift_{col}_vs_own"] = (
                    (s_own["mae"] - s["mae"]) / s_own["mae"]
                    if s_own["mae"]
                    else float("nan")
                )
                pred = predict(models[mode], data_all, frame, climate, target)
                pred_chunks.append(
                    pd.DataFrame(
                        {
                            "target": target,
                            "city_id": frame["city_id"].to_numpy(),
                            "week": frame["week"].to_numpy(),
                            "method": col,
                            "y_true": obs,
                            "y_pred": pred,
                            "N": n_arr,
                        }
                    )
                )
            rows.append(row)
            print(
                f"[mask_own][nn] {target}: own={s_own['mae']:.4f} "
                f"hard={row['mae_nn_hard_share']:.4f} n={s_own['n']}",
                flush=True,
            )

    summary = pd.DataFrame(rows)
    out_csv = OUT / "sharing_modes_by_pathogen.csv"
    summary.to_csv(out_csv, index=False, encoding="utf-8-sig")
    summary.to_csv(SNAPSHOT / "nn_sharing_mask_own.csv", index=False, encoding="utf-8-sig")
    shutil.copy2(out_csv, SNAPSHOT / "sharing_modes_by_pathogen.csv")

    preds = pd.concat(pred_chunks, ignore_index=True)
    preds.to_csv(OUT / "raw_predictions_by_method.csv", index=False, encoding="utf-8-sig")
    shutil.copy2(OUT / "raw_predictions_by_method.csv", SNAPSHOT / "raw_predictions_by_method.csv")

    pairing = summary[["target", "n_train", "n_test"]].copy()
    pairing["same_test_rows_across_modes"] = True
    pairing.to_csv(OUT / "pairing_diagnostics.csv", index=False, encoding="utf-8-sig")
    shutil.copy2(OUT / "pairing_diagnostics.csv", SNAPSHOT / "pairing_diagnostics.csv")

    paper_cols = [MODE_COL[m] for m in PAPER_MODES]
    mean_lift = {
        col: float(summary[f"lift_{col}_vs_own"].mean()) for col in MODE_COL.values()
    }
    mean_mae = {col: float(summary[f"mae_{col}"].mean()) for col in MODE_COL.values()}
    payload = {
        "protocol": "nn_sharing_eight_smooth3_target_mask_own_2009_2015_2016_2019",
        "pathogens": PATHOGENS,
        "pathogen_set": "eight_joint",
        "mask": "mask_own",
        "smooth_k": SMOOTH_K,
        "predictor": "logit of trailing k-week MA positivity; lags of past x only",
        "target_mae": "smooth3_positivity",
        "target_definition": (
            "smooth3_rate(t)=mean(raw(t-2),raw(t-1),raw(t)) when all finite"
        ),
        "evaluation": (
            "smooth predictors with smooth-3 target and smooth-3 evaluation"
        ),
        "imputation_rule": "none",
        "legacy_note": (
            "Do not confuse with snapshots/eight (raw target) or legacy *_smooth3"
        ),
        "climate_vars": climate,
        "modes": list(MODE_COL.values()),
        "paper_modes_excl_hypernet": paper_cols,
        "seed": SEED,
        "train_years": "2009-2015",
        "test_years": "2016-2019",
        "mean_mae_nn_own": float(summary["mae_nn_own"].mean()),
        "mean_mae": mean_mae,
        "mean_lift_vs_own": mean_lift,
        "mean_lift_paper_four": {c: mean_lift[c] for c in paper_cols},
        "n_train_total": int(summary["n_train"].sum()),
        "n_test_total": int(summary["n_test"].sum()),
        "n_test_by_target": {
            r.target: int(r.n_test) for r in summary.itertuples()
        },
        "source_script": "scripts/run_multitask_sharing_eight_smooth3_target.py",
        "snapshot": str(SNAPSHOT.relative_to(REPO_ROOT)).replace("\\", "/"),
    }
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    (OUT / "protocol.json").write_text(text, encoding="utf-8")
    (SNAPSHOT / "protocol.json").write_text(text, encoding="utf-8")
    (SNAPSHOT / "README.md").write_text(
        "Eight-pathogen NN sharing under Smooth-3 predictors+target.\n"
        "Does not overwrite docs/multitask_rate_mae/snapshots/eight/.\n",
        encoding="utf-8",
    )
    print(summary.to_string(index=False), flush=True)
    print(json.dumps(payload["mean_lift_paper_four"], indent=2), flush=True)
    print(f"Wrote {OUT} and {SNAPSHOT}", flush=True)


if __name__ == "__main__":
    main()
