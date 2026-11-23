"""Export test predictions: Smooth-3 predictors + Smooth-3 target.

Source-data columns include observed_raw, observed_smooth3, prediction_smooth3.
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
    CITIES_CORE5,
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
    eval_target_mae,
    pack,
    predict,
    train_mode,
)

PATHOGENS = list(PATHOGENS_SIX)
CORE5_IDS = [cid for cid, _, _ in CITIES_CORE5]
SMOOTH_K = 3
TAG = "smooth3_target"
PREFIX = smooth_rate_prefix(SMOOTH_K)
MODES_EXPORT = {
    "nn_fullshare": "nn_hard_share",
    "nn_kendall": "nn_kendall",
    "nn_staged_city_path": "nn_staged_city_path",
    "nn_contrastive": "nn_contrastive",
}
SNAPSHOT = (
    REPO_ROOT
    / "docs"
    / "multitask_rate_mae"
    / "snapshots"
    / f"six_{TAG}"
    / "nn_sharing_mask_own.csv"
)
OUT = output_root("tables", "weekly", f"multitask_rate_mae_six_{TAG}", "timeseries")
MAE_ATOL = 1e-6


def main() -> None:
    if not SNAPSHOT.exists():
        raise FileNotFoundError(
            f"Missing snapshot: {SNAPSHOT}\n"
            "Run scripts/run_multitask_sharing_six_smooth3_target.py first."
        )

    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    panel = build_panel(PATHOGENS)
    panel = apply_smooth_k_predictors_and_target(panel, PATHOGENS, k=SMOOTH_K)
    climate = select_climate(panel)
    print("climate:", climate, flush=True)
    print(f"smooth_k={SMOOTH_K} predictors + target", flush=True)

    with rate_target_prefix(PREFIX):
        data_all = pack(panel, climate, pathogens=PATHOGENS, cities=None)
        print(f"train pack n={len(data_all['y'])}", flush=True)

        models: dict[str, object] = {}
        for mode in MODES_EXPORT:
            print(f"[nn] train {mode}", flush=True)
            torch.manual_seed(SEED)
            models[mode] = train_mode(mode, data_all)

        singles: dict[str, tuple] = {}
        for target in PATHOGENS:
            data_one = pack(panel, climate, pathogens=[target], cities=None)
            print(f"[nn] train nn_own ({target})", flush=True)
            torch.manual_seed(SEED)
            singles[target] = (train_mode("nn_fullshare", data_one), data_one)

        snap = pd.read_csv(SNAPSHOT).set_index("target")
        check_rows = []
        for target in PATHOGENS:
            s_own = eval_target_mae(
                singles[target][0], singles[target][1], panel, climate, target
            )
            row = {
                "target": target,
                "n_test": s_own["n"],
                "mae_nn_own": s_own["mae"],
                "snap_mae_nn_own": float(snap.loc[target, "mae_nn_own"]),
                "snap_n_test": int(snap.loc[target, "n_test"]),
            }
            row["delta_own"] = row["mae_nn_own"] - row["snap_mae_nn_own"]
            for mode, col in MODES_EXPORT.items():
                s = eval_target_mae(models[mode], data_all, panel, climate, target)
                row[f"mae_{col}"] = s["mae"]
                row[f"snap_mae_{col}"] = float(snap.loc[target, f"mae_{col}"])
                row[f"delta_{col}"] = row[f"mae_{col}"] - row[f"snap_mae_{col}"]
            check_rows.append(row)
            print(
                f"  {target}: own={s_own['mae']:.6f} d={row['delta_own']:+.2e} n={s_own['n']}",
                flush=True,
            )
        check = pd.DataFrame(check_rows)
        check.to_csv(OUT / "mae_check_vs_snapshot.csv", index=False, encoding="utf-8-sig")
        max_abs = float(
            np.nanmax(
                np.abs(
                    check[
                        [c for c in check.columns if c.startswith("delta_")]
                    ].to_numpy(float)
                )
            )
        )
        if max_abs > MAE_ATOL:
            raise RuntimeError(
                f"MAE validation failed: max |delta|={max_abs} > {MAE_ATOL}"
            )

        frames = []
        for target in PATHOGENS:
            frame = panel.loc[mask_own(panel, target, climate, TEST_YEARS)].copy()
            frame = frame[frame["city_id"].isin(CORE5_IDS)].copy()
            if frame.empty:
                continue
            obs_s3 = frame[rate_col(target)].to_numpy(float)
            obs_raw = frame[f"rate_raw_{target}"].to_numpy(float)
            n = frame[f"N_{target}"].to_numpy(float)
            p_own = predict(
                singles[target][0], singles[target][1], frame, climate, target
            )
            base = {
                "city": frame["city_id"].to_numpy(),
                "week": pd.to_datetime(frame["week"]).to_numpy(),
                "year": frame["year"].to_numpy(),
                "pathogen": target,
                "observed": obs_s3,
                "observed_smooth3": obs_s3,
                "observed_raw": obs_raw,
                "prediction_smooth3_own": p_own,
                "n_tested": n,
                "mask": "mask_own",
                "smooth_k": SMOOTH_K,
                "target_definition": "smooth3_positivity",
                "seed": SEED,
                "prediction_own": p_own,
                "abs_error_own": np.abs(obs_s3 - p_own),
            }
            for mode, col in MODES_EXPORT.items():
                p_m = predict(models[mode], data_all, frame, climate, target)
                frames.append(
                    pd.DataFrame(
                        {
                            **base,
                            "method": col,
                            "train_mode": mode,
                            "prediction_method": p_m,
                            "prediction_smooth3": p_m,
                            "abs_error_method": np.abs(obs_s3 - p_m),
                            "error_advantage": np.abs(obs_s3 - p_own)
                            - np.abs(obs_s3 - p_m),
                        }
                    )
                )

        pred = pd.concat(frames, ignore_index=True).sort_values(
            ["method", "city", "pathogen", "week"]
        )
        out_csv = OUT / "test_predictions_own_four_nn_modes.csv"
        pred.to_csv(out_csv, index=False, encoding="utf-8-sig")
        print(f"Wrote {out_csv} rows={len(pred)}", flush=True)

        # Prediction-derived MAE vs snapshot (full test, not CORE5-only).
        mae_from_pred = []
        for target in PATHOGENS:
            frame = panel.loc[mask_own(panel, target, climate, TEST_YEARS)].copy()
            obs = frame[rate_col(target)].to_numpy(float)
            p_own = predict(
                singles[target][0], singles[target][1], frame, climate, target
            )
            row = {
                "target": target,
                "n": int(np.isfinite(obs).sum()),
                "mae_own_from_pred": float(np.nanmean(np.abs(obs - p_own))),
            }
            for mode, col in MODES_EXPORT.items():
                p_m = predict(models[mode], data_all, frame, climate, target)
                row[f"mae_{col}_from_pred"] = float(np.nanmean(np.abs(obs - p_m)))
            mae_from_pred.append(row)
        pd.DataFrame(mae_from_pred).to_csv(
            OUT / "mae_from_predictions.csv", index=False, encoding="utf-8-sig"
        )

        contrast = pred[pred["method"].eq("nn_contrastive")].copy()
        si_src = pd.DataFrame(
            {
                "city": contrast["city"].to_numpy(),
                "week": contrast["week"].to_numpy(),
                "pathogen": contrast["pathogen"].to_numpy(),
                "observed": contrast["observed_smooth3"].to_numpy(float),
                "observed_raw": contrast["observed_raw"].to_numpy(float),
                "observed_smooth3": contrast["observed_smooth3"].to_numpy(float),
                "multitask_prediction": contrast["prediction_method"].to_numpy(float),
                "prediction_smooth3": contrast["prediction_method"].to_numpy(float),
                "n_tested": contrast["n_tested"].to_numpy(float),
                "multitask_method": contrast["method"].to_numpy(),
                "smooth_k": SMOOTH_K,
                "target_definition": "smooth3_positivity",
            }
        )
        si_path = OUT / "fig_timeseries_all_cities_source_data.csv"
        si_src.to_csv(si_path, index=False, encoding="utf-8-sig")
        print(f"Wrote {si_path}", flush=True)

        (OUT / "protocol.json").write_text(
            json.dumps(
                {
                    "protocol": "timeseries_four_nn_modes_six_smooth3_target",
                    "smooth_k": SMOOTH_K,
                    "target_definition": "smooth3_positivity",
                    "evaluation": (
                        "smooth predictors with smooth-3 target and smooth-3 evaluation"
                    ),
                    "mae_validation_max_abs_delta": max_abs,
                    "mae_atol": MAE_ATOL,
                    "snapshot": str(SNAPSHOT.relative_to(REPO_ROOT)).replace("\\", "/"),
                    "prediction_csv": str(out_csv.relative_to(REPO_ROOT)).replace(
                        "\\", "/"
                    ),
                    "seed": SEED,
                    "train_years": sorted(TRAIN_YEARS),
                    "test_years": sorted(TEST_YEARS),
                    "source_script": (
                        "scripts/export_timeseries_preds_four_nn_modes_six_smooth3_target.py"
                    ),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"MAE validation max |delta|={max_abs:.2e}", flush=True)


if __name__ == "__main__":
    main()
