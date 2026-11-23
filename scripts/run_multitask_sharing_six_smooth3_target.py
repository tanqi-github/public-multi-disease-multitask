"""Six-pathogen NN sharing with Smooth-3 predictors AND Smooth-3 target.

Corrected protocol (not legacy ``*_smooth3`` which kept raw Y/N as target):

  Predictors: logit of trailing 3-week MA positivity + lags
  Target / training loss / test MAE: Smooth-3 positivity

Writes (new paths only; does not overwrite raw or legacy smooth3):
  output/tables/weekly/multitask_rate_mae_six_smooth3_target/sharing_modes/
  docs/multitask_rate_mae/snapshots/six_smooth3_target/
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from multitask_rate.config import output_root  # noqa: E402
from multitask_rate.data import (  # noqa: E402
    PATHOGENS_SIX,
    SEED,
    apply_smooth_k_predictors_and_target,
    build_panel,
    rate_target_prefix,
    select_climate,
    smooth_rate_prefix,
)
from multitask_rate.pair_transfer import (  # noqa: E402
    MODES,
    eval_target_mae,
    pack,
    train_mode,
)

PATHOGENS = list(PATHOGENS_SIX)
SMOOTH_K = 3
TAG = "smooth3_target"
OUT = output_root("tables", "weekly", f"multitask_rate_mae_six_{TAG}", "sharing_modes")
SNAPSHOT = REPO_ROOT / "docs" / "multitask_rate_mae" / "snapshots" / f"six_{TAG}"

MODE_COL = {
    "nn_fullshare": "nn_hard_share",
    "nn_kendall": "nn_kendall",
    "nn_staged_city_path": "nn_staged_city_path",
    "nn_hypernet": "nn_hypernet",
    "nn_contrastive": "nn_contrastive",
}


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
        for target in PATHOGENS:
            s_own = eval_target_mae(
                singles[target][0], singles[target][1], panel, climate, target
            )
            row = {
                "target": target,
                "mask": "mask_own",
                "smooth_k": SMOOTH_K,
                "target_definition": "smooth3_positivity",
                "n_test": s_own["n"],
                "mae_nn_own": s_own["mae"],
            }
            for mode, col in MODE_COL.items():
                s = eval_target_mae(models[mode], data_all, panel, climate, target)
                row[f"mae_{col}"] = s["mae"]
                row[f"lift_{col}_vs_own"] = (
                    (s_own["mae"] - s["mae"]) / s_own["mae"]
                    if s_own["mae"]
                    else float("nan")
                )
            rows.append(row)
            print(
                f"[mask_own][nn] {target}: own={s_own['mae']:.4f} "
                f"hard={row['mae_nn_hard_share']:.4f} "
                f"contrast={row['mae_nn_contrastive']:.4f} n={s_own['n']}",
                flush=True,
            )

    import pandas as pd

    summary = pd.DataFrame(rows)
    out_csv = OUT / "nn_sharing_mask_own.csv"
    summary.to_csv(out_csv, index=False, encoding="utf-8-sig")
    summary.to_csv(SNAPSHOT / "nn_sharing_mask_own.csv", index=False, encoding="utf-8-sig")

    paper_cols = [
        "nn_hard_share",
        "nn_kendall",
        "nn_staged_city_path",
        "nn_contrastive",
    ]
    payload = {
        "protocol": "nn_sharing_six_smooth3_target_mask_own_2009_2015_2016_2019",
        "pathogens": PATHOGENS,
        "mask": "mask_own",
        "smooth_k": SMOOTH_K,
        "predictor": "logit of trailing k-week MA positivity; lags of past x only",
        "target_mae": "smooth-3 positivity (same scale as predictors)",
        "target_definition": (
            "smooth3_rate(t)=mean(raw(t-2),raw(t-1),raw(t)) when all finite"
        ),
        "evaluation": "smooth predictors with smooth-3 target and smooth-3 evaluation",
        "legacy_note": (
            "Do not confuse with snapshots/six_smooth3 "
            "(legacy: smooth predictors with raw weekly target)"
        ),
        "climate_vars": climate,
        "modes": list(MODE_COL.values()),
        "paper_modes_excl_hypernet": paper_cols,
        "seed": SEED,
        "train_years": "2009-2015",
        "test_years": "2016-2019",
        "mean_mae_nn_own": float(summary["mae_nn_own"].mean()),
        "mean_mae": {
            col: float(summary[f"mae_{col}"].mean()) for col in MODE_COL.values()
        },
        "mean_lift_vs_own": {
            col: float(summary[f"lift_{col}_vs_own"].mean()) for col in MODE_COL.values()
        },
        "mean_lift_paper_four": {
            col: float(summary[f"lift_{col}_vs_own"].mean()) for col in paper_cols
        },
        "n_test_by_target": {
            r["target"]: int(r["n_test"]) for r in rows
        },
        "source_script": "scripts/run_multitask_sharing_six_smooth3_target.py",
        "snapshot": f"docs/multitask_rate_mae/snapshots/six_{TAG}/nn_sharing_mask_own.csv",
    }
    (OUT / "protocol.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    shutil.copy2(OUT / "protocol.json", SNAPSHOT / "protocol.json")
    print(json.dumps(payload["mean_lift_paper_four"], indent=2), flush=True)
    print(f"Wrote {out_csv}", flush=True)
    print(f"Wrote {SNAPSHOT}", flush=True)


if __name__ == "__main__":
    main()
