"""Pair transfer with Smooth-3 predictors AND Smooth-3 target.

Writes:
  output/tables/weekly/multitask_pair_transfer_smooth3_target/
  output/figures/weekly/multitask_pair_transfer_smooth3_target/
  docs/multitask_pair_transfer_smooth3_target.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from multitask_rate.config import output_root  # noqa: E402
from multitask_rate.data import (  # noqa: E402
    CITIES,
    PATHOGENS_EIGHT,
    apply_smooth_k_predictors_and_target,
    build_panel,
    rate_target_prefix,
    select_climate,
    smooth_rate_prefix,
)
from multitask_rate.pair_transfer import (  # noqa: E402
    MODES,
    pivot_directed_mean,
    run_city_pairs,
    run_pathogen_pairs,
)
from run_multitask_pair_transfer import (  # noqa: E402
    _heatmap,
    _md_table,
    _pivot_agg,
    summarize_city,
)

PATHOGENS = list(PATHOGENS_EIGHT)
CITY_IDS = [c[0] for c in CITIES]
SMOOTH_K = 3
TAG = "smooth3_target"
PREFIX = smooth_rate_prefix(SMOOTH_K)

OUT = output_root("tables", "weekly", f"multitask_pair_transfer_{TAG}")
FIG = output_root("figures", "weekly", f"multitask_pair_transfer_{TAG}")
DOC = REPO_ROOT / "docs" / f"multitask_pair_transfer_{TAG}.md"
PAPER_FIG = (
    REPO_ROOT
    / "docs"
    / "paper"
    / "figures"
    / "plot_figures"
    / "smooth3_target"
)


def write_doc(
    city_mat_median: pd.DataFrame,
    city_mat_robust: pd.DataFrame,
    virus_mat_median: pd.DataFrame,
    virus_mat_robust: pd.DataFrame,
    pathogens: list[str],
) -> None:
    n_path = len(pathogens)
    text = f"""# Multitask pairwise transfer ({TAG})

Smooth-3 predictors **and** Smooth-3 target / MAE.
Does **not** replace raw or legacy `*_smooth3` (raw-target) artefacts.

## Protocol

- Train 2009–2015 → test 2016–2019; `mask_own`; CORE5; eight pathogens
- Predictors: logit of trailing 3-week MA positivity
- Target / MAE: Smooth-3 positivity
- Evaluation: smooth predictors with smooth-3 target and smooth-3 evaluation

## City directed lift (median over modes; {n_path} pathogens averaged)

{_md_table(city_mat_median)}

## Virus directed lift (median over modes)

{_md_table(virus_mat_median)}

```powershell
.\\[.venv]\\Scripts\\python.exe scripts\\run_multitask_pair_transfer_smooth3_target.py
```
""".replace("[.venv]", ".venv")
    DOC.write_text(text, encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    PAPER_FIG.mkdir(parents=True, exist_ok=True)

    panel = build_panel(PATHOGENS)
    panel = apply_smooth_k_predictors_and_target(panel, PATHOGENS, k=SMOOTH_K)
    climate = select_climate(panel)
    print("climate:", climate, flush=True)
    print("cities:", CITY_IDS, flush=True)
    print("pathogens:", PATHOGENS, flush=True)
    print(f"smooth_k={SMOOTH_K} predictors + target; MAE on {PREFIX}_*", flush=True)

    with rate_target_prefix(PREFIX):
        city_long = run_city_pairs(panel, climate, PATHOGENS, CITY_IDS)
        city_long.to_csv(
            OUT / "city_pair_by_pathogen_mode.csv", index=False, encoding="utf-8-sig"
        )
        city_mean = summarize_city(city_long)
        city_mean.to_csv(
            OUT / "city_pair_mean_by_mode.csv", index=False, encoding="utf-8-sig"
        )

        virus_long = run_pathogen_pairs(panel, climate, PATHOGENS)
        virus_long.to_csv(
            OUT / "virus_pair_by_mode.csv", index=False, encoding="utf-8-sig"
        )

    city_for_mat = city_mean.rename(columns={"mean_lift": "lift_shared_vs_single"})
    city_mat_mean = pivot_directed_mean(city_for_mat, CITY_IDS)
    virus_mat_mean = pivot_directed_mean(virus_long, PATHOGENS)
    city_mat_median = _pivot_agg(
        city_for_mat, CITY_IDS, value="lift_shared_vs_single", how="median"
    )
    virus_mat_median = _pivot_agg(
        virus_long, PATHOGENS, value="lift_shared_vs_single", how="median"
    )
    city_mat_robust = _pivot_agg(
        city_for_mat[city_for_mat["mode"] != "nn_hypernet"],
        CITY_IDS,
        value="lift_shared_vs_single",
        how="mean",
    )
    virus_mat_robust = _pivot_agg(
        virus_long[virus_long["mode"] != "nn_hypernet"],
        PATHOGENS,
        value="lift_shared_vs_single",
        how="mean",
    )

    for name, mat in {
        "city_lift_matrix_mean_modes": city_mat_mean,
        "city_lift_matrix_median_modes": city_mat_median,
        "city_lift_matrix_mean_no_hypernet": city_mat_robust,
        "virus_lift_matrix_mean_modes": virus_mat_mean,
        "virus_lift_matrix_median_modes": virus_mat_median,
        "virus_lift_matrix_mean_no_hypernet": virus_mat_robust,
    }.items():
        mat.to_csv(OUT / f"{name}.csv", encoding="utf-8-sig")

    _heatmap(city_mat_median, "City lift (median)", FIG / "city_lift_median_modes.png")
    _heatmap(
        city_mat_robust, "City lift (robust)", FIG / "city_lift_mean_no_hypernet.png"
    )
    _heatmap(virus_mat_median, "Virus lift (median)", FIG / "virus_lift_median_modes.png")
    _heatmap(
        virus_mat_robust, "Virus lift (robust)", FIG / "virus_lift_mean_no_hypernet.png"
    )

    write_doc(
        city_mat_median, city_mat_robust, virus_mat_median, virus_mat_robust, PATHOGENS
    )

    payload = {
        "protocol": "pair_transfer_smooth3_target_shared_vs_single_2009_2015_2016_2019",
        "smooth_k": SMOOTH_K,
        "predictor": "logit of trailing smooth-3 positivity",
        "target_mae": "smooth3_positivity",
        "evaluation": "smooth predictors with smooth-3 target and smooth-3 evaluation",
        "legacy_note": "legacy *_smooth3 = smooth predictors with raw weekly target",
        "pathogens": PATHOGENS,
        "cities": CITY_IDS,
        "modes": list(MODES),
        "source_script": "scripts/run_multitask_pair_transfer_smooth3_target.py",
    }
    (OUT / "protocol.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Wrote {OUT}", flush=True)
    print(f"Wrote {DOC}", flush=True)


if __name__ == "__main__":
    main()
