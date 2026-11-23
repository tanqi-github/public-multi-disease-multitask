"""Eight-pathogen mask_own + train-mean cross-lag imputation under Smooth-3 target.

Does not overwrite raw or legacy ``*_smooth3`` artefacts.
"""

from __future__ import annotations

import importlib
import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from multitask_rate.config import output_root  # noqa: E402
from multitask_rate.data import (  # noqa: E402
    PATHOGENS_EIGHT,
    SEED,
    apply_smooth_k_predictors_and_target,
    build_panel as _build_panel,
    rate_target_prefix,
    smooth_rate_prefix,
)

SMOOTH_K = 3
TAG = "smooth3_target"
PREFIX = smooth_rate_prefix(SMOOTH_K)
PATHOGENS = list(PATHOGENS_EIGHT)
OUT = output_root(
    "tables",
    "weekly",
    f"multitask_rate_mae_eight_{TAG}",
    "ablation_mask_own_mean_impute",
)
SNAPSHOT = (
    REPO_ROOT
    / "docs"
    / "multitask_rate_mae"
    / "snapshots"
    / f"eight_feature_fusion_mean_impute_{TAG}"
)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.mkdir(parents=True, exist_ok=True)

    mod = importlib.import_module(
        "run_multitask_ablate_features_eight_mask_own_impute"
    )

    def build_panel(pathogens=None, **kwargs):
        names = list(pathogens) if pathogens is not None else PATHOGENS
        panel = _build_panel(names, **kwargs)
        return apply_smooth_k_predictors_and_target(panel, names, k=SMOOTH_K)

    mod.build_panel = build_panel
    mod.OUT = OUT
    mod.SNAPSHOT = SNAPSHOT
    mod.PATHOGENS = PATHOGENS

    with rate_target_prefix(PREFIX):
        mod.main()

    base = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
    base.update(
        {
            "smooth_k": SMOOTH_K,
            "target_mae": "smooth3_positivity",
            "target_definition": (
                "smooth3_rate(t)=mean(raw(t-2),raw(t-1),raw(t)) when all finite"
            ),
            "predictor": "logit of trailing k-week MA positivity; lags of past x only",
            "train_years": "2009-2015",
            "test_years": "2016-2019",
            "pathogen_set": "eight_joint",
            "mask": "mask_own",
            "imputation_rule": (
                "cross-pathogen lag missing values filled with train-period "
                "column means only; own lags never imputed from other pathogens; "
                "no test-period means"
            ),
            "seed": SEED,
            "evaluation": (
                "smooth predictors with smooth-3 target and smooth-3 evaluation"
            ),
            "source_script": (
                "scripts/run_multitask_ablate_features_eight_mask_own_impute_smooth3_target.py"
            ),
            "legacy_note": (
                "Do not confuse with snapshots/eight (raw target) or legacy *_smooth3"
            ),
            "snapshot": str(SNAPSHOT.relative_to(REPO_ROOT)).replace("\\", "/"),
        }
    )
    text = json.dumps(base, indent=2, ensure_ascii=False)
    (OUT / "protocol.json").write_text(text, encoding="utf-8")
    (SNAPSHOT / "protocol.json").write_text(text, encoding="utf-8")
    (SNAPSHOT / "README.md").write_text(
        "Eight-pathogen mask_own + train-mean cross-lag imputation under "
        "Smooth-3 predictors+target.\n"
        "Does not overwrite docs/multitask_rate_mae/snapshots/eight/.\n",
        encoding="utf-8",
    )
    for name in (
        "ablation_by_pathogen_mask_own_mean_impute.csv",
        "method_summary.csv",
        "raw_predictions_by_method.csv",
        "pairing_diagnostics.csv",
    ):
        src = OUT / name
        if src.exists():
            shutil.copy2(src, SNAPSHOT / name)
    print(f"Snapshot {SNAPSHOT}", flush=True)


if __name__ == "__main__":
    main()
