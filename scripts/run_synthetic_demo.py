"""Run a fast end-to-end shared-network demonstration on synthetic data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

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
    FullShare,
    eval_target_mae,
    pack,
    train_standard,
)


def train(data: dict, epochs: int) -> FullShare:
    torch.manual_seed(SEED)
    model = FullShare(data["n_features"], data["n_cities"], data["n_pathogens"])
    return train_standard(model, data, epochs=epochs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1")

    expected = (
        REPO_ROOT
        / "synthetic_demo_data"
        / "processed_data"
        / "cities"
        / "city_weekly_pathogen_counts.csv"
    )
    if not expected.exists():
        raise FileNotFoundError(
            f"Synthetic input not found at {expected}. Run "
            "python scripts/generate_synthetic_demo_data.py first."
        )

    np.random.seed(SEED)
    torch.manual_seed(SEED)
    pathogens = list(PATHOGENS_SIX)
    panel = build_panel(pathogens)
    panel = apply_smooth_k_predictors_and_target(panel, pathogens, k=3)
    climate = select_climate(panel)
    prefix = smooth_rate_prefix(3)

    with rate_target_prefix(prefix):
        shared_data = pack(panel, climate, pathogens=pathogens)
        own_data = pack(panel, climate, pathogens=["IFV"])
        shared_model = train(shared_data, args.epochs)
        own_model = train(own_data, args.epochs)
        shared_score = eval_target_mae(shared_model, shared_data, panel, climate, "IFV")
        own_score = eval_target_mae(own_model, own_data, panel, climate, "IFV")

    result = {
        "data": "deterministic synthetic demonstration; not study data",
        "smooth_k": 3,
        "epochs": args.epochs,
        "pathogens_in_shared_model": pathogens,
        "climate_variables": climate,
        "n_panel_rows": int(len(panel)),
        "n_train_shared": int(len(shared_data["y"])),
        "target": "IFV",
        "n_test": int(shared_score["n"]),
        "mae_shared_synthetic": float(shared_score["mae"]),
        "mae_own_synthetic": float(own_score["mae"]),
    }
    out = REPO_ROOT / "output" / "synthetic_demo_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
