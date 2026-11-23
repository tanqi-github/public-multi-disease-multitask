"""Generate deterministic, non-empirical data for pipeline testing.

The generated values are mathematical simulations. They are not derived from,
fitted to, or intended to resemble any restricted study observation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "synthetic_demo_data" / "processed_data"

CITIES = [
    ("北京市", "北京市"),
    ("上海市", "上海市"),
    ("广东省", "广州市"),
    ("重庆市", "重庆市"),
    ("湖北省", "武汉市"),
    ("浙江省", "杭州市"),
    ("山东省", "济南市"),
    ("云南省", "昆明市"),
    ("甘肃省", "兰州市"),
]
PATHOGENS = ["IFV", "RSV", "HRV", "HAdV", "HMPV", "HPIV", "HBoV", "HCoV"]


def logistic(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate(out: Path, seed: int = 20261122) -> None:
    rng = np.random.default_rng(seed)
    cities_dir = out / "cities"
    climate_dir = out / "climate"
    cities_dir.mkdir(parents=True, exist_ok=True)
    climate_dir.mkdir(parents=True, exist_ok=True)

    weeks = pd.date_range("2009-01-04", "2019-12-29", freq="W-SUN")
    t = np.arange(len(weeks), dtype=float)
    annual = 2.0 * np.pi * t / 52.1775
    count_rows: list[pd.DataFrame] = []

    for city_index, (province, city) in enumerate(CITIES):
        city_phase = 0.22 * city_index
        temp = 16.0 + 11.0 * np.sin(annual - 1.1 + city_phase) + rng.normal(0, 1.2, len(t))
        rh = 62.0 + 13.0 * np.sin(annual + 0.7 + city_phase) + rng.normal(0, 3.0, len(t))
        wind = np.clip(2.5 + 0.6 * np.cos(annual + city_phase) + rng.normal(0, 0.35, len(t)), 0.1, None)
        rain = np.clip(3.0 + 3.0 * np.sin(annual - 0.4 + city_phase) + rng.gamma(1.5, 0.8, len(t)), 0, None)
        pd.DataFrame(
            {
                "week": weeks,
                "is_synthetic": True,
                "temp_c": temp,
                "rh_pct": np.clip(rh, 20, 100),
                "wdsp_ms": wind,
                "prcp_mm": rain,
            }
        ).to_csv(climate_dir / f"{province}__{city}_W.csv", index=False)

        for pathogen_index, pathogen in enumerate(PATHOGENS):
            phase = 0.72 * pathogen_index + city_phase
            seasonal = 1.05 * np.sin(annual + phase) + 0.35 * np.cos(2 * annual - phase)
            city_effect = (city_index - 4) * 0.035
            pathogen_effect = -3.25 + 0.12 * pathogen_index
            rate = logistic(pathogen_effect + city_effect + seasonal - 0.018 * (temp - 16.0))
            tested = rng.integers(70, 240, size=len(t)).astype(float)
            positive = rng.binomial(tested.astype(int), rate).astype(float)

            # Structured gaps exercise the missing-lag logic without copying real missingness.
            missing = rng.random(len(t)) < (0.025 + 0.005 * (pathogen_index % 3))
            tested[missing] = np.nan
            positive[missing] = np.nan
            count_rows.append(
                pd.DataFrame(
                    {
                        "city": city,
                        "week": weeks,
                        "pathogen": pathogen,
                        "is_synthetic": True,
                        "n_tested": tested,
                        "n_positive": positive,
                    }
                )
            )

    counts = pd.concat(count_rows, ignore_index=True)
    counts.to_csv(cities_dir / "city_weekly_pathogen_counts.csv", index=False)
    (out.parent / "README.md").write_text(
        "# Synthetic demonstration data\n\n"
        "Generated deterministically by `scripts/generate_synthetic_demo_data.py`. "
        "These mathematical simulations contain no real surveillance observations, "
        "and are intended only for software testing.\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(counts):,} synthetic city-pathogen-week rows to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=20261122)
    args = parser.parse_args()
    generate(args.output.resolve(), seed=args.seed)


if __name__ == "__main__":
    main()
