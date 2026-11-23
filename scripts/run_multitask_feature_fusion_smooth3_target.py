"""Results §2 feature fusion with Smooth-3 predictors AND Smooth-3 target.

Corrected protocol (not legacy ``*_smooth3`` / raw target).

Writes under ``*_smooth3_target`` paths only.
"""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from multitask_rate.config import output_root  # noqa: E402
from multitask_rate.data import (  # noqa: E402
    PATHOGENS_SIX,
    apply_smooth_k_predictors_and_target,
    build_panel as _build_panel,
    rate_target_prefix,
    smooth_rate_prefix,
)

SMOOTH_K = 3
TAG = "smooth3_target"
PATHOGENS = list(PATHOGENS_SIX)
PREFIX = smooth_rate_prefix(SMOOTH_K)

RAW_PAIR = (
    REPO_ROOT
    / "docs"
    / "multitask_rate_mae"
    / "snapshots"
    / "table1_feature_fusion_six_pair_analysis"
)
SNAP_ABLATION = (
    REPO_ROOT / "docs" / "multitask_rate_mae" / "snapshots" / f"six_feature_fusion_{TAG}"
)
SNAP_PAIR = (
    REPO_ROOT
    / "docs"
    / "multitask_rate_mae"
    / "snapshots"
    / f"table1_feature_fusion_six_pair_analysis_{TAG}"
)
DOC = REPO_ROOT / "docs" / f"multitask_feature_fusion_{TAG}.md"

METHOD_ORDER = [
    "linear_cross",
    "linear_multitask",
    "nn_cross",
    "nn_multitask",
]
PAPER_COL = {
    "linear_cross": "Linear + cross features",
    "linear_multitask": "Linear + multitask",
    "nn_cross": "NN + cross features",
    "nn_multitask": "NN + multitask",
}
BASE_COL = {
    "linear_cross": "Linear Own",
    "linear_multitask": "Linear Own",
    "nn_cross": "NN Own",
    "nn_multitask": "NN Own",
}


def make_smooth_build(k: int = SMOOTH_K):
    def build_panel(pathogens=None, **kwargs):
        names = list(pathogens) if pathogens is not None else PATHOGENS
        panel = _build_panel(names, **kwargs)
        return apply_smooth_k_predictors_and_target(panel, names, k=k)

    return build_panel


def configure_ablate(mod) -> None:
    mod.build_panel = lambda: make_smooth_build()(PATHOGENS)
    mod.ABLATION_ROOT = output_root(
        "tables", "weekly", f"multitask_rate_mae_six_{TAG}", "ablation_model_vs_features"
    )


def configure_pairs(mod) -> None:
    mod.build_panel = make_smooth_build()
    mod.OUT = output_root(
        "tables", "weekly", f"multitask_table1_feature_fusion_six_pair_analysis_{TAG}"
    )
    mod.SNAPSHOT = SNAP_PAIR


def _fmt_cell(mae: float, lift_pct: float | None, star: bool) -> str:
    if lift_pct is None:
        return f"{mae:.4f}"
    sign = "+" if lift_pct >= 0 else ""
    star_s = r"\textsuperscript{*}" if star else ""
    return f"{mae:.4f} ({sign}{lift_pct:.1f}%){star_s}"


# Reuse helpers from the legacy smooth3 feature-fusion runner.
_ff = importlib.import_module("run_multitask_feature_fusion_smooth3")
build_paper_style_table = _ff.build_paper_style_table
apply_mean_significance = _ff.apply_mean_significance
compare_mean_lifts = _ff.compare_mean_lifts


def write_doc(wide, method_sum, compare, abl) -> None:
    lines = [
        f"# Feature fusion vs multitask ({TAG})",
        "",
        "Smooth-3 predictors **and** Smooth-3 target / MAE.",
        "Does **not** overwrite raw or legacy `*_smooth3` (raw-target) artefacts.",
        "",
        f"- Predictors: logit of trailing {SMOOTH_K}-week MA positivity",
        f"- Target / MAE: `{PREFIX}_*`",
        "- Protocol: `smooth predictors with smooth-3 target and smooth-3 evaluation`",
        "",
        "## Mean lift vs Own",
        "",
        method_sum.to_string(index=False),
        "",
        f"| Pair CI | [`snapshots/table1_feature_fusion_six_pair_analysis_{TAG}/`](multitask_rate_mae/snapshots/table1_feature_fusion_six_pair_analysis_{TAG}/) |",
        f"| Ablation | [`snapshots/six_feature_fusion_{TAG}/`](multitask_rate_mae/snapshots/six_feature_fusion_{TAG}/) |",
        "",
        "```powershell",
        r".\.venv\Scripts\python.exe scripts\run_multitask_feature_fusion_smooth3_target.py",
        "```",
        "",
    ]
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {DOC}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-step", type=int, default=1, choices=range(1, 4))
    p.add_argument("--only-step", type=int, default=None, choices=range(1, 4))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    steps = (
        {args.only_step}
        if args.only_step is not None
        else set(range(args.from_step, 4))
    )

    with rate_target_prefix(PREFIX):
        if 1 in steps:
            print("=== step 1: ablation (smooth3_target) ===", flush=True)
            mod = importlib.import_module("run_multitask_rate_mae_ablate_features")
            configure_ablate(mod)
            mod.main()
            SNAP_ABLATION.mkdir(parents=True, exist_ok=True)
            src = mod.ABLATION_ROOT / "ablation_by_pathogen.csv"
            shutil.copy2(src, SNAP_ABLATION / "ablation_by_pathogen.csv")
            if (mod.ABLATION_ROOT / "verdict.json").exists():
                shutil.copy2(
                    mod.ABLATION_ROOT / "verdict.json", SNAP_ABLATION / "verdict.json"
                )
            (SNAP_ABLATION / "README.md").write_text(
                "Smooth-3 predictors + Smooth-3 target (mask_all).\n"
                "Does not overwrite snapshots/six/ or six_feature_fusion_smooth3/.\n",
                encoding="utf-8",
            )
            print(f"Copied {SNAP_ABLATION}", flush=True)

        if 2 in steps:
            print("=== step 2: Table 1 pair analysis (smooth3_target) ===", flush=True)
            name = "analyze_table1_feature_fusion_six_pairs"
            if name in sys.modules:
                mod = importlib.reload(sys.modules[name])
            else:
                mod = importlib.import_module(name)
            configure_pairs(mod)
            mod.main()

    if 3 in steps:
        print("=== step 3: write compare doc ===", flush=True)
        path_sum = pd.read_csv(SNAP_PAIR / "pathogen_method_summary.csv")
        method_sum = pd.read_csv(SNAP_PAIR / "method_summary.csv")
        wide = apply_mean_significance(build_paper_style_table(path_sum), method_sum)
        wide.to_csv(
            SNAP_PAIR / "table1_wide_smooth3_target.csv",
            index=False,
            encoding="utf-8-sig",
        )
        if (RAW_PAIR / "method_summary.csv").exists():
            raw_method = pd.read_csv(RAW_PAIR / "method_summary.csv")
            compare = compare_mean_lifts(raw_method, method_sum)
            compare.to_csv(
                SNAP_PAIR / "mean_lift_raw_vs_smooth3_target.csv",
                index=False,
                encoding="utf-8-sig",
            )
        else:
            compare = pd.DataFrame()
        abl = None
        abl_path = SNAP_ABLATION / "ablation_by_pathogen.csv"
        if abl_path.exists():
            abl = pd.read_csv(abl_path)
        write_doc(wide, method_sum, compare, abl)
        (SNAP_PAIR / "protocol.json").write_text(
            json.dumps(
                {
                    "analysis": "table1_feature_fusion_smooth3_target",
                    "smooth_k": SMOOTH_K,
                    "mask": "mask_all",
                    "predictor": "logit of trailing smooth-3 positivity",
                    "mae_target": "smooth3_positivity",
                    "evaluation": (
                        "smooth predictors with smooth-3 target and smooth-3 evaluation"
                    ),
                    "legacy_note": (
                        "legacy *_smooth3 = smooth predictors with raw weekly target"
                    ),
                    "source_script": (
                        "scripts/run_multitask_feature_fusion_smooth3_target.py"
                    ),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print("Done.", flush=True)


if __name__ == "__main__":
    main()
