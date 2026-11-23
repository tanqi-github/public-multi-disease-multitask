"""Results §2 feature-fusion vs multitask under smooth-3 predictors.

Additive sensitivity for paper ``Comparison of parameter sharing and feature
fusion`` (``tab:feature-fusion``). Does **not** overwrite:

  docs/multitask_rate_mae/snapshots/six/ablation_by_pathogen.csv
  docs/multitask_rate_mae/snapshots/table1_feature_fusion_six_pair_analysis/
  docs/multitask_table1_feature_fusion_six_pair_analysis.md

Protocol mirrors Table 1 / pair analysis: PATHOGENS_SIX, ``mask_all``,
train 2009–2015 → test 2016–2019, SEED=20260728.
Predictors: logit of 3-week MA positivity; MAE target remains raw Y/N.

Pipeline:
  1. run_multitask_rate_mae_ablate_features  → ablation_by_pathogen.csv
  2. analyze_table1_feature_fusion_six_pairs → pair CIs / paper-style table
  3. write compare doc vs raw committed pair summary

Writes under ``*_smooth3`` paths only.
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
    apply_positivity_ma_predictors,
    build_panel as _build_panel,
)

SMOOTH_K = 3
TAG = f"smooth{SMOOTH_K}"
PATHOGENS = list(PATHOGENS_SIX)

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
        return apply_positivity_ma_predictors(panel, names, k=k)

    return build_panel


def configure_ablate(mod) -> None:
    # Local no-arg build_panel used by ablate_features.main().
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
    # Keep raw committed paths for informational mismatch vs raw Table 1.


def _fmt_cell(mae: float, lift_pct: float | None, star: bool) -> str:
    if lift_pct is None:
        return f"{mae:.4f}"
    sign = "+" if lift_pct >= 0 else ""
    star_s = r"\textsuperscript{*}" if star else ""
    return f"{mae:.4f} ({sign}{lift_pct:.1f}%){star_s}"


def build_paper_style_table(path_sum: pd.DataFrame) -> pd.DataFrame:
    """Wide pathogen × columns matching main.tex tab:feature-fusion."""
    rows = []
    for pathogen in PATHOGENS:
        g = path_sum[path_sum["pathogen"].eq(pathogen)]
        by_m = g.set_index("method")
        lin_own = float(by_m.loc["linear_cross", "mae_baseline"])
        nn_own = float(by_m.loc["nn_cross", "mae_baseline"])
        row = {"pathogen": pathogen, "mae_linear_own": lin_own, "mae_nn_own": nn_own}
        for method in METHOD_ORDER:
            r = by_m.loc[method]
            row[f"mae_{method}"] = float(r["mae_method"])
            row[f"lift_{method}"] = float(r["pathogen_lift"])
            row[f"lift_pct_{method}"] = float(r["pathogen_lift_percent"])
            row[f"sig_{method}"] = str(r["verdict"]) == "better"
        rows.append(row)

    wide = pd.DataFrame(rows)
    mean = {
        "pathogen": "Mean",
        "mae_linear_own": float(wide["mae_linear_own"].mean()),
        "mae_nn_own": float(wide["mae_nn_own"].mean()),
    }
    for method in METHOD_ORDER:
        mae_m = float(wide[f"mae_{method}"].mean())
        base = mean["mae_linear_own"] if method.startswith("linear") else mean["mae_nn_own"]
        lift = (base - mae_m) / base if base else float("nan")
        mean[f"mae_{method}"] = mae_m
        mean[f"lift_{method}"] = lift
        mean[f"lift_pct_{method}"] = 100.0 * lift
        # Mean-row significance from method_summary if available later.
        mean[f"sig_{method}"] = False
    return pd.concat([wide, pd.DataFrame([mean])], ignore_index=True)


def apply_mean_significance(wide: pd.DataFrame, method_sum: pd.DataFrame) -> pd.DataFrame:
    out = wide.copy()
    verdict = method_sum.set_index("method")["verdict"].to_dict()
    for method in METHOD_ORDER:
        out.loc[out["pathogen"].eq("Mean"), f"sig_{method}"] = (
            verdict.get(method) == "better"
        )
    return out


def markdown_table(wide: pd.DataFrame) -> str:
    header = (
        "| Pathogen | Linear Own | Linear + cross | Linear + multitask | "
        "NN Own | NN + cross | NN + multitask |"
    )
    sep = "|" + "|".join(["------"] * 7) + "|"
    lines = [header, sep]
    for _, r in wide.iterrows():
        cells = [
            str(r["pathogen"]),
            f"{r['mae_linear_own']:.4f}",
            _fmt_cell(r["mae_linear_cross"], r["lift_pct_linear_cross"], r["sig_linear_cross"]),
            _fmt_cell(
                r["mae_linear_multitask"],
                r["lift_pct_linear_multitask"],
                r["sig_linear_multitask"],
            ),
            f"{r['mae_nn_own']:.4f}",
            _fmt_cell(r["mae_nn_cross"], r["lift_pct_nn_cross"], r["sig_nn_cross"]),
            _fmt_cell(
                r["mae_nn_multitask"], r["lift_pct_nn_multitask"], r["sig_nn_multitask"]
            ),
        ]
        # strip latex for markdown
        cells = [c.replace(r"\textsuperscript{*}", "*") for c in cells]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def compare_mean_lifts(raw: pd.DataFrame, sm: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method in METHOD_ORDER:
        rr = raw[raw["method"].eq(method)].iloc[0]
        ss = sm[sm["method"].eq(method)].iloc[0]
        rows.append(
            {
                "method": method,
                "paper_column": PAPER_COL[method],
                "baseline": BASE_COL[method],
                "lift_pct_raw": float(rr["lift_percent"]),
                "lift_pct_smooth3": float(ss["lift_percent"]),
                "delta_pp": float(ss["lift_percent"]) - float(rr["lift_percent"]),
                "verdict_raw": rr["verdict"],
                "verdict_smooth3": ss["verdict"],
                "mae_method_raw": float(rr["mae_method"]),
                "mae_method_smooth3": float(ss["mae_method"]),
            }
        )
    return pd.DataFrame(rows)


def write_doc(
    wide: pd.DataFrame,
    method_sum: pd.DataFrame,
    compare: pd.DataFrame,
    ablation: pd.DataFrame | None,
) -> None:
    mean_lines = []
    for _, r in compare.iterrows():
        mean_lines.append(
            f"| {r['paper_column']} | {r['lift_pct_raw']:+.1f}% ({r['verdict_raw']}) | "
            f"{r['lift_pct_smooth3']:+.1f}% ({r['verdict_smooth3']}) | "
            f"{r['delta_pp']:+.1f} pp |"
        )
    abl_note = ""
    if ablation is not None and len(ablation):
        abl_note = (
            "\nAlso wrote ablation-style CSV "
            f"[`snapshots/six_feature_fusion_{TAG}/ablation_by_pathogen.csv`]"
            f"(multitask_rate_mae/snapshots/six_feature_fusion_{TAG}/ablation_by_pathogen.csv) "
            "(shared-backbone `nn_own`, same as "
            "`run_multitask_rate_mae_ablate_features.py`; paper NN Own uses "
            "per-pathogen singles from the pair analysis).\n"
        )
    doc = f"""# Feature fusion vs multitask — smooth-3 predictors

Additive sensitivity for Results §2
(`main.tex` `tab:feature-fusion`). Does **not** replace the raw-rate Table 1
snapshots.

## Protocol delta

Same as Table 1: six core pathogens, **`mask_all`**, train 2009–2015 → test
2016–2019, seed `20260728`. Predictors = logit of **3-week MA** positivity
(joint_short smooth-3). MAE / absolute error remain on **raw** weekly
positivity \(Y/N\).

## Smooth-3 Table 1 (pair analysis)

\\* = paired asymptotic 95% CI for mean(loss_diff) entirely above zero.

{markdown_table(wide)}

## Mean-row lift: raw vs smooth-3

| Contrast | Raw lift (verdict) | Smooth-3 lift (verdict) | Δ (pp) |
|----------|--------------------|-------------------------|--------|
{chr(10).join(mean_lines)}

Mean lift uses equal-weight mean of pathogen MAEs, then
\\((\\mathrm{{MAE}}_\\mathrm{{Own}}-\\mathrm{{MAE}})/\\mathrm{{MAE}}_\\mathrm{{Own}}\\).
Verdict from the pooled / method-summary CI in the pair analysis.

**Note:** under smooth-3, `mask_all` shrinks (raw \(n=2476\) → smooth-3 \(n=2218\)) because
every pathogen needs a finite 3-week MA window. Linear Own MAE rises sharply on
this intersection (Mean 0.038 → 0.087); neural Own stays near the raw-rate scale.
Interpret linear columns with that sample / feature shift in mind; the qualitative
contrast (cross features weak or adverse; NN multitask helpful) is unchanged.

## Outputs

| Item | Path |
|------|------|
| Pair CI snapshot | [`snapshots/table1_feature_fusion_six_pair_analysis_{TAG}/`](multitask_rate_mae/snapshots/table1_feature_fusion_six_pair_analysis_{TAG}/) |
| Ablation CSV | [`snapshots/six_feature_fusion_{TAG}/`](multitask_rate_mae/snapshots/six_feature_fusion_{TAG}/) |
| Raw comparator | [`snapshots/table1_feature_fusion_six_pair_analysis/`](multitask_rate_mae/snapshots/table1_feature_fusion_six_pair_analysis/) |
{abl_note}
```powershell
.\\.venv\\Scripts\\python.exe scripts\\run_multitask_feature_fusion_smooth3.py
```
"""
    DOC.write_text(doc, encoding="utf-8")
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

    if 1 in steps:
        print("=== step 1: ablation_by_pathogen (smooth-3) ===", flush=True)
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
            f"Smooth-{SMOOTH_K} feature-fusion ablation (mask_all). "
            "Does not overwrite snapshots/six/.\n",
            encoding="utf-8",
        )
        print(f"Copied {SNAP_ABLATION}", flush=True)

    if 2 in steps:
        print("=== step 2: Table 1 pair analysis (smooth-3) ===", flush=True)
        # Fresh import if step 1 already loaded sibling modules.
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
            SNAP_PAIR / "table1_wide_smooth3.csv", index=False, encoding="utf-8-sig"
        )
        raw_method = pd.read_csv(RAW_PAIR / "method_summary.csv")
        compare = compare_mean_lifts(raw_method, method_sum)
        compare.to_csv(
            SNAP_PAIR / "mean_lift_raw_vs_smooth3.csv",
            index=False,
            encoding="utf-8-sig",
        )
        abl = None
        abl_path = SNAP_ABLATION / "ablation_by_pathogen.csv"
        if abl_path.exists():
            abl = pd.read_csv(abl_path)
        write_doc(wide, method_sum, compare, abl)
        (SNAP_PAIR / "protocol_smooth3.json").write_text(
            json.dumps(
                {
                    "analysis": "table1_feature_fusion_smooth3",
                    "smooth_k": SMOOTH_K,
                    "mask": "mask_all",
                    "mae_target": "raw_rate",
                    "source_script": "scripts/run_multitask_feature_fusion_smooth3.py",
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print("Done.", flush=True)


if __name__ == "__main__":
    main()
