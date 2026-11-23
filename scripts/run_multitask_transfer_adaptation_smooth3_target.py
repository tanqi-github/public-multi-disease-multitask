"""Sequential transfer with Smooth-3 predictors AND Smooth-3 target.

Writes under ``*_smooth3_target`` paths only (not legacy ``*_smooth3``).
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from multitask_rate.config import output_root  # noqa: E402
from multitask_rate.data import (  # noqa: E402
    apply_smooth_k_predictors_and_target,
    build_panel as _build_panel,
    rate_target_prefix,
    smooth_rate_prefix,
)

SMOOTH_K = 3
TAG = "smooth3_target"
PREFIX = smooth_rate_prefix(SMOOTH_K)


def make_smooth_build(k: int = SMOOTH_K):
    def build_panel(pathogens, **kwargs):
        panel = _build_panel(pathogens, **kwargs)
        return apply_smooth_k_predictors_and_target(panel, list(pathogens), k=k)

    return build_panel


def _snap(*parts: str) -> Path:
    return REPO_ROOT.joinpath("docs", "multitask_rate_mae", "snapshots", *parts)


def configure_6to2(mod) -> None:
    mod.build_panel = make_smooth_build()
    mod.OUT = output_root("tables", "weekly", f"multitask_transfer_6to2_{TAG}")
    mod.SNAPSHOT = _snap(f"transfer_6to2_{TAG}")
    mod.DOC = REPO_ROOT / "docs" / f"multitask_transfer_6to2_{TAG}.md"


def configure_6to2_pairs(mod) -> None:
    mod.build_panel = make_smooth_build()
    mod.OUT = output_root(
        "tables", "weekly", f"multitask_transfer_6to2_pair_analysis_{TAG}"
    )
    mod.SNAPSHOT = _snap(f"transfer_6to2_pair_analysis_{TAG}")
    mod.COMMITTED = _snap(f"transfer_6to2_{TAG}")


def configure_5toN(mod) -> None:
    mod.build_panel = make_smooth_build()
    mod.OUT = output_root(
        "tables", "weekly", f"multitask_transfer_5toN_city_six_{TAG}"
    )
    mod.SNAPSHOT = _snap(f"transfer_5toN_city_six_{TAG}")
    mod.DOC = REPO_ROOT / "docs" / f"multitask_transfer_5toN_city_six_{TAG}.md"


def configure_5toN_pairs(mod) -> None:
    mod.build_panel = make_smooth_build()
    mod.OUT = output_root(
        "tables", "weekly", f"multitask_transfer_5toN_city_six_pair_analysis_{TAG}"
    )
    mod.SNAPSHOT = _snap(f"transfer_5toN_city_six_pair_analysis_{TAG}")
    mod.COMMITTED = _snap(f"transfer_5toN_city_six_{TAG}")


def configure_posweight(mod) -> None:
    mod.PAIR_SNAP = _snap(f"transfer_5toN_city_six_pair_analysis_{TAG}")
    mod.PATH_PAIR_SNAP = _snap(f"transfer_6to2_pair_analysis_{TAG}")
    mod.OUT = _snap(f"transfer_5toN_city_six_positive_weighted_{TAG}")
    mod.DOC = (
        REPO_ROOT
        / "docs"
        / f"multitask_transfer_5toN_city_six_positive_weighted_{TAG}.md"
    )


def run_plot(*, hide_sample_size: bool = True) -> None:
    plot_dir = REPO_ROOT / "docs" / "paper" / "figures" / "plot_figures"
    sys.path.insert(0, str(plot_dir))
    plot = importlib.import_module("plot_transfer_adaptation_six_posweight")
    plot = importlib.reload(plot)
    plot.PATHOGEN_CSV = _snap(f"transfer_6to2_{TAG}") / (
        "transfer_6to2_by_target_method.csv"
    )
    plot.PATHOGEN_PAIR_SUMMARY_CSV = _snap(f"transfer_6to2_pair_analysis_{TAG}") / (
        "target_method_summary.csv"
    )
    plot.CITY_POSWEIGHT_CSV = _snap(
        f"transfer_5toN_city_six_positive_weighted_{TAG}"
    ) / "city_method_equal_vs_posweight.csv"
    plot.OUT_STEM = (
        plot_dir / "smooth3_target" / f"fig_transfer_adaptation_six_posweight_{TAG}"
    )
    plot.OUT_STEM.parent.mkdir(parents=True, exist_ok=True)

    out_stem = (
        plot.OUT_STEM.with_name(f"{plot.OUT_STEM.name}_no_n")
        if hide_sample_size
        else plot.OUT_STEM
    )
    source = plot.load_source_data()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.75),
        gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.32},
    )
    plot.draw_arm(
        axes[0],
        source,
        arm="New pathogen",
        target_order=plot.PATHOGEN_ORDER,
        title="Adaptation to new pathogens",
        panel_label="a",
        show_sample_size=not hide_sample_size,
        direct_label_target="HBoV",
    )
    plot.draw_arm(
        axes[1],
        source,
        arm="New city",
        target_order=plot.CITY_ORDER,
        title="Adaptation to new cities",
        panel_label="b",
        show_sample_size=not hide_sample_size,
    )
    fig.supxlabel("MAE improvement versus Own (%)", y=0.075, fontsize=7)
    fig.legend(
        handles=[plot.significance_handle()],
        loc="lower right",
        ncol=1,
        bbox_to_anchor=(0.985, 0.075),
        handletextpad=0.45,
    )
    fig.subplots_adjust(left=0.13, right=0.985, top=0.91, bottom=0.22)
    plot.export_source_data(source, out_stem)
    fig.savefig(out_stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_stem.with_suffix('.pdf')}", flush=True)


def write_overview_doc() -> None:
    doc = REPO_ROOT / "docs" / f"multitask_transfer_adaptation_{TAG}.md"
    text = f"""# Sequential transfer adaptation ({TAG})

Smooth-3 predictors **and** Smooth-3 target / MAE.

## Protocol

- Same sequential-transfer design as the main text
- Predictors: logit of trailing 3-week MA positivity
- Target / MAE: Smooth-3 positivity
- PosWeight uses **raw positive counts** as burden weights only; MAE remains Smooth-3
- Evaluation: smooth predictors with smooth-3 target and smooth-3 evaluation

## Outputs

| Stage | Snapshot |
|-------|----------|
| Pathogen 6→2 | `snapshots/transfer_6to2_{TAG}/` |
| City CORE5→NEW4 | `snapshots/transfer_5toN_city_six_{TAG}/` |
| PosWeight | `snapshots/transfer_5toN_city_six_positive_weighted_{TAG}/` |
| Figure | `paper/figures/plot_figures/smooth3_target/fig_transfer_adaptation_six_posweight_{TAG}_no_n.pdf` |

```powershell
.\\[.venv]\\Scripts\\python.exe scripts\\run_multitask_transfer_adaptation_smooth3_target.py
```
""".replace("[.venv]", ".venv")
    doc.write_text(text, encoding="utf-8")
    (doc.parent / "multitask_rate_mae" / "snapshots" / f"transfer_6to2_{TAG}").mkdir(
        parents=True, exist_ok=True
    )
    print(f"Wrote {doc}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-step", type=int, default=1, choices=range(1, 7))
    p.add_argument("--only-step", type=int, default=None, choices=range(1, 7))
    p.add_argument("--show-sample-size", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    steps = (
        {args.only_step}
        if args.only_step is not None
        else set(range(args.from_step, 7))
    )

    with rate_target_prefix(PREFIX):
        if 1 in steps:
            print("=== step 1: transfer 6→2 MAE ===", flush=True)
            mod = importlib.import_module("run_multitask_transfer_6to2")
            configure_6to2(mod)
            mod.main()
            (_snap(f"transfer_6to2_{TAG}") / "protocol.json").write_text(
                json.dumps(
                    {
                        "evaluation": (
                            "smooth predictors with smooth-3 target and "
                            "smooth-3 evaluation"
                        ),
                        "mae_target": "smooth3_positivity",
                        "smooth_k": SMOOTH_K,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        if 2 in steps:
            print("=== step 2: transfer 6→2 pair analysis ===", flush=True)
            mod = importlib.import_module("analyze_transfer_6to2_pairs")
            configure_6to2_pairs(mod)
            mod.main()

        if 3 in steps:
            print("=== step 3: transfer CORE5→NEW4 MAE ===", flush=True)
            mod = importlib.import_module("run_multitask_transfer_5toN_city_six")
            configure_5toN(mod)
            mod.main()

        if 4 in steps:
            print("=== step 4: city pair analysis ===", flush=True)
            mod = importlib.import_module("analyze_transfer_5toN_city_six_pairs")
            configure_5toN_pairs(mod)
            mod.main()

        if 5 in steps:
            print("=== step 5: positive-weighted reaggregation ===", flush=True)
            mod = importlib.import_module(
                "reaggregate_transfer_5toN_city_six_positive_weighted"
            )
            configure_posweight(mod)
            mod.main()

    if 6 in steps:
        print("=== step 6: plot adaptation figure ===", flush=True)
        run_plot(hide_sample_size=not args.show_sample_size)
        write_overview_doc()

    print("Done.", flush=True)


if __name__ == "__main__":
    main()
