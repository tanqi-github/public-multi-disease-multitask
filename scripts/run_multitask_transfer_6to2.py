"""Sequential transfer: pretrain on 6 pathogens → adapt to HBoV / HCoV.

Baselines: B0 Own, B1 scratch 6+1, B2 scratch 8.
Transfers: M1 freeze, M2 fine-tune, M3 staged-transfer, M4 related-init+freeze,
           M5 hypernet expand.

Protocol: mask_own, train 2009–2015 → test 2016–2019.
lift = (MAE_Own - MAE) / MAE_Own on the target test set.

Writes:
  output/tables/weekly/multitask_transfer_6to2/
  docs/multitask_rate_mae/snapshots/transfer_6to2/
  docs/multitask_transfer_6to2.md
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
    PATHOGENS_SIX,
    SEED,
    build_panel,
    select_climate,
)
from multitask_rate.pair_transfer import (  # noqa: E402
    FullShare,
    eval_target_mae,
    pack,
    train_mode,
    train_standard,
)
from multitask_rate.transfer_6to2 import (  # noqa: E402
    adapt_m1_freeze,
    adapt_m2_finetune,
    adapt_m3_stage_b,
    adapt_m5_hyper_emb,
    clone_model,
    expand_pathogen_embedding,
    mean_init_vector,
    pack_with_stats,
    pretrain_fullshare,
    pretrain_hypernet,
    related_init_vector,
    stage_a_fullshare,
)

CORE6 = list(PATHOGENS_SIX)
TARGETS = ["HBoV", "HCoV"]
EIGHT = list(PATHOGENS_EIGHT)
OUT = output_root("tables", "weekly", "multitask_transfer_6to2")
SNAPSHOT = REPO_ROOT / "docs" / "multitask_rate_mae" / "snapshots" / "transfer_6to2"
DOC = REPO_ROOT / "docs" / "multitask_transfer_6to2.md"


def _row(target: str, method: str, mae_own: float, score: dict, **extra) -> dict:
    mae = float(score["mae"])
    lift = (mae_own - mae) / mae_own if mae_own and mae_own == mae_own else float("nan")
    return {
        "target": target,
        "method": method,
        "n_test": int(score["n"]),
        "mae": mae,
        "mae_own": mae_own,
        "lift_vs_own": lift,
        **extra,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.mkdir(parents=True, exist_ok=True)

    panel = build_panel(EIGHT)
    climate = select_climate(panel)
    print("climate:", climate, flush=True)
    print("core6:", CORE6, "targets:", TARGETS, flush=True)

    data6 = pack(panel, climate, pathogens=CORE6)
    print(f"pretrain pack n={len(data6['y'])}", flush=True)

    # Shared Stage-A / fullshare / hypernet pretrains (once)
    print("pretrain fullshare on core6", flush=True)
    fs6 = pretrain_fullshare(data6, epochs=40)
    print("pretrain staged Stage-A on core6", flush=True)
    stage_a = stage_a_fullshare(data6, epochs=20)
    print("pretrain hypernet on core6", flush=True)
    hyp6 = pretrain_hypernet(data6, epochs=40)

    rows: list[dict] = []
    own_mae: dict[str, float] = {}

    for target in TARGETS:
        pathogens7 = CORE6 + [target]
        print(f"\n=== target {target} ===", flush=True)

        # B0 Own
        print("  B0 Own", flush=True)
        data_own = pack(panel, climate, pathogens=[target])
        torch.manual_seed(SEED)
        m_own = FullShare(data_own["n_features"], data_own["n_cities"], 1)
        train_standard(m_own, data_own, epochs=40, lr=1e-3)
        s_own = eval_target_mae(m_own, data_own, panel, climate, target)
        own_mae[target] = float(s_own["mae"])
        rows.append(_row(target, "B0_own", own_mae[target], s_own, family="baseline"))

        # B1 scratch 6+1
        print("  B1 scratch 6+1 fullshare", flush=True)
        data7 = pack(panel, climate, pathogens=pathogens7)
        m_b1 = train_mode("nn_fullshare", data7)
        s_b1 = eval_target_mae(m_b1, data7, panel, climate, target)
        rows.append(_row(target, "B1_scratch_6plus1", own_mae[target], s_b1, family="baseline"))

        # B2 scratch 8 (shared across targets — train once outside? need both in model)
        # Trained once after loop for efficiency; placeholder filled below.

        # Target-only pack with core-6 feature scaling; pathogen id → slot 6 after expand
        data_tgt_scaled = pack_with_stats(
            panel,
            climate,
            [target],
            mean=data6["mean"],
            std=data6["std"],
            median=data6["median"],
            city_map=data6["city_map"],
        )
        data_tgt_scaled["pathogen"] = np.full(
            len(data_tgt_scaled["y"]), 6, dtype="int64"
        )
        data_tgt_scaled["pmap"] = {target: 6}
        data_tgt_scaled["n_pathogens"] = 7
        data_tgt_scaled["pathogens"] = pathogens7

        data7_adapt = pack(panel, climate, pathogens=pathogens7)

        # M1 Freeze trunk (new emb ← mean of core-6; train emb+head)
        print("  M1 freeze", flush=True)
        m1 = clone_model(fs6)
        expand_pathogen_embedding(m1, init_row=mean_init_vector(m1))
        adapt_m1_freeze(m1, data_tgt_scaled, epochs=20)
        # eval stats: use data6 scaling + expanded pmap
        eval1 = {
            **data6,
            "pmap": {**data6["pmap"], target: 6},
            "n_pathogens": 7,
            "pathogens": pathogens7,
        }
        s_m1 = eval_target_mae(m1, eval1, panel, climate, target)
        rows.append(_row(target, "M1_freeze", own_mae[target], s_m1, family="transfer"))

        # M2 Full fine-tune on 6+target
        print("  M2 finetune", flush=True)
        m2 = clone_model(fs6)
        expand_pathogen_embedding(m2, init_row=mean_init_vector(m2))
        adapt_m2_finetune(m2, data7_adapt, epochs=20)
        s_m2 = eval_target_mae(m2, data7_adapt, panel, climate, target)
        rows.append(_row(target, "M2_finetune", own_mae[target], s_m2, family="transfer"))

        # M3 Staged-transfer
        print("  M3 staged-transfer", flush=True)
        m3 = clone_model(stage_a)
        expand_pathogen_embedding(m3, init_row=mean_init_vector(m3))
        adapt_m3_stage_b(m3, data7_adapt, epochs=20)
        s_m3 = eval_target_mae(m3, data7_adapt, panel, climate, target)
        rows.append(
            _row(target, "M3_staged_transfer", own_mae[target], s_m3, family="transfer")
        )

        # M4 Related-init + freeze (M1-style)
        print("  M4 related-init", flush=True)
        m4 = clone_model(fs6)
        init = related_init_vector(m4, target, data6["pmap"])
        expand_pathogen_embedding(m4, init_row=init)
        adapt_m1_freeze(m4, data_tgt_scaled, epochs=20)
        s_m4 = eval_target_mae(m4, eval1, panel, climate, target)
        rows.append(
            _row(target, "M4_related_init", own_mae[target], s_m4, family="transfer")
        )

        # M5 Hypernet expand (new emb ← mean of core-6; train emb+hyper)
        print("  M5 hypernet-expand", flush=True)
        m5 = clone_model(hyp6)
        expand_pathogen_embedding(m5, init_row=mean_init_vector(m5))
        adapt_m5_hyper_emb(m5, data_tgt_scaled, epochs=20)
        s_m5 = eval_target_mae(m5, eval1, panel, climate, target)
        rows.append(
            _row(target, "M5_hypernet_expand", own_mae[target], s_m5, family="transfer")
        )

    # B2 scratch 8 — one model, eval both targets
    print("\n=== B2 scratch 8 fullshare ===", flush=True)
    data8 = pack(panel, climate, pathogens=EIGHT)
    m_b2 = train_mode("nn_fullshare", data8)
    for target in TARGETS:
        s = eval_target_mae(m_b2, data8, panel, climate, target)
        rows.append(_row(target, "B2_scratch_8", own_mae[target], s, family="baseline"))

    summary = pd.DataFrame(rows)
    # Stable method order
    order = [
        "B0_own",
        "B1_scratch_6plus1",
        "B2_scratch_8",
        "M1_freeze",
        "M2_finetune",
        "M3_staged_transfer",
        "M4_related_init",
        "M5_hypernet_expand",
    ]
    summary["method"] = pd.Categorical(summary["method"], categories=order, ordered=True)
    summary = summary.sort_values(["target", "method"]).reset_index(drop=True)

    out_csv = OUT / "transfer_6to2_by_target_method.csv"
    summary.to_csv(out_csv, index=False, encoding="utf-8-sig")
    shutil.copy2(out_csv, SNAPSHOT / out_csv.name)

    wide = summary.pivot(index="target", columns="method", values="mae")
    wide_lift = summary.pivot(index="target", columns="method", values="lift_vs_own")
    wide.to_csv(OUT / "mae_wide.csv", encoding="utf-8-sig")
    wide_lift.to_csv(OUT / "lift_wide.csv", encoding="utf-8-sig")
    shutil.copy2(OUT / "mae_wide.csv", SNAPSHOT / "mae_wide.csv")
    shutil.copy2(OUT / "lift_wide.csv", SNAPSHOT / "lift_wide.csv")

    mean_lifts = (
        summary[summary["family"] == "transfer"]
        .groupby("method", observed=True)["lift_vs_own"]
        .mean()
        .to_dict()
    )
    payload = {
        "protocol": "transfer_6_to_HBoV_HCoV_mask_own",
        "core6": CORE6,
        "targets": TARGETS,
        "mask": "mask_own",
        "train_years": "2009-2015",
        "test_years": "2016-2019",
        "mean_lift_vs_own_by_method": {k: float(v) for k, v in mean_lifts.items()},
        "source_script": "scripts/run_multitask_transfer_6to2.py",
    }
    (OUT / "protocol.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    shutil.copy2(OUT / "protocol.json", SNAPSHOT / "protocol.json")

    _write_doc(summary, wide, wide_lift, payload)
    print(summary.to_string(index=False), flush=True)
    print(json.dumps(payload["mean_lift_vs_own_by_method"], indent=2), flush=True)
    print(f"Wrote {OUT} and {DOC}", flush=True)


def _fmt_mae(mae: float, lift: float, is_own: bool = False) -> str:
    if is_own:
        return f"{mae:.4f}"
    sign = "+" if lift >= 0 else ""
    return f"{mae:.4f} ({sign}{lift*100:.1f}%)"


def _write_doc(
    summary: pd.DataFrame,
    wide: pd.DataFrame,
    wide_lift: pd.DataFrame,
    payload: dict,
) -> None:
    methods = [
        "B0_own",
        "M1_freeze",
        "M2_finetune",
        "M3_staged_transfer",
        "M4_related_init",
        "M5_hypernet_expand",
        "B1_scratch_6plus1",
        "B2_scratch_8",
    ]
    header = (
        "| Target | Own (B0) | M1 Freeze | M2 Fine-tune | M3 Staged-transfer | "
        "M4 Related-init | M5 Hypernet | B1 Scratch 6+1 | B2 Scratch 8 |"
    )
    sep = "|" + "|".join(["------"] * 9) + "|"
    lines = [header, sep]
    for target in TARGETS:
        cells = [target]
        for m in methods:
            mae = float(wide.loc[target, m])
            lift = float(wide_lift.loc[target, m])
            cells.append(_fmt_mae(mae, lift, is_own=(m == "B0_own")))
        lines.append("| " + " | ".join(cells) + " |")

    # Mean lift row for transfer + baselines vs own
    mean_cells = ["Mean lift vs Own"]
    for m in methods:
        if m == "B0_own":
            mean_cells.append("—")
        else:
            v = float(summary.loc[summary["method"] == m, "lift_vs_own"].mean())
            mean_cells.append(f"{v*100:+.1f}%")
    lines.append("| " + " | ".join(mean_cells) + " |")

    doc = f"""# Transfer learning: core-6 → HBoV / HCoV

Pretrain multitask NN on **six** pathogens, then adapt to **HBoV** and **HCoV**.
Compare test MAE lift vs single-task Own on the new pathogen.

## Protocol

| Item | Setting |
|------|---------|
| Source | IFV, RSV, HRV, HAdV, HMPV, HPIV |
| Targets | HBoV, HCoV (evaluated separately) |
| Mask | `mask_own` |
| Holdout | Train 2009–2015 → Test 2016–2019 |
| Lift | \\((\\mathrm{{MAE}}_\\mathrm{{Own}}-\\mathrm{{MAE}})/\\mathrm{{MAE}}_\\mathrm{{Own}}\\) (positive = improvement) |

## Methods

| ID | Description |
|----|-------------|
| **B0 Own** | Train NN on target only (from scratch) |
| **M1 Freeze** | Fullshare on 6 → expand emb (init = mean of 6) → freeze trunk/city; train emb+head on target |
| **M2 Fine-tune** | Fullshare on 6 → expand → unfreeze all; continue on 6+target |
| **M3 Staged-transfer** | Stage A on 6 (freeze pathogen emb) → expand → Stage B on 6+target |
| **M4 Related-init** | Like M1, but new emb = mean of RELATED sources (HBoV←HRV/HAdV; HCoV←IFV/RSV/HMPV) |
| **M5 Hypernet-expand** | Hypernet on 6 → expand emb (mean init) → train emb+hyper (trunk frozen) on target |
| **B1 Scratch 6+1** | Fullshare from scratch on 6+target |
| **B2 Scratch 8** | Fullshare from scratch on all eight |

## Results (test MAE; % = lift vs Own)

{chr(10).join(lines)}

Best transfer per target (highest lift among M1–M5): see CSV.

**Sources:** [`snapshots/transfer_6to2/`](multitask_rate_mae/snapshots/transfer_6to2/) · `scripts/run_multitask_transfer_6to2.py`.

```powershell
.\\.venv\\Scripts\\python.exe scripts\\run_multitask_transfer_6to2.py
```

## Notes

- Feature scaling for M1/M4/M5 adaptation uses the core-6 pretrain pack (trunk-consistent).
- M2/M3 Stage B and B1/B2 use their own joint-pack standardization.
- Pair-transfer co-training is a different protocol (no sequential pretrain); this note is sequential 6→2.
"""
    DOC.write_text(doc, encoding="utf-8")
    (SNAPSHOT / "README.md").write_text(
        "Snapshot of transfer_6to2 results. See docs/multitask_transfer_6to2.md.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
