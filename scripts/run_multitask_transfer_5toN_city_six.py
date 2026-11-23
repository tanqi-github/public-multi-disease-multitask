"""Sequential transfer: CORE5 × **6 pathogens** → Hangzhou/Jinan/Kunming/Lanzhou.

Additive parallel to `run_multitask_transfer_5toN_city.py` (eight pathogens).
Does **not** overwrite eight-pathogen city-transfer outputs.

Baselines: B0 Own, B1 scratch 5+1, B2 scratch 9 cities.
Transfers: M1 freeze, M2 fine-tune, M3 staged-city, M4 geo-init, M5 hypernet city-probe.

Protocol: mask_own, PATHOGENS_SIX, train 2009–2015 → test 2016–2019.
Primary metric: mean test MAE across six pathogens on the target city;
lift = (MAE_Own - MAE) / MAE_Own.

Writes:
  output/tables/weekly/multitask_transfer_5toN_city_six/
  docs/multitask_rate_mae/snapshots/transfer_5toN_city_six/
  docs/multitask_transfer_5toN_city_six.md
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
    CITIES_CORE5,
    CITIES_CORE5_PLUS_NEW4,
    CITIES_NEW4,
    PATHOGENS_SIX,
    SEED,
    build_panel,
    select_climate,
)
from multitask_rate.pair_transfer import FullShare, train_standard  # noqa: E402
from multitask_rate.transfer_5toN_city import (  # noqa: E402
    CITY_TRANSFER_MIN_TESTED,
    GEO_SOURCE,
    adapt_m1_freeze,
    adapt_m2_finetune,
    adapt_m3_stage_b,
    adapt_m5_city_probe,
    clone_model,
    eval_target_mae_min,
    expand_city_embedding,
    geo_city_init,
    mean_city_init,
    pack_cities,
    pack_with_stats,
    pretrain_fullshare,
    pretrain_hypernet,
    stage_a_freeze_city,
)

PATHOGENS = list(PATHOGENS_SIX)
CORE5 = [c[0] for c in CITIES_CORE5]
NEW4 = [c[0] for c in CITIES_NEW4]
OUT = output_root("tables", "weekly", "multitask_transfer_5toN_city_six")
SNAPSHOT = REPO_ROOT / "docs" / "multitask_rate_mae" / "snapshots" / "transfer_5toN_city_six"
DOC = REPO_ROOT / "docs" / "multitask_transfer_5toN_city_six.md"

# IFV test-year mean missing (audit); for documentation / CSV metadata
IFV_TEST_MISS = {
    "hangzhou": 0.255,
    "jinan": 0.436,
    "kunming": 0.504,
    "lanzhou": 0.135,
}


def eval_city_mean_mae(
    model, data, panel, climate, city: str, pathogens: list[str]
) -> dict:
    maes, ns = [], []
    per = {}
    for p in pathogens:
        s = eval_target_mae_min(model, data, panel, climate, p, cities=[city])
        per[p] = s
        if s["n"] > 0 and np.isfinite(s["mae"]):
            maes.append(s["mae"])
            ns.append(s["n"])
    return {
        "mae": float(np.mean(maes)) if maes else float("nan"),
        "n_test": int(sum(ns)),
        "n_pathogens_scored": len(maes),
        "per_pathogen": per,
    }


def _row(city: str, method: str, mae_own: float, score: dict, **extra) -> dict:
    mae = float(score["mae"])
    lift = (mae_own - mae) / mae_own if mae_own and np.isfinite(mae_own) else float("nan")
    return {
        "city": city,
        "method": method,
        "n_test": int(score["n_test"]),
        "n_pathogens_scored": int(score["n_pathogens_scored"]),
        "mae": mae,
        "mae_own": mae_own,
        "lift_vs_own": lift,
        "ifv_test_miss_frac": IFV_TEST_MISS.get(city, float("nan")),
        **extra,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.mkdir(parents=True, exist_ok=True)

    # Unified N threshold: label week AND logit/lag build both use min_tested=10.
    panel = build_panel(
        PATHOGENS,
        cities=CITIES_CORE5_PLUS_NEW4,
        min_tested=CITY_TRANSFER_MIN_TESTED,
    )
    # Precipitation often missing on GSOD merges; 0 mm is the usual fill for dry weeks.
    panel["prcp_mm"] = panel["prcp_mm"].fillna(0.0)
    climate = select_climate(panel)
    print("climate:", climate, flush=True)
    print("core5:", CORE5, "new4:", NEW4, flush=True)
    print(
        f"min_tested={CITY_TRANSFER_MIN_TESTED} "
        "(unified: label week + lag logits)",
        flush=True,
    )

    data5 = pack_cities(panel, climate, pathogens=PATHOGENS, cities=CORE5)
    print(f"CORE5 pack n={len(data5['y'])}", flush=True)

    print("pretrain fullshare CORE5", flush=True)
    fs5 = pretrain_fullshare(data5, epochs=40)
    print("pretrain staged Stage-A (freeze city) CORE5", flush=True)
    stage_a = stage_a_freeze_city(data5, epochs=20)
    print("pretrain hypernet CORE5", flush=True)
    hyp5 = pretrain_hypernet(data5, epochs=40)

    rows: list[dict] = []
    long_rows: list[dict] = []
    own_mae: dict[str, float] = {}

    for city in NEW4:
        print(f"\n=== target city {city} ===", flush=True)
        cities6 = CORE5 + [city]
        city_map6 = {**data5["city_map"], city: 5}

        # B0 Own
        print("  B0 Own", flush=True)
        data_own = pack_cities(panel, climate, pathogens=PATHOGENS, cities=[city])
        torch.manual_seed(SEED)
        m_own = FullShare(data_own["n_features"], 1, data_own["n_pathogens"])
        train_standard(m_own, data_own, epochs=40, lr=1e-3)
        s_own = eval_city_mean_mae(m_own, data_own, panel, climate, city, PATHOGENS)
        own_mae[city] = float(s_own["mae"])
        rows.append(_row(city, "B0_own", own_mae[city], s_own, family="baseline"))
        for p, sp in s_own["per_pathogen"].items():
            long_rows.append(
                {
                    "city": city,
                    "method": "B0_own",
                    "pathogen": p,
                    "n_test": sp["n"],
                    "mae": sp["mae"],
                }
            )

        # B1 scratch 5+1
        print("  B1 scratch 5+1", flush=True)
        data6 = pack_cities(panel, climate, pathogens=PATHOGENS, cities=cities6)
        torch.manual_seed(SEED)
        m_b1 = FullShare(data6["n_features"], data6["n_cities"], data6["n_pathogens"])
        train_standard(m_b1, data6, epochs=40, lr=1e-3)
        s_b1 = eval_city_mean_mae(m_b1, data6, panel, climate, city, PATHOGENS)
        rows.append(_row(city, "B1_scratch_5plus1", own_mae[city], s_b1, family="baseline"))

        # Target-only pack with CORE5 scaling; city id → slot 5
        data_tgt = pack_with_stats(
            panel,
            climate,
            pathogens=PATHOGENS,
            cities=[city],
            mean=data5["mean"],
            std=data5["std"],
            median=data5["median"],
            city_map=city_map6,
        )

        eval_map = {
            **data5,
            "city_map": city_map6,
            "n_cities": 6,
            "cities": cities6,
        }

        # M1
        print("  M1 freeze", flush=True)
        m1 = clone_model(fs5)
        expand_city_embedding(m1, init_row=mean_city_init(m1))
        adapt_m1_freeze(m1, data_tgt, epochs=20)
        s_m1 = eval_city_mean_mae(m1, eval_map, panel, climate, city, PATHOGENS)
        rows.append(_row(city, "M1_freeze", own_mae[city], s_m1, family="transfer"))

        # M2
        print("  M2 finetune", flush=True)
        m2 = clone_model(fs5)
        expand_city_embedding(m2, init_row=mean_city_init(m2))
        adapt_m2_finetune(m2, data6, epochs=20)
        s_m2 = eval_city_mean_mae(m2, data6, panel, climate, city, PATHOGENS)
        rows.append(_row(city, "M2_finetune", own_mae[city], s_m2, family="transfer"))

        # M3
        print("  M3 staged-city-transfer", flush=True)
        m3 = clone_model(stage_a)
        expand_city_embedding(m3, init_row=mean_city_init(m3))
        adapt_m3_stage_b(m3, data6, epochs=20)
        s_m3 = eval_city_mean_mae(m3, data6, panel, climate, city, PATHOGENS)
        rows.append(
            _row(city, "M3_staged_city_transfer", own_mae[city], s_m3, family="transfer")
        )

        # M4 geo-init
        print("  M4 geo-init", flush=True)
        m4 = clone_model(fs5)
        expand_city_embedding(
            m4, init_row=geo_city_init(m4, city, data5["city_map"])
        )
        adapt_m1_freeze(m4, data_tgt, epochs=20)
        s_m4 = eval_city_mean_mae(m4, eval_map, panel, climate, city, PATHOGENS)
        rows.append(
            _row(
                city,
                "M4_geo_init",
                own_mae[city],
                s_m4,
                family="transfer",
                geo_source=GEO_SOURCE.get(city, ""),
            )
        )

        # M5
        print("  M5 hypernet city-probe", flush=True)
        m5 = clone_model(hyp5)
        expand_city_embedding(m5, init_row=mean_city_init(m5))
        adapt_m5_city_probe(m5, data_tgt, epochs=20)
        s_m5 = eval_city_mean_mae(m5, eval_map, panel, climate, city, PATHOGENS)
        rows.append(
            _row(city, "M5_hypernet_city_probe", own_mae[city], s_m5, family="transfer")
        )

        for method, score in [
            ("B1_scratch_5plus1", s_b1),
            ("M1_freeze", s_m1),
            ("M2_finetune", s_m2),
            ("M3_staged_city_transfer", s_m3),
            ("M4_geo_init", s_m4),
            ("M5_hypernet_city_probe", s_m5),
        ]:
            for p, sp in score["per_pathogen"].items():
                long_rows.append(
                    {
                        "city": city,
                        "method": method,
                        "pathogen": p,
                        "n_test": sp["n"],
                        "mae": sp["mae"],
                    }
                )

    # B2 scratch 9 cities
    print("\n=== B2 scratch CORE5+NEW4 ===", flush=True)
    all9 = CORE5 + NEW4
    data9 = pack_cities(panel, climate, pathogens=PATHOGENS, cities=all9)
    torch.manual_seed(SEED)
    m_b2 = FullShare(data9["n_features"], data9["n_cities"], data9["n_pathogens"])
    train_standard(m_b2, data9, epochs=40, lr=1e-3)
    for city in NEW4:
        s = eval_city_mean_mae(m_b2, data9, panel, climate, city, PATHOGENS)
        rows.append(_row(city, "B2_scratch_9", own_mae[city], s, family="baseline"))
        for p, sp in s["per_pathogen"].items():
            long_rows.append(
                {
                    "city": city,
                    "method": "B2_scratch_9",
                    "pathogen": p,
                    "n_test": sp["n"],
                    "mae": sp["mae"],
                }
            )

    order = [
        "B0_own",
        "B1_scratch_5plus1",
        "B2_scratch_9",
        "M1_freeze",
        "M2_finetune",
        "M3_staged_city_transfer",
        "M4_geo_init",
        "M5_hypernet_city_probe",
    ]
    summary = pd.DataFrame(rows)
    summary["method"] = pd.Categorical(summary["method"], categories=order, ordered=True)
    summary = summary.sort_values(["city", "method"]).reset_index(drop=True)
    long_df = pd.DataFrame(long_rows)

    out_csv = OUT / "transfer_5toN_by_city_method.csv"
    summary.to_csv(out_csv, index=False, encoding="utf-8-sig")
    long_df.to_csv(OUT / "transfer_5toN_by_city_method_pathogen.csv", index=False, encoding="utf-8-sig")
    shutil.copy2(out_csv, SNAPSHOT / out_csv.name)
    shutil.copy2(
        OUT / "transfer_5toN_by_city_method_pathogen.csv",
        SNAPSHOT / "transfer_5toN_by_city_method_pathogen.csv",
    )

    wide = summary.pivot(index="city", columns="method", values="mae")
    wide_lift = summary.pivot(index="city", columns="method", values="lift_vs_own")
    wide.to_csv(OUT / "mae_wide.csv", encoding="utf-8-sig")
    wide_lift.to_csv(OUT / "lift_wide.csv", encoding="utf-8-sig")
    shutil.copy2(OUT / "mae_wide.csv", SNAPSHOT / "mae_wide.csv")
    shutil.copy2(OUT / "lift_wide.csv", SNAPSHOT / "lift_wide.csv")

    # IFV-only subtable
    ifv = long_df[long_df["pathogen"].eq("IFV")].copy()
    ifv_own = ifv[ifv["method"].eq("B0_own")][["city", "mae"]].rename(
        columns={"mae": "mae_own"}
    )
    ifv = ifv.merge(ifv_own, on="city", how="left")
    ifv["lift_vs_own"] = (ifv["mae_own"] - ifv["mae"]) / ifv["mae_own"]
    ifv.to_csv(OUT / "ifv_only_by_city_method.csv", index=False, encoding="utf-8-sig")
    shutil.copy2(OUT / "ifv_only_by_city_method.csv", SNAPSHOT / "ifv_only_by_city_method.csv")

    mean_lifts = (
        summary[summary["family"] == "transfer"]
        .groupby("method", observed=True)["lift_vs_own"]
        .mean()
        .to_dict()
    )
    payload = {
        "protocol": "transfer_CORE5_to_NEW4_cities_six_pathogens_mask_own",
        "core5": CORE5,
        "new4": NEW4,
        "pathogens": PATHOGENS,
        "mask": "mask_own",
        "min_tested": CITY_TRANSFER_MIN_TESTED,
        "min_tested_applies_to": "label_week_and_lag_logit_build",
        "threshold_note": (
            "Unified N>=10: build_panel(min_tested=10) for logits/lags "
            "and mask_own_min(min_tested=10) for label weeks."
        ),
        "prcp_impute": 0.0,
        "metric": "mean_MAE_across_6_pathogens_on_target_city_test",
        "geo_source": GEO_SOURCE,
        "ifv_test_miss_frac": IFV_TEST_MISS,
        "mean_lift_vs_own_by_method": {k: float(v) for k, v in mean_lifts.items()},
        "source_script": "scripts/run_multitask_transfer_5toN_city_six.py",
        "note": (
            "Additive six-pathogen city transfer. Does not replace eight-pathogen "
            "run (scripts/run_multitask_transfer_5toN_city.py)."
        ),
    }
    (OUT / "protocol.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    shutil.copy2(OUT / "protocol.json", SNAPSHOT / "protocol.json")

    _write_doc(summary, wide, wide_lift, payload)
    print(summary.to_string(index=False), flush=True)
    print(json.dumps(payload["mean_lift_vs_own_by_method"], indent=2), flush=True)
    print(f"Wrote {OUT} and {DOC}", flush=True)


def _fmt(mae: float, lift: float, is_own: bool = False) -> str:
    if is_own:
        return f"{mae:.4f}"
    return f"{mae:.4f} ({lift*100:+.1f}%)"


def _write_doc(summary, wide, wide_lift, payload) -> None:
    methods = [
        "B0_own",
        "M1_freeze",
        "M2_finetune",
        "M3_staged_city_transfer",
        "M4_geo_init",
        "M5_hypernet_city_probe",
        "B1_scratch_5plus1",
        "B2_scratch_9",
    ]
    header = (
        "| City | IFV test miss | Own (B0) | M1 Freeze | M2 Fine-tune | "
        "M3 Staged-city | M4 Geo-init | M5 Hypernet | B1 Scratch 5+1 | B2 Scratch 9 |"
    )
    sep = "|" + "|".join(["------"] * 11) + "|"
    lines = [header, sep]
    for city in NEW4:
        cells = [city, f"{IFV_TEST_MISS[city]*100:.1f}%"]
        for m in methods:
            mae = float(wide.loc[city, m])
            lift = float(wide_lift.loc[city, m])
            cells.append(_fmt(mae, lift, is_own=(m == "B0_own")))
        lines.append("| " + " | ".join(cells) + " |")
    mean_cells = ["Mean lift vs Own", "—"]
    for m in methods:
        if m == "B0_own":
            mean_cells.append("—")
        else:
            v = float(summary.loc[summary["method"] == m, "lift_vs_own"].mean())
            mean_cells.append(f"{v*100:+.1f}%")
    lines.append("| " + " | ".join(mean_cells) + " |")

    n_test_by_city = (
        summary[summary["method"] == "B0_own"].set_index("city")["n_test"].to_dict()
    )
    mean_lifts = payload["mean_lift_vs_own_by_method"]
    doc = f"""# Transfer learning: CORE5 → new cities × **six pathogens**

Additive parallel to the eight-pathogen city transfer
([`multitask_transfer_5toN_city.md`](multitask_transfer_5toN_city.md)).
Does **not** replace that run.

Narrative role: starting from **5 cities × 6 pathogens**, this is the **city**
expansion arm (transfer the same six pathogens to Hangzhou / Jinan / Kunming / Lanzhou).
The **pathogen** expansion arm is 6→2 ([`multitask_transfer_6to2.md`](multitask_transfer_6to2.md)).

```mermaid
flowchart LR
  pretrain[Pretrain_CORE5_x_6path]
  expand[Expand_city_embedding]
  adapt[Adapt_on_new_city]
  eval[Eval_new_city_test_MAE]
  pretrain --> expand --> adapt --> eval
  own[Own_single_city] --> eval
  joint[Scratch_CORE5_plus_new] --> eval
```

## Protocol

| Item | Setting |
|------|---------|
| Source (CORE5) | beijing, shanghai, guangzhou, chongqing, wuhan |
| Targets (NEW4) | hangzhou, jinan, kunming, lanzhou |
| Pathogens | {", ".join(PATHOGENS)} |
| Mask + lag logits | Unified **min_tested={CITY_TRANSFER_MIN_TESTED}** (`build_panel` and label mask) |
| Climate | `prcp_mm` NaN → 0 |
| Holdout | Train 2009–2015 → Test 2016–2019 |
| Metric | Mean MAE over **six** pathogens on the target city test set |
| Lift | \\((\\mathrm{{MAE}}_\\mathrm{{Own}}-\\mathrm{{MAE}})/\\mathrm{{MAE}}_\\mathrm{{Own}}\\) |

Wuhan stays in the **source** pool (not a transfer target).

### Coverage (`n_test` = sum over 6 pathogens)

| City | IFV test miss (audit) | This run `n_test` | Note |
|------|----------------------|------------------:|------|
| hangzhou | 25.5% | **{int(n_test_by_city.get("hangzhou", 0))}** | Main-claim city |
| lanzhou | 13.5% | **{int(n_test_by_city.get("lanzhou", 0))}** | Solid secondary |
| kunming | 50.4% | **{int(n_test_by_city.get("kunming", 0))}** | Thinner; caution |
| jinan | 43.6% | **{int(n_test_by_city.get("jinan", 0))}** | Exploratory |

## Methods

Same B0–B2 / M1–M5 as the eight-pathogen city transfer; pathogen embedding size is **6**.

| ID | Description |
|----|-------------|
| **B0 Own** | Fullshare on target city only (6 pathogens) |
| **M1 Freeze** | Fullshare@CORE5 → expand city emb (mean of 5) → freeze trunk/pathogen; train city emb+head on target |
| **M2 Fine-tune** | Fullshare@CORE5 → expand → unfreeze all; continue on CORE5+target |
| **M3 Staged-city** | Stage A on CORE5 (**freeze city emb**) → expand → Stage B on CORE5+target |
| **M4 Geo-init** | Like M1; new city emb = mapped source (杭州←上海, 济南←北京, 昆明←广州, 兰州←重庆) |
| **M5 Hypernet city-probe** | Hypernet@CORE5 → expand city emb → train city emb+hyper (trunk frozen) on target |
| **B1 Scratch 5+1** | Fullshare from scratch on CORE5+target |
| **B2 Scratch 9** | Fullshare from scratch on CORE5+NEW4 |

## Results (mean MAE over 6 pathogens; % = lift vs Own)

{chr(10).join(lines)}

## Reading

PLACEHOLDER_READING

**Sources:** [`snapshots/transfer_5toN_city_six/`](multitask_rate_mae/snapshots/transfer_5toN_city_six/) · `scripts/run_multitask_transfer_5toN_city_six.py`.

Eight-pathogen counterpart: [`multitask_transfer_5toN_city.md`](multitask_transfer_5toN_city.md).

```powershell
.\\.venv\\Scripts\\python.exe scripts\\run_multitask_transfer_5toN_city_six.py
```
"""
    DOC.write_text(doc, encoding="utf-8")
    best = (
        summary[summary["family"] == "transfer"]
        .sort_values("lift_vs_own", ascending=False)
        .groupby("city", as_index=False)
        .first()
    )
    bullets = []
    for _, r in best.iterrows():
        bullets.append(
            f"- **{r['city']}**: best transfer `{r['method']}` "
            f"MAE={r['mae']:.4f} (lift {r['lift_vs_own']*100:+.1f}%), "
            f"n_test={int(r['n_test'])}."
        )
    mean_m1 = float(mean_lifts.get("M1_freeze", float("nan")))
    mean_m2 = float(mean_lifts.get("M2_finetune", float("nan")))
    mean_m3 = float(mean_lifts.get("M3_staged_city_transfer", float("nan")))
    reading = (
        "\n".join(bullets)
        + f"\n- Mean transfer lift (NEW4): M1 **{mean_m1*100:+.1f}%**, "
        f"M2 **{mean_m2*100:+.1f}%**, M3 **{mean_m3*100:+.1f}%**.\n"
        "- Prefer **hangzhou / lanzhou** for main claims; jinan/kunming thinner.\n"
    )
    text = DOC.read_text(encoding="utf-8")
    text = text.replace("PLACEHOLDER_READING", reading)
    DOC.write_text(text, encoding="utf-8")
    (SNAPSHOT / "README.md").write_text(
        "Snapshot of CORE5→NEW4 city transfer (six pathogens). "
        "See docs/multitask_transfer_5toN_city_six.md.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
