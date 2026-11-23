"""City–city and pathogen–pathogen pairwise transfer (shared vs single MAE).

Directed lift (partner → target):
  lift = (mae_single_target - mae_shared_{target+partner} on target) / mae_single_target

Positive ⇒ partner reduces target's test MAE under that multitask mode.

Outputs under output/tables/weekly/multitask_pair_transfer/ and figures/,
plus docs/multitask_pair_transfer.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from multitask_rate.config import output_root  # noqa: E402
from multitask_rate.data import (  # noqa: E402
    CITIES,
    PATHOGENS_EIGHT,
    build_panel,
    select_climate,
)
from multitask_rate.pair_transfer import (  # noqa: E402
    MODES,
    pivot_directed_mean,
    run_city_pairs,
    run_pathogen_pairs,
)

PATHOGENS = list(PATHOGENS_EIGHT)
CITY_IDS = [c[0] for c in CITIES]

OUT = output_root("tables", "weekly", "multitask_pair_transfer")
FIG = output_root("figures", "weekly", "multitask_pair_transfer")
DOC = REPO_ROOT / "docs" / "multitask_pair_transfer.md"


def _heatmap(mat: pd.DataFrame, title: str, path: Path, cmap: str = "RdBu_r") -> None:
    data = mat.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    vmax = np.nanmax(np.abs(data))
    if not np.isfinite(vmax) or vmax < 1e-6:
        vmax = 0.1
    im = ax.imshow(data, cmap=cmap, vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(mat.columns)))
    ax.set_yticks(range(len(mat.index)))
    ax.set_xticklabels(mat.columns, rotation=45, ha="right")
    ax.set_yticklabels(mat.index)
    ax.set_xlabel("Partner (source of help)")
    ax.set_ylabel("Target (evaluated city / pathogen)")
    ax.set_title(title)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="lift vs single")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _md_table(mat: pd.DataFrame, float_fmt: str = "{:.3f}") -> str:
    cols = list(mat.columns)
    header = "| target \\ partner | " + " | ".join(cols) + " |"
    sep = "|---|" + "|".join(["---"] * len(cols)) + "|"
    lines = [header, sep]
    for idx, row in mat.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            cells.append("—" if not np.isfinite(v) else float_fmt.format(v))
        lines.append(f"| {idx} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def summarize_city(long: pd.DataFrame) -> pd.DataFrame:
    """Mean lift across pathogens for each (partner, target, mode)."""
    return (
        long.groupby(["partner", "target", "mode"], as_index=False)
        .agg(
            n_pathogens=("pathogen", "nunique"),
            mean_mae_single=("mae_single", "mean"),
            mean_mae_shared=("mae_shared", "mean"),
            mean_lift=("lift_shared_vs_single", "mean"),
            median_lift=("lift_shared_vs_single", "median"),
        )
        .sort_values(["mode", "mean_lift"], ascending=[True, False])
    )


def _pivot_agg(
    long: pd.DataFrame,
    labels: list[str],
    *,
    value: str,
    how: str,
) -> pd.DataFrame:
    g = long.groupby(["target", "partner"], as_index=False)[value]
    if how == "median":
        frame = g.median()
    else:
        frame = g.mean()
    mat = (
        frame.pivot(index="target", columns="partner", values=value)
        .reindex(index=labels, columns=labels)
    )
    np.fill_diagonal(mat.to_numpy(), np.nan)
    return mat


def write_doc(
    city_mean: pd.DataFrame,
    virus_long: pd.DataFrame,
    city_mat_median: pd.DataFrame,
    city_mat_robust: pd.DataFrame,
    virus_mat_median: pd.DataFrame,
    virus_mat_robust: pd.DataFrame,
    pathogens: list[str],
) -> None:
    n_path = len(pathogens)
    path_list = ", ".join(pathogens)
    text = f"""# Multitask pairwise transfer：城市 / 病毒有向互助

测量「共享训练相对单实体训练」带来的 test MAE 下降，作为**有向互助强度**。

## 协议

同一 holdout：train **2009–2015** → test **2016–2019**；own-lag + `mask_own`；
五城、**八病原**（默认 `PATHOGENS_EIGHT`：{path_list}；不含 SARS-CoV-2）；模式与高级共享消融一致：

`nn_fullshare` / `nn_kendall` / `nn_staged_city_path` / `nn_hypernet` / `nn_contrastive`

对有序对 \\((\\mathrm{{partner}}, \\mathrm{{target}})\\)：

1. 仅用 **target** 数据训该模式 → `mae_single`（在 target 的 test 上评）
2. 用 **target + partner** 数据训同一模式 → `mae_shared`（仍在 target 的 test 上评）
3. \\(\\mathrm{{lift}} = (\\mathrm{{mae\\_single}} - \\mathrm{{mae\\_shared}}) / \\mathrm{{mae\\_single}}\\)

**正 lift** = partner 帮助 target（共享后 MAE 更低）。对角元无定义。

- **城市任务**：固定八病原联合训练；每个城市对 × 每个病原各评一次，再对病原取均值做 K×K。
- **病毒任务**：固定五城；每个病原对在全城池化 test 上评 MAE。

入口：`scripts/run_multitask_pair_transfer.py`
表：`output/tables/weekly/multitask_pair_transfer/`
图：`output/figures/weekly/multitask_pair_transfer/`

> **读图约定**：矩阵 **列 = partner，行 = target** → 「列帮助行」。

> **稳健汇总**：`nn_hypernet` 在仅 1–2 城时极不稳定。下文主表用 **median over modes**；并附 **排除 hypernet 的均值**。分模式全表见同目录 CSV / PNG。

## 1. 城市有向互助（partner → target）

### 主表：跨模式中位数 lift（{n_path} 病原已先平均）

{_md_table(city_mat_median)}

![city median heatmap](../output/figures/weekly/multitask_pair_transfer/city_lift_median_modes.png)

### 对照：排除 hypernet 后的跨模式均值

{_md_table(city_mat_robust)}

![city robust heatmap](../output/figures/weekly/multitask_pair_transfer/city_lift_mean_no_hypernet.png)

长表：`city_pair_by_pathogen_mode.csv`、`city_pair_mean_by_mode.csv`；分模式热图：`city_lift_nn_*.png`。

## 2. 病毒有向互助（partner → target）

### 主表：跨模式中位数 lift

{_md_table(virus_mat_median)}

![virus median heatmap](../output/figures/weekly/multitask_pair_transfer/virus_lift_median_modes.png)

### 对照：排除 hypernet 后的跨模式均值

{_md_table(virus_mat_robust)}

![virus robust heatmap](../output/figures/weekly/multitask_pair_transfer/virus_lift_mean_no_hypernet.png)

长表：`virus_pair_by_mode.csv`；分模式热图：`virus_lift_nn_*.png`。

## 解读注意

1. 这是**参数共享下的迁移收益**，不是 INLA 交叉滞后系数；与 pooled short-joint 的 K×K 符号/滞后不可逐边等同。
2. lift 可为负：partner 干扰 target（负迁移）。
3. Hypernet 在「仅 1–2 个实体」时不稳定，主解读用 median / 去 hypernet 均值。
4. 城市矩阵已对 **八病原** lift 取均值；分病原细节见长表 `n_test`。

## 复现

```powershell
PLACEHOLDER_CMD
```
"""
    text = text.replace(
        "PLACEHOLDER_CMD",
        r".\.venv\Scripts\python.exe scripts\run_multitask_pair_transfer.py",
    )
    DOC.write_text(text, encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    panel = build_panel(PATHOGENS)
    climate = select_climate(panel)
    print("climate:", climate, flush=True)
    print("cities:", CITY_IDS, flush=True)
    print("pathogens:", PATHOGENS, flush=True)

    city_long = run_city_pairs(panel, climate, PATHOGENS, CITY_IDS)
    city_long.to_csv(OUT / "city_pair_by_pathogen_mode.csv", index=False, encoding="utf-8-sig")
    city_mean = summarize_city(city_long)
    city_mean.to_csv(OUT / "city_pair_mean_by_mode.csv", index=False, encoding="utf-8-sig")

    virus_long = run_pathogen_pairs(panel, climate, PATHOGENS)
    virus_long.to_csv(OUT / "virus_pair_by_mode.csv", index=False, encoding="utf-8-sig")

    # Matrices: city_mean already averaged pathogens; then aggregate modes.
    city_for_mat = city_mean.rename(columns={"mean_lift": "lift_shared_vs_single"})
    city_mat_mean = pivot_directed_mean(city_for_mat, CITY_IDS)
    virus_mat_mean = pivot_directed_mean(virus_long, PATHOGENS)
    city_mat_median = _pivot_agg(
        city_for_mat, CITY_IDS, value="lift_shared_vs_single", how="median"
    )
    virus_mat_median = _pivot_agg(
        virus_long, PATHOGENS, value="lift_shared_vs_single", how="median"
    )
    city_no_hyp = city_for_mat[city_for_mat["mode"].ne("nn_hypernet")]
    virus_no_hyp = virus_long[virus_long["mode"].ne("nn_hypernet")]
    city_mat_robust = pivot_directed_mean(city_no_hyp, CITY_IDS)
    virus_mat_robust = pivot_directed_mean(virus_no_hyp, PATHOGENS)

    city_mat_mean.to_csv(OUT / "city_lift_matrix_mean_modes.csv", encoding="utf-8-sig")
    virus_mat_mean.to_csv(OUT / "virus_lift_matrix_mean_modes.csv", encoding="utf-8-sig")
    city_mat_median.to_csv(OUT / "city_lift_matrix_median_modes.csv", encoding="utf-8-sig")
    virus_mat_median.to_csv(OUT / "virus_lift_matrix_median_modes.csv", encoding="utf-8-sig")
    city_mat_robust.to_csv(
        OUT / "city_lift_matrix_mean_no_hypernet.csv", encoding="utf-8-sig"
    )
    virus_mat_robust.to_csv(
        OUT / "virus_lift_matrix_mean_no_hypernet.csv", encoding="utf-8-sig"
    )

    for mode in MODES:
        cm = pivot_directed_mean(city_for_mat, CITY_IDS, mode=mode)
        vm = pivot_directed_mean(virus_long, PATHOGENS, mode=mode)
        cm.to_csv(OUT / f"city_lift_matrix_{mode}.csv", encoding="utf-8-sig")
        vm.to_csv(OUT / f"virus_lift_matrix_{mode}.csv", encoding="utf-8-sig")
        _heatmap(cm, f"City lift (partner→target) | {mode}", FIG / f"city_lift_{mode}.png")
        _heatmap(vm, f"Virus lift (partner→target) | {mode}", FIG / f"virus_lift_{mode}.png")

    _heatmap(
        city_mat_mean,
        "City lift (partner→target) | mean over modes",
        FIG / "city_lift_mean_modes.png",
    )
    _heatmap(
        virus_mat_mean,
        "Virus lift (partner→target) | mean over modes",
        FIG / "virus_lift_mean_modes.png",
    )
    _heatmap(
        city_mat_median,
        "City lift (partner→target) | median over modes",
        FIG / "city_lift_median_modes.png",
    )
    _heatmap(
        virus_mat_median,
        "Virus lift (partner→target) | median over modes",
        FIG / "virus_lift_median_modes.png",
    )
    _heatmap(
        city_mat_robust,
        "City lift (partner→target) | mean excl. hypernet",
        FIG / "city_lift_mean_no_hypernet.png",
    )
    _heatmap(
        virus_mat_robust,
        "Virus lift (partner→target) | mean excl. hypernet",
        FIG / "virus_lift_mean_no_hypernet.png",
    )

    payload = {
        "protocol": "pair_transfer_shared_vs_single_2009_2015_2016_2019",
        "mask": "mask_own",
        "n_pathogens": len(PATHOGENS),
        "cities": CITY_IDS,
        "pathogens": PATHOGENS,
        "modes": list(MODES),
        "climate_vars": climate,
        "definition": {
            "lift": "(mae_single - mae_shared) / mae_single on target test",
            "positive": "partner helps target",
            "city_matrix": "mean lift over pathogens then modes (or per mode files)",
            "virus_matrix": "pooled cities; mean over modes (or per mode files)",
            "pathogen_set": "PATHOGENS_EIGHT (no SARS-CoV-2)",
        },
    }
    (OUT / "protocol.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (OUT / "README.md").write_text(
        "Default pathogen set: PATHOGENS_EIGHT (8). See docs/multitask_pair_transfer.md.\n",
        encoding="utf-8",
    )

    write_doc(
        city_mean,
        virus_long,
        city_mat_median,
        city_mat_robust,
        virus_mat_median,
        virus_mat_robust,
        PATHOGENS,
    )

    print("\nCity matrix (median modes):\n", city_mat_median.round(3).to_string())
    print("\nVirus matrix (median modes):\n", virus_mat_median.round(3).to_string())
    print(f"Wrote {OUT}")
    print(f"Wrote {FIG}")
    print(f"Wrote {DOC}")


if __name__ == "__main__":
    main()
