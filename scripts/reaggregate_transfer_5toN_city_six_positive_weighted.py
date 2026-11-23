"""Positive-weighted re-aggregation of CORE5→NEW4 city-transfer pair results.

Does **not** retrain. Reads committed week-level pairs from
``snapshots/transfer_5toN_city_six_pair_analysis/`` and recomputes city Lift
under pathogen weights = study-site positive counts (six core pathogens).

Also summarizes pathogen-transfer (6→2) aggregation: primary MAE is
equal-weight over city–weeks; optional city-level equal / positive-weighted
means are reported for contrast.

Writes:
  docs/multitask_rate_mae/snapshots/transfer_5toN_city_six_positive_weighted/
  docs/multitask_transfer_5toN_city_six_positive_weighted.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from multitask_rate.data import PATHOGENS_SIX  # noqa: E402

PAIR_SNAP = (
    REPO_ROOT
    / "docs"
    / "multitask_rate_mae"
    / "snapshots"
    / "transfer_5toN_city_six_pair_analysis"
)
PATH_PAIR_SNAP = (
    REPO_ROOT
    / "docs"
    / "multitask_rate_mae"
    / "snapshots"
    / "transfer_6to2_pair_analysis"
)
SITES = REPO_ROOT / "docs" / "paper" / "figures" / "data" / "study_sites_eight_pathogens.csv"
OUT = (
    REPO_ROOT
    / "docs"
    / "multitask_rate_mae"
    / "snapshots"
    / "transfer_5toN_city_six_positive_weighted"
)
DOC = REPO_ROOT / "docs" / "multitask_transfer_5toN_city_six_positive_weighted.md"
Z95 = 1.96
PATHOGENS = list(PATHOGENS_SIX)

CITY_EN = {
    "hangzhou": "Hangzhou",
    "jinan": "Jinan",
    "kunming": "Kunming",
    "lanzhou": "Lanzhou",
    "beijing": "Beijing",
    "shanghai": "Shanghai",
    "guangzhou": "Guangzhou",
    "chongqing": "Chongqing",
    "wuhan": "Wuhan",
}

METHOD_ORDER = [
    "B1_scratch_5plus1",
    "B2_scratch_9",
    "M1_freeze",
    "M2_finetune",
    "M3_staged_city_transfer",
    "M4_geo_init",
    "M5_hypernet_city_probe",
]


def verdict(lo: float, hi: float) -> str:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "unknown"
    if lo > 0:
        return "better"
    if hi < 0:
        return "worse"
    return "ns"


def load_positive_weights() -> pd.DataFrame:
    sites = pd.read_csv(SITES)
    rows = []
    for _, r in sites.iterrows():
        city_en = str(r["city_en"])
        # reverse map
        city = None
        for cid, en in CITY_EN.items():
            if en == city_en:
                city = cid
                break
        if city is None:
            continue
        for p in PATHOGENS:
            rows.append(
                {
                    "city": city,
                    "pathogen": p,
                    "n_positive": float(r[f"positive_{p}"]),
                    "n_tested": float(r[f"tested_{p}"]),
                }
            )
    return pd.DataFrame(rows)


def equal_weight_city_mae(abs_err: pd.Series, pathogen: pd.Series) -> float:
    maes = []
    for _, g in abs_err.groupby(pathogen):
        v = g.to_numpy(float)
        v = v[np.isfinite(v)]
        if len(v):
            maes.append(float(np.mean(v)))
    return float(np.mean(maes)) if maes else float("nan")


def positive_weight_city_mae(
    abs_err: pd.Series, pathogen: pd.Series, weights: dict[str, float]
) -> float:
    num = 0.0
    den = 0.0
    for p, g in abs_err.groupby(pathogen):
        v = g.to_numpy(float)
        v = v[np.isfinite(v)]
        w = float(weights.get(p, 0.0))
        if len(v) == 0 or w <= 0:
            continue
        num += w * float(np.mean(v))
        den += w
    return num / den if den > 0 else float("nan")


def weighted_mean_ci(x: np.ndarray, w: np.ndarray) -> dict:
    x = np.asarray(x, float)
    w = np.asarray(w, float)
    ok = np.isfinite(x) & np.isfinite(w) & (w > 0)
    x, w = x[ok], w[ok]
    n = len(x)
    if n == 0:
        return {
            "mean": float("nan"),
            "se": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "n": 0,
            "n_eff": 0.0,
        }
    W = float(w.sum())
    mu = float((w * x).sum() / W)
    if n == 1:
        return {
            "mean": mu,
            "se": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "n": 1,
            "n_eff": 1.0,
        }
    n_eff = float((W**2) / (w**2).sum())
    # Frequency-weighted analogue of the usual ddof=1 variance.  This reduces
    # to the ordinary sample variance when all row weights are equal.
    variance_denominator = W - float((w**2).sum()) / W
    if n_eff <= 1.0 or variance_denominator <= 0:
        se = float("nan")
    else:
        s2 = float((w * (x - mu) ** 2).sum() / variance_denominator)
        se = float(np.sqrt(s2 / n_eff))
    return {
        "mean": mu,
        "se": se,
        "ci95_low": mu - Z95 * se,
        "ci95_high": mu + Z95 * se,
        "n": n,
        "n_eff": n_eff,
    }


def unweighted_mean_ci(x: np.ndarray) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return {
            "mean": float("nan"),
            "se": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "n": 0,
        }
    mu = float(np.mean(x))
    if n == 1:
        return {
            "mean": mu,
            "se": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "n": 1,
        }
    se = float(np.std(x, ddof=1) / np.sqrt(n))
    return {
        "mean": mu,
        "se": se,
        "ci95_low": mu - Z95 * se,
        "ci95_high": mu + Z95 * se,
        "n": n,
    }


def analyze_city_transfer(weights_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    pairs = pd.read_csv(PAIR_SNAP / "paired_predictions.csv")
    path_sum = pd.read_csv(PAIR_SNAP / "city_method_pathogen_summary.csv")
    wmap = {
        (r.city, r.pathogen): r.n_positive for r in weights_df.itertuples(index=False)
    }

    city_rows = []
    for (city, method), g in pairs.groupby(["city", "method"]):
        w_path = {p: wmap[(city, p)] for p in PATHOGENS if (city, p) in wmap}
        mae_b_eq = equal_weight_city_mae(g["abs_error_baseline"], g["pathogen"])
        mae_m_eq = equal_weight_city_mae(g["abs_error_method"], g["pathogen"])
        mae_b_w = positive_weight_city_mae(
            g["abs_error_baseline"], g["pathogen"], w_path
        )
        mae_m_w = positive_weight_city_mae(g["abs_error_method"], g["pathogen"], w_path)
        lift_eq = (mae_b_eq - mae_m_eq) / mae_b_eq if mae_b_eq else float("nan")
        lift_w = (mae_b_w - mae_m_w) / mae_b_w if mae_b_w else float("nan")

        # Week-level CI.  PosWeight is defined on per-pathogen MAEs, so each
        # pathogen's total positive-count weight must be divided across its
        # scored weeks.  Using the full pathogen weight on every week would
        # inadvertently multiply that pathogen's contribution by its number
        # of scored weeks and would not centre the CI on the PosWeight MAE
        # difference when pathogen-specific sample sizes differ.
        ld = g["loss_diff"].to_numpy(float)
        n_by_pathogen = g.groupby("pathogen")["loss_diff"].transform("count")
        ww = (
            g["pathogen"].map(lambda p: w_path.get(p, 0.0)).to_numpy(float)
            / n_by_pathogen.to_numpy(float)
        )
        ci_eq = unweighted_mean_ci(ld)
        ci_w = weighted_mean_ci(ld, ww)

        city_rows.append(
            {
                "city": city,
                "method": method,
                "method_family": g["method_family"].iloc[0],
                "n_pairs": len(g),
                "mae_own_equal": mae_b_eq,
                "mae_method_equal": mae_m_eq,
                "lift_equal": lift_eq,
                "lift_equal_percent": 100.0 * lift_eq if np.isfinite(lift_eq) else float("nan"),
                "mean_loss_diff_equal": ci_eq["mean"],
                "ci95_low_equal": ci_eq["ci95_low"],
                "ci95_high_equal": ci_eq["ci95_high"],
                "verdict_equal": verdict(ci_eq["ci95_low"], ci_eq["ci95_high"]),
                "mae_own_posweight": mae_b_w,
                "mae_method_posweight": mae_m_w,
                "lift_posweight": lift_w,
                "lift_posweight_percent": 100.0 * lift_w if np.isfinite(lift_w) else float("nan"),
                "mean_loss_diff_posweight": ci_w["mean"],
                "ci95_low_posweight": ci_w["ci95_low"],
                "ci95_high_posweight": ci_w["ci95_high"],
                "n_eff_posweight": ci_w["n_eff"],
                "verdict_posweight": verdict(ci_w["ci95_low"], ci_w["ci95_high"]),
                "sign_flip_to_positive": bool(
                    np.isfinite(lift_eq)
                    and np.isfinite(lift_w)
                    and lift_eq <= 0
                    and lift_w > 0
                ),
            }
        )

    city_sum = pd.DataFrame(city_rows)
    city_sum["method"] = pd.Categorical(
        city_sum["method"], categories=METHOD_ORDER, ordered=True
    )
    city_sum = city_sum.sort_values(["city", "method"]).reset_index(drop=True)

    # pathogen contributions under both schemes for Hangzhou focus already in path_sum;
    # add weight columns
    path_out = path_sum.copy()
    path_out["n_positive_weight"] = path_out.apply(
        lambda r: wmap.get((r["city"], r["pathogen"]), float("nan")), axis=1
    )
    # share of positives within city (six pathogens)
    tot = path_out.groupby("city")["n_positive_weight"].transform("sum")
    path_out["positive_share"] = path_out["n_positive_weight"] / tot

    return city_sum, path_out


def analyze_pathogen_transfer(weights_df: pd.DataFrame) -> pd.DataFrame:
    """Contrast pooling schemes for 6→2 pathogen transfer."""
    city_sum = pd.read_csv(PATH_PAIR_SNAP / "target_method_city_summary.csv")
    target_sum = pd.read_csv(PATH_PAIR_SNAP / "target_method_summary.csv")
    pairs = pd.read_csv(PATH_PAIR_SNAP / "paired_predictions.csv")

    # positives for HBoV/HCoV by CORE5 city
    sites_w = weights_df.copy()
    # extend weights file only has six pathogens; reload sites for HBoV/HCoV
    sites = pd.read_csv(SITES)
    pos_new = []
    for _, r in sites.iterrows():
        city = None
        for cid, en in CITY_EN.items():
            if en == r["city_en"]:
                city = cid
                break
        if city is None:
            continue
        for p in ("HBoV", "HCoV"):
            pos_new.append(
                {"city": city, "pathogen": p, "n_positive": float(r[f"positive_{p}"])}
            )
    pos_df = pd.DataFrame(pos_new)
    wmap = {(r.city, r.pathogen): r.n_positive for r in pos_df.itertuples(index=False)}

    rows = []
    for (target, method), g in city_sum.groupby(["target", "method"]):
        # primary from target_method_summary (pooled equal week)
        prim = target_sum[
            target_sum["target"].eq(target) & target_sum["method"].eq(method)
        ].iloc[0]

        # equal mean of city MAEs
        mae_b_cityeq = float(g["mae_baseline"].mean())
        mae_m_cityeq = float(g["mae_method"].mean())
        lift_cityeq = (mae_b_cityeq - mae_m_cityeq) / mae_b_cityeq

        # positive-weighted mean of city MAEs
        ws = g["city"].map(lambda c: wmap.get((c, target), 0.0)).to_numpy(float)
        mae_b_w = float(np.average(g["mae_baseline"], weights=ws)) if ws.sum() else float("nan")
        mae_m_w = float(np.average(g["mae_method"], weights=ws)) if ws.sum() else float("nan")
        lift_w = (mae_b_w - mae_m_w) / mae_b_w if mae_b_w else float("nan")

        # week-pooled positive-weighted loss_diff CI
        gp = pairs[pairs["target"].eq(target) & pairs["method"].eq(method)].copy()
        gp["w"] = gp["city"].map(lambda c: wmap.get((c, target), 0.0))
        ci_w = weighted_mean_ci(gp["loss_diff"].to_numpy(float), gp["w"].to_numpy(float))

        rows.append(
            {
                "target": target,
                "method": method,
                "n_pairs_pooled": int(prim["n_pairs"]),
                "mae_own_week_equal": float(prim["mae_baseline"]),
                "mae_method_week_equal": float(prim["mae_method"]),
                "lift_week_equal_percent": float(prim["lift_percent"]),
                "verdict_week_equal": prim["verdict"],
                "mae_own_city_equal": mae_b_cityeq,
                "mae_method_city_equal": mae_m_cityeq,
                "lift_city_equal_percent": 100.0 * lift_cityeq,
                "mae_own_city_posweight": mae_b_w,
                "mae_method_city_posweight": mae_m_w,
                "lift_city_posweight_percent": 100.0 * lift_w if np.isfinite(lift_w) else float("nan"),
                "mean_loss_diff_city_posweight": ci_w["mean"],
                "ci95_low_city_posweight": ci_w["ci95_low"],
                "ci95_high_city_posweight": ci_w["ci95_high"],
                "verdict_city_posweight_lossdiff": verdict(
                    ci_w["ci95_low"], ci_w["ci95_high"]
                ),
            }
        )
    return pd.DataFrame(rows)


def write_doc(city_sum: pd.DataFrame, path_xfer: pd.DataFrame, weights_df: pd.DataFrame) -> None:
    # Hangzhou weights share
    hz = weights_df[weights_df.city.eq("hangzhou")].copy()
    hz["share"] = hz["n_positive"] / hz["n_positive"].sum()

    def fmt_city_table(metric: str) -> str:
        # metric in {equal, posweight}
        lines = [
            "| City | Method | Lift% | mean Δ | CI | 判定 |",
            "|------|--------|------:|-------:|----|------|",
        ]
        for city in ["hangzhou", "jinan", "kunming", "lanzhou"]:
            for method in METHOD_ORDER:
                if method.startswith("B"):
                    continue
                r = city_sum[
                    city_sum.city.eq(city) & city_sum.method.eq(method)
                ]
                if r.empty:
                    continue
                r = r.iloc[0]
                if metric == "equal":
                    lift = r.lift_equal_percent
                    mu = r.mean_loss_diff_equal
                    lo, hi = r.ci95_low_equal, r.ci95_high_equal
                    verd = r.verdict_equal
                else:
                    lift = r.lift_posweight_percent
                    mu = r.mean_loss_diff_posweight
                    lo, hi = r.ci95_low_posweight, r.ci95_high_posweight
                    verd = r.verdict_posweight
                mark = "**better**" if verd == "better" else ("**worse**" if verd == "worse" else "ns")
                lines.append(
                    f"| {city} | {method} | {lift:+.1f} | {mu:.5f} | "
                    f"[{lo:.5f}, {hi:.5f}] | {mark} |"
                )
        return "\n".join(lines)

    flips = city_sum[city_sum.sign_flip_to_positive & ~city_sum.method.astype(str).str.startswith("B")]
    flip_txt = ", ".join(f"{r.city}/{r.method}" for r in flips.itertuples(index=False)) or "（无）"

    transfer_rows = city_sum[~city_sum.method.astype(str).str.startswith("B")].copy()
    changed = transfer_rows[transfer_rows.verdict_equal.ne(transfer_rows.verdict_posweight)]
    changed_lines = [
        "| City | Method | Equal | PosWeight |",
        "|------|--------|-------|-----------|",
    ]
    for r in changed.itertuples(index=False):
        changed_lines.append(
            f"| {r.city} | {r.method} | {r.verdict_equal} ({r.lift_equal_percent:+.1f}%) | "
            f"{r.verdict_posweight} ({r.lift_posweight_percent:+.1f}%) |"
        )
    if changed.empty:
        changed_lines.append("| -- | -- | No change | No change |")
    changed_table = "\n".join(changed_lines)

    hz_m1 = transfer_rows[
        transfer_rows.city.eq("hangzhou") & transfer_rows.method.eq("M1_freeze")
    ].iloc[0]
    hz_m1_text = (
        f"杭州 M1 的 Equal 与 PosWeight lift 分别为 "
        f"**{hz_m1.lift_equal_percent:+.1f}%** 和 "
        f"**{hz_m1.lift_posweight_percent:+.1f}%**；对应判定分别为 "
        f"**{hz_m1.verdict_equal}** 和 **{hz_m1.verdict_posweight}**。"
    )

    pair_rel = PAIR_SNAP.relative_to(REPO_ROOT)
    path_pair_rel = PATH_PAIR_SNAP.relative_to(REPO_ROOT)
    out_rel = OUT.relative_to(REPO_ROOT)

    # pathogen transfer short table for M2
    pt = path_xfer.copy()
    pt_lines = [
        "| Target | Method | 周等权 Lift% | 判定 | 城等权 Lift% | 城阳性加权 Lift% | 城阳性加权 loss_diff 判定 |",
        "|--------|--------|-------------:|------|-------------:|-----------------:|--------------------------|",
    ]
    for target in ["HBoV", "HCoV"]:
        for method in [
            "M1_freeze",
            "M2_finetune",
            "M3_staged_transfer",
            "M4_related_init",
            "M5_hypernet_expand",
        ]:
            r = pt[pt.target.eq(target) & pt.method.eq(method)]
            if r.empty:
                continue
            r = r.iloc[0]
            pt_lines.append(
                f"| {target} | {method} | {r.lift_week_equal_percent:+.1f} | {r.verdict_week_equal} | "
                f"{r.lift_city_equal_percent:+.1f} | {r.lift_city_posweight_percent:+.1f} | "
                f"{r.verdict_city_posweight_lossdiff} |"
            )

    hz_w = "\n".join(
        f"| {r.pathogen} | {int(r.n_positive)} | {100*r.share:.1f}% |"
        for r in hz.sort_values("n_positive", ascending=False).itertuples(index=False)
    )

    equal_table = fmt_city_table("equal")
    pos_table = fmt_city_table("posweight")
    pt_table = "\n".join(pt_lines)
    doc = f"""# City transfer re-aggregation: positive-weighted pathogen MAE

配对周误差来自 `{pair_rel}`；本笔记不重训，只重聚合。

本笔记**不重训**，只改聚合权重：用研究点阳性数对六病原 MAE 加权。
脚本：`scripts/reaggregate_transfer_5toN_city_six_positive_weighted.py`
输出：`{out_rel}`

---

## 1. 两种 city 指标

| 方案 | City MAE | 论文现行？ |
|------|----------|------------|
| **Equal** | 六病原 MAE 简单平均 | **是**（`eval_city_mean_mae`） |
| **PosWeight** | 按该城该病原阳性数加权平均 MAE | 本笔记敏感性 / 备选主结果 |

权重来源：[`study_sites_eight_pathogens.csv`](paper/figures/data/study_sites_eight_pathogens.csv)（全时段阳性合计；六核心病原）。

杭州权重（六病原）：

| Pathogen | 阳性 | 占比 |
|----------|-----:|-----:|
{hz_w}

Lift 仍为 `(MAE_Own - MAE_method) / MAE_Own`。
显著性：配对 `loss_diff` 的 mean 渐近 95% CI（等权池化 vs 按病原阳性加权池化）。

---

## 2. 新结果：NEW4 × transfer，Equal vs PosWeight

### 2.1 Equal（与已提交 pair analysis 一致）

{equal_table}

### 2.2 PosWeight（本笔记新表）

{pos_table}

### 2.3 点估计由负转正的 city×method

等权 Lift ≤ 0 且阳性加权 Lift > 0：{flip_txt}

{hz_m1_text}

### 2.4 显著性判定变化（Equal → PosWeight，仅 transfer）

{changed_table}

判定取自上表的未校正渐近 95% CI；小样本城市应结合 `n_pairs` 与
有效样本量解读，不能只依据点估计或区间标签。

---

## 3. 是否应把 PosWeight 当主结果？

作者倾向：主结果用阳性加权（更贴近病例负担）。

方法学利弊（供定稿选择）：

| | Equal | PosWeight |
|--|-------|-----------|
| 优点 | 每种病原同等重要；不被 IFV 主导；与“多病原共享”叙事对齐 | 反映真实病例构成；杭州等不均衡城更接近“临床负担” |
| 风险 | 稀有病原（如 HRV）可左右 city 平均 | IFV 主导平均；稀有病原改善/变差被稀释 |

**建议（本笔记立场，未改正文）**：

1. 若主打“多病原协同 / 不能被单一优势病原带偏”，继续 **Equal 作主结果**，PosWeight 作 SI 敏感性。
2. 若主打“对监测负担最大的病原的实用增益”，可把 **PosWeight 升作主结果**，Equal 作 SI——但须在 Methods 写明权重定义，并报告杭州等权为负、加权为正的敏感性。
3. 无论选哪个，都应同时报告 Equal 与 PosWeight，并避免把小样本城市的
   渐近区间解释为重复训练或跨数据集的不确定性。

---

## 4. Transfer to new pathogens：跨城是怎么平均的？

**现行主结果（6→HBoV/HCoV）不是“五城等权平均 city MAE”，也不是按阳性加权。**

实现：`score()` = 目标病原全部测试 `(city, week)` 上 `|err|` 的 **简单平均**（周等权池化）。
五城只要进入测试 mask，其周样本一并池化；周数多的城贡献更多行，但**每行等权**，且**不乘阳性数**。

| 聚合 | 含义 | 现行？ |
|------|------|--------|
| Week-equal pool | 全城周样本 mean abs error | **是（主结果）** |
| City-equal | 先每城 MAE，再五城简单平均 | 否（对照） |
| City-posweight | 先每城 MAE，再按该城该病原阳性数加权 | 否（对照） |

对照表（来自 `transfer_6to2_pair_analysis` 重聚合；**不改变**“全面显著 better”的主结论）：

{pt_table}

结论：pathogen transfer 主指标是**周等权池化**，不是城等权，也不是阳性加权。阳性加权城平均会略改 Lift 数值，但 HBoV/HCoV 上 transfer 仍为正向且 loss_diff CI 仍 better。

---

## 5. 数据来源

| 用途 | 路径 |
|------|------|
| 配对周预测 / 等权 CI | `{pair_rel}/paired_predictions.csv` |
| 病原分解 | 同目录 `city_method_pathogen_summary.csv` |
| 阳性权重 | `docs/paper/figures/data/study_sites_eight_pathogens.csv` |
| 病原迁移配对 | `{path_pair_rel}/` |
| 本笔记输出 | `{out_rel}/` |

复现：

```powershell
.\\venv\\Scripts\\python.exe scripts\\reaggregate_transfer_5toN_city_six_positive_weighted.py
```
"""
    DOC.write_text(doc, encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    weights = load_positive_weights()
    city_sum, path_out = analyze_city_transfer(weights)
    path_xfer = analyze_pathogen_transfer(weights)

    city_sum.to_csv(OUT / "city_method_equal_vs_posweight.csv", index=False, encoding="utf-8-sig")
    path_out.to_csv(OUT / "pathogen_summary_with_positive_weights.csv", index=False, encoding="utf-8-sig")
    path_xfer.to_csv(
        OUT / "pathogen_transfer_aggregation_contrast.csv", index=False, encoding="utf-8-sig"
    )
    weights[
        weights.city.isin(["hangzhou", "jinan", "kunming", "lanzhou"])
        & weights.pathogen.isin(PATHOGENS)
    ].to_csv(OUT / "positive_weights_used.csv", index=False, encoding="utf-8-sig")

    protocol = {
        "analysis": "transfer_5toN_city_six_positive_weighted_reaggregation",
        "no_retrain": True,
        "pair_source": str(PAIR_SNAP.relative_to(REPO_ROOT)),
        "weight_source": str(SITES.relative_to(REPO_ROOT)),
        "equal_definition": "mean of per-pathogen MAE (paper primary)",
        "posweight_definition": "positive-count weighted mean of per-pathogen MAE",
        "posweight_ci_row_weight": "pathogen positive count divided by that pathogen's number of paired scored weeks",
        "posweight_ci_variance": "weighted asymptotic mean CI with an effective-sample-size and ddof correction",
        "pathogen_transfer_primary": "equal-weight mean |err| over pooled city-weeks (not city-equal, not posweight)",
        "source_script": "scripts/reaggregate_transfer_5toN_city_six_positive_weighted.py",
    }
    (OUT / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (OUT / "README.md").write_text(
        "# Positive-weighted city-transfer re-aggregation\n\n"
        "See [`../../../multitask_transfer_5toN_city_six_positive_weighted.md`]"
        "(../../../multitask_transfer_5toN_city_six_positive_weighted.md).\n",
        encoding="utf-8",
    )

    write_doc(city_sum, path_xfer, weights)

    print(city_sum[
        [
            "city",
            "method",
            "lift_equal_percent",
            "verdict_equal",
            "lift_posweight_percent",
            "verdict_posweight",
            "sign_flip_to_positive",
        ]
    ].to_string(index=False), flush=True)
    print(path_xfer[
        [
            "target",
            "method",
            "lift_week_equal_percent",
            "lift_city_equal_percent",
            "lift_city_posweight_percent",
            "verdict_week_equal",
            "verdict_city_posweight_lossdiff",
        ]
    ].to_string(index=False), flush=True)
    print(f"Wrote {OUT}", flush=True)
    print(f"Wrote {DOC}", flush=True)


if __name__ == "__main__":
    main()
