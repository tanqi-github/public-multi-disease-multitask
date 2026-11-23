"""Pairwise transfer: city–city and pathogen–pathogen sharing lifts.

Protocol (directed partner → target):
  1. Train a model on {target} alone → mae_single on target's test set.
  2. Train the same mode on {target, partner} → mae_shared on target's test set.
  3. lift = (mae_single - mae_shared) / mae_single
     Positive ⇒ partner helps target (shared MAE lower).
"""

from __future__ import annotations

from itertools import combinations
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from multitask_rate.data import (
    LAGS,
    SEED,
    TEST_YEARS,
    TRAIN_YEARS,
    mask_own,
    score,
)

MODES = (
    "nn_fullshare",
    "nn_kendall",
    "nn_staged_city_path",
    "nn_hypernet",
    "nn_contrastive",
)

RELATED = {
    "IFV": ["RSV", "HMPV", "HPIV", "HCoV"],
    "RSV": ["IFV", "HMPV", "HPIV", "HCoV"],
    "HMPV": ["IFV", "RSV", "HPIV"],
    "HPIV": ["IFV", "RSV", "HMPV"],
    "HRV": ["HAdV", "HBoV"],
    "HAdV": ["HRV", "HBoV"],
    "HBoV": ["HRV", "HAdV"],
    "HCoV": ["IFV", "RSV", "HMPV"],
}


def feat(frame: pd.DataFrame, climate: list[str], target: str) -> np.ndarray:
    cols = [f"x_{target}_L{lag}" for lag in LAGS] + [
        "sin1",
        "cos1",
        "sin2",
        "cos2",
        *climate,
    ]
    return frame[cols].to_numpy(float)


def pack(
    panel: pd.DataFrame,
    climate: list[str],
    *,
    pathogens: list[str],
    cities: list[str] | None = None,
) -> dict:
    """Own-lag feature pack for the given pathogen and city subsets."""
    sub_panel = panel if cities is None else panel[panel["city_id"].isin(cities)].copy()
    city_ids = sorted(sub_panel["city_id"].unique())
    if not city_ids:
        raise ValueError("No cities left after filter")
    city_map = {cid: i for i, cid in enumerate(city_ids)}
    pmap = {name: i for i, name in enumerate(pathogens)}
    subs, xs = [], []
    for target in pathogens:
        mask = mask_own(sub_panel, target, climate, TRAIN_YEARS)
        sub = sub_panel.loc[mask].copy()
        if sub.empty:
            continue
        sub["target"] = target
        xs.append(feat(sub, climate, target))
        subs.append(sub.reset_index(drop=True))
    if not subs:
        raise ValueError(f"Empty train pack for pathogens={pathogens} cities={cities}")
    train = pd.concat(subs, ignore_index=True)
    x = np.vstack(xs)
    median = np.nanmedian(x, axis=0)
    median = np.where(np.isfinite(median), median, 0.0)
    x = np.where(np.isfinite(x), x, median)
    mean = x.mean(axis=0)
    std = np.where(x.std(axis=0) > 1e-6, x.std(axis=0), 1.0)
    x = ((x - mean) / std).astype("float32")
    from multitask_rate.data import rate_col

    y = np.array(
        [getattr(row, rate_col(row.target)) for row in train.itertuples(index=False)],
        dtype="float32",
    )
    city = train["city_id"].map(city_map).to_numpy("int64")
    pathogen = train["target"].map(pmap).to_numpy("int64")
    weight = np.sqrt(
        np.array(
            [getattr(row, f"N_{row.target}") for row in train.itertuples(index=False)],
            dtype="float32",
        ).clip(1, 400)
    )
    return {
        "x": x,
        "y": y,
        "city": city,
        "pathogen": pathogen,
        "w": weight,
        "mean": mean,
        "std": std,
        "median": median,
        "city_map": city_map,
        "pmap": pmap,
        "n_cities": len(city_ids),
        "n_pathogens": len(pathogens),
        "n_features": x.shape[1],
        "pathogens": list(pathogens),
        "cities": list(city_ids),
    }


class Encoder(nn.Module):
    def __init__(self, n_features: int, n_cities: int, n_pathogens: int):
        super().__init__()
        self.city = nn.Embedding(n_cities, 16)
        self.pathogen = nn.Embedding(n_pathogens, 16)
        self.trunk = nn.Sequential(
            nn.Linear(n_features + 32, 128),
            nn.GELU(),
            nn.LayerNorm(128),
            nn.Linear(128, 64),
            nn.GELU(),
        )

    def forward(self, x, city, pathogen):
        return self.trunk(torch.cat([x, self.city(city), self.pathogen(pathogen)], -1))


class FullShare(nn.Module):
    def __init__(self, n_features: int, n_cities: int, n_pathogens: int):
        super().__init__()
        self.encoder = Encoder(n_features, n_cities, n_pathogens)
        self.head = nn.Linear(64, 1)

    def encode(self, x, city, pathogen):
        return self.encoder(x, city, pathogen)

    def forward(self, x, city, pathogen):
        return torch.sigmoid(self.head(self.encode(x, city, pathogen))).squeeze(-1)


class HyperNetShare(nn.Module):
    def __init__(self, n_features: int, n_cities: int, n_pathogens: int):
        super().__init__()
        self.encoder = Encoder(n_features, n_cities, n_pathogens)
        self.hyper = nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 64 + 1))

    def encode(self, x, city, pathogen):
        return self.encoder(x, city, pathogen)

    def forward(self, x, city, pathogen):
        h = self.encode(x, city, pathogen)
        gen = self.hyper(self.encoder.pathogen(pathogen))
        logit = (h * gen[:, :64]).sum(dim=-1) + gen[:, 64]
        return torch.sigmoid(logit)


def predict(
    model: nn.Module, data: dict, frame: pd.DataFrame, climate: list[str], target: str
) -> np.ndarray:
    x = feat(frame, climate, target)
    x = np.where(np.isfinite(x), x, data["median"])
    x = ((x - data["mean"]) / data["std"]).astype("float32")
    city = frame["city_id"].map(data["city_map"]).fillna(0).to_numpy("int64")
    pathogen = np.full(len(frame), data["pmap"][target], dtype="int64")
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(x), torch.tensor(city), torch.tensor(pathogen)).numpy()


def _batches(n: int, batch: int = 512):
    perm = torch.randperm(n)
    for start in range(0, n, batch):
        yield perm[start : start + batch]


def train_standard(model: nn.Module, data: dict, epochs: int = 40, lr: float = 1e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    xt, yt, ct, pt, wt = map(
        torch.tensor, (data["x"], data["y"], data["city"], data["pathogen"], data["w"])
    )
    model.train()
    for _ in range(epochs):
        for idx in _batches(len(xt)):
            pred = model(xt[idx], ct[idx], pt[idx])
            loss = (wt[idx] * (pred - yt[idx]).abs()).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model


def train_kendall(model: FullShare, data: dict, epochs: int = 40):
    n_tasks = data["n_pathogens"]
    log_vars = nn.Parameter(torch.zeros(n_tasks))
    opt = torch.optim.AdamW(
        list(model.parameters()) + [log_vars], lr=1e-3, weight_decay=1e-4
    )
    xt, yt, ct, pt, wt = map(
        torch.tensor, (data["x"], data["y"], data["city"], data["pathogen"], data["w"])
    )
    model.train()
    for _ in range(epochs):
        for idx in _batches(len(xt)):
            pred = model(xt[idx], ct[idx], pt[idx])
            abs_err = wt[idx] * (pred - yt[idx]).abs()
            loss = 0.0
            for p in range(n_tasks):
                mask = pt[idx] == p
                if not bool(mask.any()):
                    continue
                s = log_vars[p]
                loss = loss + torch.exp(-s) * abs_err[mask].mean() + s
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model


def train_staged(data: dict, epochs_city: int = 20, epochs_path: int = 20):
    torch.manual_seed(SEED)
    model = FullShare(data["n_features"], data["n_cities"], data["n_pathogens"])
    for p in model.encoder.pathogen.parameters():
        p.requires_grad = False
    train_standard(model, data, epochs=epochs_city, lr=1e-3)
    for p in model.encoder.pathogen.parameters():
        p.requires_grad = True
    train_standard(model, data, epochs=epochs_path, lr=5e-4)
    return model


def train_contrastive(model: FullShare, data: dict, epochs: int = 40, alpha: float = 0.1):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    xt, yt, ct, pt, wt = map(
        torch.tensor, (data["x"], data["y"], data["city"], data["pathogen"], data["w"])
    )
    related_idx = {
        i: [data["pmap"][name] for name in RELATED.get(path, []) if name in data["pmap"]]
        for path, i in data["pmap"].items()
    }
    model.train()
    for _ in range(epochs):
        for idx in _batches(len(xt)):
            pred = model(xt[idx], ct[idx], pt[idx])
            mae = (wt[idx] * (pred - yt[idx]).abs()).mean()
            emb = F.normalize(model.encoder.pathogen.weight, dim=-1)
            align = 0.0
            count = 0
            for p, neigh in related_idx.items():
                if not neigh:
                    continue
                pos = emb[neigh].mean(dim=0)
                align = align + (1.0 - torch.dot(emb[p], pos))
                count += 1
            h = F.normalize(model.encode(xt[idx], ct[idx], pt[idx]), dim=-1)
            enc_loss = 0.0
            enc_n = 0
            for j in range(len(idx)):
                p = int(pt[idx[j]])
                c = int(ct[idx[j]])
                neigh = related_idx.get(p, [])
                if not neigh:
                    continue
                mask = (ct[idx] == c) & torch.isin(pt[idx], torch.tensor(neigh))
                if not bool(mask.any()):
                    continue
                pos = h[mask].mean(dim=0)
                enc_loss = enc_loss + (1.0 - torch.dot(h[j], pos))
                enc_n += 1
            contrast = align / max(count, 1)
            if enc_n:
                contrast = contrast + enc_loss / enc_n
            loss = mae + alpha * contrast
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model


def train_mode(mode: str, data: dict) -> nn.Module:
    torch.manual_seed(SEED)
    nf, nc, np_ = data["n_features"], data["n_cities"], data["n_pathogens"]
    if mode == "nn_fullshare":
        return train_standard(FullShare(nf, nc, np_), data)
    if mode == "nn_kendall":
        return train_kendall(FullShare(nf, nc, np_), data)
    if mode == "nn_staged_city_path":
        return train_staged(data)
    if mode == "nn_hypernet":
        return train_standard(HyperNetShare(nf, nc, np_), data)
    if mode == "nn_contrastive":
        return train_contrastive(FullShare(nf, nc, np_), data)
    raise ValueError(f"Unknown mode: {mode}")


def eval_target_mae(
    model: nn.Module,
    data: dict,
    panel: pd.DataFrame,
    climate: list[str],
    target: str,
    *,
    cities: list[str] | None = None,
) -> dict:
    frame = panel.loc[mask_own(panel, target, climate, TEST_YEARS)].copy()
    if cities is not None:
        frame = frame[frame["city_id"].isin(cities)]
    if frame.empty or target not in data["pmap"]:
        return {"n": 0, "mae": float("nan"), "rmse": float("nan")}
    from multitask_rate.data import rate_col

    pred = predict(model, data, frame, climate, target)
    obs = frame[rate_col(target)].to_numpy(float)
    n = frame[f"N_{target}"].to_numpy(float)
    return score(obs, pred, n)


def _lift(single: float, shared: float) -> float:
    if not np.isfinite(single) or single <= 0 or not np.isfinite(shared):
        return float("nan")
    return float((single - shared) / single)


def run_city_pairs(
    panel: pd.DataFrame,
    climate: list[str],
    pathogens: list[str],
    cities: list[str],
    modes: tuple[str, ...] = MODES,
    log: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Directed city transfer: partner → target_city (helps if lift > 0)."""
    _log = log or (lambda s: print(s, flush=True))
    singles: dict[tuple[str, str], tuple[nn.Module, dict]] = {}
    for city in cities:
        for mode in modes:
            _log(f"[city-single] {city} / {mode}")
            data = pack(panel, climate, pathogens=pathogens, cities=[city])
            singles[(city, mode)] = (train_mode(mode, data), data)

    rows = []
    for a, b in combinations(cities, 2):
        for mode in modes:
            _log(f"[city-pair] {a}+{b} / {mode}")
            data_ab = pack(panel, climate, pathogens=pathogens, cities=[a, b])
            model_ab = train_mode(mode, data_ab)
            for target_city, partner in ((a, b), (b, a)):
                model_s, data_s = singles[(target_city, mode)]
                for pathogen in pathogens:
                    s_single = eval_target_mae(
                        model_s, data_s, panel, climate, pathogen, cities=[target_city]
                    )
                    s_shared = eval_target_mae(
                        model_ab, data_ab, panel, climate, pathogen, cities=[target_city]
                    )
                    rows.append(
                        {
                            "axis": "city",
                            "partner": partner,
                            "target": target_city,
                            "mode": mode,
                            "pathogen": pathogen,
                            "n_test": s_single["n"],
                            "mae_single": s_single["mae"],
                            "mae_shared": s_shared["mae"],
                            "lift_shared_vs_single": _lift(
                                s_single["mae"], s_shared["mae"]
                            ),
                        }
                    )
    return pd.DataFrame(rows)


def run_pathogen_pairs(
    panel: pd.DataFrame,
    climate: list[str],
    pathogens: list[str],
    modes: tuple[str, ...] = MODES,
    log: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Directed pathogen transfer: partner → target_pathogen (helps if lift > 0)."""
    _log = log or (lambda s: print(s, flush=True))
    singles: dict[tuple[str, str], tuple[nn.Module, dict]] = {}
    for pathogen in pathogens:
        for mode in modes:
            _log(f"[virus-single] {pathogen} / {mode}")
            data = pack(panel, climate, pathogens=[pathogen], cities=None)
            singles[(pathogen, mode)] = (train_mode(mode, data), data)

    rows = []
    for p, q in combinations(pathogens, 2):
        for mode in modes:
            _log(f"[virus-pair] {p}+{q} / {mode}")
            data_pq = pack(panel, climate, pathogens=[p, q], cities=None)
            model_pq = train_mode(mode, data_pq)
            for target, partner in ((p, q), (q, p)):
                model_s, data_s = singles[(target, mode)]
                s_single = eval_target_mae(model_s, data_s, panel, climate, target)
                s_shared = eval_target_mae(model_pq, data_pq, panel, climate, target)
                rows.append(
                    {
                        "axis": "pathogen",
                        "partner": partner,
                        "target": target,
                        "mode": mode,
                        "n_test": s_single["n"],
                        "mae_single": s_single["mae"],
                        "mae_shared": s_shared["mae"],
                        "lift_shared_vs_single": _lift(s_single["mae"], s_shared["mae"]),
                    }
                )
    return pd.DataFrame(rows)


def pivot_directed_mean(
    long: pd.DataFrame,
    labels: list[str],
    *,
    value: str = "lift_shared_vs_single",
    mode: str | None = None,
) -> pd.DataFrame:
    """Rows = target, cols = partner; cell = mean lift (partner → target)."""
    frame = long if mode is None else long[long["mode"].eq(mode)]
    if mode is None:
        g = frame.groupby(["target", "partner"], as_index=False)[value].mean()
    else:
        g = frame.groupby(["target", "partner"], as_index=False)[value].mean()
    mat = (
        g.pivot(index="target", columns="partner", values=value)
        .reindex(index=labels, columns=labels)
    )
    for lab in labels:
        mat.loc[lab, lab] = np.nan
    return mat
