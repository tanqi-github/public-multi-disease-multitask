"""Helpers for CORE5 → new-city sequential transfer (expand city embedding)."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from multitask_rate.data import SEED, TEST_YEARS, TRAIN_YEARS, score
from multitask_rate.pair_transfer import (
    FullShare,
    HyperNetShare,
    feat,
    predict,
    train_standard,
)

# Sparse new cities: many weeks have 5–19 tests; MIN_TESTED=20 empties Lanzhou train.
CITY_TRANSFER_MIN_TESTED = 10


def mask_own_min(
    panel: pd.DataFrame,
    target: str,
    climate_vars: list[str],
    years: set[int],
    *,
    min_tested: int = CITY_TRANSFER_MIN_TESTED,
    require_l3: bool = True,
) -> pd.Series:
    """Like mask_own but with a configurable N threshold for sparse cities."""
    from multitask_rate.data import RATE_PREFIX

    ok = (
        panel["year"].isin(years)
        & panel[f"N_{target}"].ge(min_tested)
        & panel[f"Y_{target}"].notna()
        & panel[f"x_{target}_L1"].notna()
        & panel[f"x_{target}_L2"].notna()
    )
    if require_l3:
        ok &= panel[f"x_{target}_L3"].notna()
    target_col = f"{RATE_PREFIX}_{target}"
    if target_col in panel.columns:
        ok &= panel[target_col].notna() & np.isfinite(panel[target_col].to_numpy(float))
    for col in climate_vars:
        ok &= panel[col].notna()
    return ok

# Nearest source-city embedding for M4 geo init.
GEO_SOURCE = {
    "hangzhou": "shanghai",
    "jinan": "beijing",
    "kunming": "guangzhou",
    "lanzhou": "chongqing",
}


def pack_cities(
    panel: pd.DataFrame,
    climate: list[str],
    *,
    pathogens: list[str],
    cities: list[str],
    min_tested: int = CITY_TRANSFER_MIN_TESTED,
) -> dict:
    """Own-lag pack restricted to the given city_id list (order = embedding ids)."""
    sub_panel = panel[panel["city_id"].isin(cities)].copy()
    city_map = {cid: i for i, cid in enumerate(cities)}
    pmap = {name: i for i, name in enumerate(pathogens)}
    subs, xs = [], []
    for target in pathogens:
        mask = mask_own_min(
            sub_panel, target, climate, TRAIN_YEARS, min_tested=min_tested
        )
        sub = sub_panel.loc[mask].copy()
        if sub.empty:
            continue
        sub["target"] = target
        xs.append(feat(sub, climate, target))
        subs.append(sub.reset_index(drop=True))
    if not subs:
        raise ValueError(f"Empty pack for cities={cities}")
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
        "n_cities": len(cities),
        "n_pathogens": len(pathogens),
        "n_features": x.shape[1],
        "pathogens": list(pathogens),
        "cities": list(cities),
    }


def pack_with_stats(
    panel: pd.DataFrame,
    climate: list[str],
    *,
    pathogens: list[str],
    cities: list[str],
    mean: np.ndarray,
    std: np.ndarray,
    median: np.ndarray,
    city_map: dict,
    min_tested: int = CITY_TRANSFER_MIN_TESTED,
) -> dict:
    """Pack with fixed feature scaling and an explicit city_map (may include new ids)."""
    sub_panel = panel[panel["city_id"].isin(cities)].copy()
    pmap = {name: i for i, name in enumerate(pathogens)}
    subs, xs = [], []
    for target in pathogens:
        mask = mask_own_min(
            sub_panel, target, climate, TRAIN_YEARS, min_tested=min_tested
        )
        sub = sub_panel.loc[mask].copy()
        if sub.empty:
            continue
        sub["target"] = target
        xs.append(feat(sub, climate, target))
        subs.append(sub.reset_index(drop=True))
    if not subs:
        raise ValueError(f"Empty pack_with_stats for cities={cities}")
    train = pd.concat(subs, ignore_index=True)
    x = np.vstack(xs)
    x = np.where(np.isfinite(x), x, median)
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
        "n_cities": len(city_map),
        "n_pathogens": len(pathogens),
        "n_features": x.shape[1],
        "pathogens": list(pathogens),
        "cities": list(cities),
    }


def freeze_module(module: nn.Module, frozen: bool = True) -> None:
    for p in module.parameters():
        p.requires_grad = not frozen


def unfreeze_all(model: nn.Module) -> None:
    freeze_module(model, frozen=False)


def freeze_all_but_city_and_head(model: nn.Module) -> None:
    freeze_module(model, frozen=True)
    if isinstance(model, FullShare):
        model.encoder.city.weight.requires_grad = True
        for p in model.head.parameters():
            p.requires_grad = True
    elif isinstance(model, HyperNetShare):
        model.encoder.city.weight.requires_grad = True
        for p in model.hyper.parameters():
            p.requires_grad = True


def mean_city_init(model: FullShare | HyperNetShare) -> torch.Tensor:
    with torch.no_grad():
        return model.encoder.city.weight.mean(dim=0).clone()


def geo_city_init(
    model: FullShare | HyperNetShare, target_city: str, city_map5: dict
) -> torch.Tensor:
    src = GEO_SOURCE.get(target_city)
    if src is None or src not in city_map5:
        return mean_city_init(model)
    idx = city_map5[src]
    with torch.no_grad():
        return model.encoder.city.weight[idx].clone()


def expand_city_embedding(
    model: FullShare | HyperNetShare,
    *,
    init_row: torch.Tensor | None = None,
) -> None:
    old = model.encoder.city
    n_old, dim = old.num_embeddings, old.embedding_dim
    new = nn.Embedding(n_old + 1, dim)
    with torch.no_grad():
        new.weight[:n_old].copy_(old.weight.data)
        if init_row is not None:
            new.weight[n_old].copy_(init_row.to(new.weight.dtype))
    model.encoder.city = new


def clone_model(model: nn.Module) -> nn.Module:
    return copy.deepcopy(model)


def pretrain_fullshare(data: dict, epochs: int = 40) -> FullShare:
    torch.manual_seed(SEED)
    model = FullShare(data["n_features"], data["n_cities"], data["n_pathogens"])
    return train_standard(model, data, epochs=epochs, lr=1e-3)


def pretrain_hypernet(data: dict, epochs: int = 40) -> HyperNetShare:
    torch.manual_seed(SEED)
    model = HyperNetShare(data["n_features"], data["n_cities"], data["n_pathogens"])
    return train_standard(model, data, epochs=epochs, lr=1e-3)


def stage_a_freeze_city(data: dict, epochs: int = 20) -> FullShare:
    """Stage A: freeze city emb; learn pathogen/trunk/head on CORE5."""
    torch.manual_seed(SEED)
    model = FullShare(data["n_features"], data["n_cities"], data["n_pathogens"])
    freeze_module(model.encoder.city, frozen=True)
    train_standard(model, data, epochs=epochs, lr=1e-3)
    return model


def adapt_m1_freeze(model: FullShare, data_adapt: dict, epochs: int = 20) -> FullShare:
    freeze_all_but_city_and_head(model)
    train_standard(model, data_adapt, epochs=epochs, lr=1e-3)
    unfreeze_all(model)
    return model


def adapt_m2_finetune(model: FullShare, data_adapt: dict, epochs: int = 20) -> FullShare:
    unfreeze_all(model)
    train_standard(model, data_adapt, epochs=epochs, lr=5e-4)
    return model


def adapt_m3_stage_b(model: FullShare, data_adapt: dict, epochs: int = 20) -> FullShare:
    unfreeze_all(model)
    train_standard(model, data_adapt, epochs=epochs, lr=5e-4)
    return model


def adapt_m5_city_probe(
    model: HyperNetShare, data_adapt: dict, epochs: int = 20
) -> HyperNetShare:
    freeze_all_but_city_and_head(model)
    train_standard(model, data_adapt, epochs=epochs, lr=1e-3)
    unfreeze_all(model)
    return model


def eval_target_mae_min(
    model: nn.Module,
    data: dict,
    panel: pd.DataFrame,
    climate: list[str],
    target: str,
    *,
    cities: list[str] | None = None,
    min_tested: int = CITY_TRANSFER_MIN_TESTED,
) -> dict:
    frame = panel.loc[
        mask_own_min(panel, target, climate, TEST_YEARS, min_tested=min_tested)
    ].copy()
    if cities is not None:
        frame = frame[frame["city_id"].isin(cities)]
    if frame.empty or target not in data["pmap"]:
        return {"n": 0, "mae": float("nan"), "rmse": float("nan")}
    pred = predict(model, data, frame, climate, target)
    from multitask_rate.data import rate_col

    obs = frame[rate_col(target)].to_numpy(float)
    n = frame[f"N_{target}"].to_numpy(float)
    return score(obs, pred, n)
