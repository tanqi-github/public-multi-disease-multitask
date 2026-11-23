"""Helpers for 6→HBoV/HCoV sequential transfer experiments."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from multitask_rate.data import SEED, TRAIN_YEARS, mask_own
from multitask_rate.pair_transfer import (
    RELATED,
    FullShare,
    HyperNetShare,
    feat,
    pack,
    train_standard,
)


def pack_with_stats(
    panel: pd.DataFrame,
    climate: list[str],
    pathogens: list[str],
    *,
    mean: np.ndarray,
    std: np.ndarray,
    median: np.ndarray,
    city_map: dict,
) -> dict:
    """Pack like pack(), but reuse another pack's feature scaling and city_map."""
    city_ids = sorted(city_map, key=lambda c: city_map[c])
    pmap = {name: i for i, name in enumerate(pathogens)}
    subs, xs = [], []
    for target in pathogens:
        mask = mask_own(panel, target, climate, TRAIN_YEARS)
        sub = panel.loc[mask].copy()
        if sub.empty:
            continue
        sub["target"] = target
        xs.append(feat(sub, climate, target))
        subs.append(sub.reset_index(drop=True))
    if not subs:
        raise ValueError(f"Empty pack_with_stats for {pathogens}")
    train = pd.concat(subs, ignore_index=True)
    x = np.vstack(xs)
    x = np.where(np.isfinite(x), x, median)
    x = ((x - mean) / std).astype("float32")
    from multitask_rate.data import rate_col

    y = np.array(
        [getattr(row, rate_col(row.target)) for row in train.itertuples(index=False)],
        dtype="float32",
    )
    city = train["city_id"].map(city_map).fillna(0).to_numpy("int64")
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


def freeze_module(module: nn.Module, frozen: bool = True) -> None:
    for p in module.parameters():
        p.requires_grad = not frozen


def freeze_all_but_pathogen_emb(model: nn.Module) -> None:
    freeze_module(model, frozen=True)
    if isinstance(model, (FullShare, HyperNetShare)):
        model.encoder.pathogen.weight.requires_grad = True


def freeze_all_but_pathogen_and_head(model: nn.Module) -> None:
    """Linear-probe style: new task adapts emb (+ shared head for FullShare)."""
    freeze_module(model, frozen=True)
    if isinstance(model, FullShare):
        model.encoder.pathogen.weight.requires_grad = True
        for p in model.head.parameters():
            p.requires_grad = True
    elif isinstance(model, HyperNetShare):
        model.encoder.pathogen.weight.requires_grad = True
        for p in model.hyper.parameters():
            p.requires_grad = True


def unfreeze_all(model: nn.Module) -> None:
    freeze_module(model, frozen=False)


def mean_init_vector(model: FullShare | HyperNetShare) -> torch.Tensor:
    """Mean of all current pathogen embeddings (stable default for a new slot)."""
    with torch.no_grad():
        return model.encoder.pathogen.weight.mean(dim=0).clone()


def related_init_vector(model: FullShare | HyperNetShare, target: str, pmap6: dict) -> torch.Tensor:
    """Mean of RELATED source embeddings that exist in the 6-pathogen map."""
    sources = [s for s in RELATED.get(target, []) if s in pmap6]
    if not sources:
        sources = list(pmap6.keys())[:3]
    idxs = [pmap6[s] for s in sources]
    with torch.no_grad():
        return model.encoder.pathogen.weight[idxs].mean(dim=0).clone()


def expand_pathogen_embedding(
    model: FullShare | HyperNetShare,
    *,
    init_row: torch.Tensor | None = None,
) -> None:
    """In-place: grow pathogen Embedding by 1 row (copy old rows)."""
    old = model.encoder.pathogen
    n_old, dim = old.num_embeddings, old.embedding_dim
    new = nn.Embedding(n_old + 1, dim)
    with torch.no_grad():
        new.weight[:n_old].copy_(old.weight.data)
        if init_row is not None:
            new.weight[n_old].copy_(init_row.to(new.weight.dtype))
    model.encoder.pathogen = new


def clone_model(model: nn.Module) -> nn.Module:
    return copy.deepcopy(model)


def pretrain_fullshare(data6: dict, epochs: int = 40) -> FullShare:
    torch.manual_seed(SEED)
    model = FullShare(data6["n_features"], data6["n_cities"], data6["n_pathogens"])
    return train_standard(model, data6, epochs=epochs, lr=1e-3)


def pretrain_hypernet(data6: dict, epochs: int = 40) -> HyperNetShare:
    torch.manual_seed(SEED)
    model = HyperNetShare(data6["n_features"], data6["n_cities"], data6["n_pathogens"])
    return train_standard(model, data6, epochs=epochs, lr=1e-3)


def stage_a_fullshare(data6: dict, epochs: int = 20) -> FullShare:
    """Original Staged Stage A on core-6 only."""
    torch.manual_seed(SEED)
    model = FullShare(data6["n_features"], data6["n_cities"], data6["n_pathogens"])
    freeze_module(model.encoder.pathogen, frozen=True)
    train_standard(model, data6, epochs=epochs, lr=1e-3)
    return model


def adapt_m1_freeze(
    model: FullShare,
    data_adapt: dict,
    epochs: int = 20,
) -> FullShare:
    freeze_all_but_pathogen_and_head(model)
    train_standard(model, data_adapt, epochs=epochs, lr=1e-3)
    unfreeze_all(model)
    return model


def adapt_m2_finetune(
    model: FullShare,
    data_adapt: dict,
    epochs: int = 20,
) -> FullShare:
    unfreeze_all(model)
    train_standard(model, data_adapt, epochs=epochs, lr=5e-4)
    return model


def adapt_m3_stage_b(
    model: FullShare,
    data_adapt: dict,
    epochs: int = 20,
) -> FullShare:
    unfreeze_all(model)
    train_standard(model, data_adapt, epochs=epochs, lr=5e-4)
    return model


def adapt_m5_hyper_emb(
    model: HyperNetShare,
    data_adapt: dict,
    epochs: int = 20,
) -> HyperNetShare:
    """Train pathogen emb + hyper head; freeze city/trunk (soft-head probe)."""
    freeze_all_but_pathogen_and_head(model)
    train_standard(model, data_adapt, epochs=epochs, lr=1e-3)
    unfreeze_all(model)
    return model
