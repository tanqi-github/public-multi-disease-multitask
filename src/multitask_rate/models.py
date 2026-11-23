"""Shared neural architectures for multitask rate MAE."""

from __future__ import annotations

import torch
import torch.nn as nn


class SharedRateForecaster(nn.Module):
    """City + pathogen embeddings + MLP -> sigmoid positivity rate."""

    def __init__(self, n_features: int, n_cities: int, n_pathogens: int):
        super().__init__()
        self.city = nn.Embedding(n_cities, 16)
        self.pathogen = nn.Embedding(n_pathogens, 16)
        self.net = nn.Sequential(
            nn.Linear(n_features + 32, 128),
            nn.GELU(),
            nn.LayerNorm(128),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, x, city, pathogen):
        h = torch.cat([x, self.city(city), self.pathogen(pathogen)], dim=-1)
        return torch.sigmoid(self.net(h)).squeeze(-1)


class Encoder(nn.Module):
    """Trunk used by advanced sharing modes (same capacity as SharedRateForecaster)."""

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
        return self.trunk(torch.cat([x, self.city(city), self.pathogen(pathogen)], dim=-1))


class FullShare(nn.Module):
    def __init__(self, n_features: int, n_cities: int, n_pathogens: int):
        super().__init__()
        self.enc = Encoder(n_features, n_cities, n_pathogens)
        self.head = nn.Linear(64, 1)

    def forward(self, x, city, pathogen):
        return torch.sigmoid(self.head(self.enc(x, city, pathogen))).squeeze(-1)
