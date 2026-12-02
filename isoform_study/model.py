"""Shared event scores and capacity-matched sequence/order-free alternatives."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


MODELS = ("additive", "unordered", "gru", "gru_no_tissue")


class IsoformModel(nn.Module):
    """Score candidates from reference geometry and a known tissue label."""

    def __init__(self, variant: str, n_tissues: int, width: int = 32):
        super().__init__()
        if variant not in MODELS:
            raise ValueError(f"Unknown model {variant}")
        self.variant = variant
        self.project = nn.Sequential(nn.Linear(4, width), nn.SiLU())
        self.kind = nn.Embedding(3, width)
        self.tissue = nn.Embedding(1 if variant == "gru_no_tissue" else n_tissues, width)
        self.film = nn.Linear(width, 2 * width)
        self.local = nn.Linear(width, 3)
        if variant.startswith("gru"):
            self.encoder = nn.GRU(width, width, batch_first=True)
        if variant == "unordered":
            self.event_mlp = nn.Sequential(nn.Linear(width, width * 3), nn.SiLU())
            self.path_mlp = nn.Sequential(nn.Linear(width * 3 + 1, width), nn.SiLU())
        if variant != "additive":
            self.readout = nn.Linear(width, 1, bias=False)

    def forward(self, features, types, lengths, tissue, group, candidate, n_groups, max_candidates):
        # Features and types are padded to [candidate, event]. Group maps candidates
        # to a gene×tissue, shared by all donors with that tissue.
        if self.variant == "gru_no_tissue":
            tissue = torch.zeros_like(tissue)
        base = self.project(features) + self.kind(types)
        scale, shift = self.film(self.tissue(tissue)).chunk(2, dim=-1)
        encoded = base * (1 + scale[group].tanh().unsqueeze(1)) + shift[group].unsqueeze(1)
        position = torch.arange(types.shape[1], device=types.device)
        mask = position.unsqueeze(0) < lengths.unsqueeze(1)
        local = self.local(encoded).gather(-1, types.unsqueeze(-1)).squeeze(-1)
        junctions = (types == 1) & mask
        terminals = (types != 1) & mask
        score = (local * terminals).sum(1) + (local * junctions).sum(1) / junctions.sum(1).clamp_min(1)

        if self.variant.startswith("gru"):
            packed = pack_padded_sequence(encoded, lengths.cpu(), batch_first=True, enforce_sorted=False)
            _, last = self.encoder(packed)
            score = score + self.readout(last[-1]).squeeze(-1)
        elif self.variant == "unordered":
            pooled = (self.event_mlp(encoded) * mask.unsqueeze(-1)).sum(1) / lengths.unsqueeze(-1)
            summary = torch.cat((pooled, lengths.to(pooled.dtype).log1p().unsqueeze(-1)), dim=1)
            score = score + self.readout(self.path_mlp(summary)).squeeze(-1)
        padded = score.new_full((n_groups, max_candidates), -torch.inf)
        padded[group, candidate] = score
        return padded.log_softmax(dim=1)[group, candidate]
