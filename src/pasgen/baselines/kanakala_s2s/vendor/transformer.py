"""Vendorized from devalab/Spectra2Structure models/transformer.py (minimal subset)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Scaled dot-product attention."""
    batch = q.shape[0]
    scale = math.sqrt(k.shape[2])
    att = torch.bmm(q, k.transpose(1, 2)) / scale
    if mask is not None:
        mask = mask.unsqueeze(0).repeat(batch, 1, 1)
        att = torch.where(mask > 0.0, att, -math.inf * torch.ones_like(att))
    att = F.softmax(att, 2)
    out = torch.bmm(att, v)
    return out


class Head(nn.Module):
    """Single attention head."""

    def __init__(self, h_dim: int, head_out_dim: int) -> None:
        super().__init__()
        self.q_lin = nn.Linear(h_dim, head_out_dim, bias=False)
        self.k_lin = nn.Linear(h_dim, head_out_dim, bias=False)
        self.v_lin = nn.Linear(h_dim, head_out_dim, bias=False)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if k is None:
            k = q
        if v is None:
            v = k
        q = self.q_lin(q)
        k = self.k_lin(k)
        v = self.v_lin(v)
        x = attention(q, k, v, mask=mask)
        return x


class MultiHeadAttention(nn.Module):
    """Standard multi-head attention."""

    def __init__(self, h_dim: int, num_heads: int) -> None:
        super().__init__()
        self.h_dim = h_dim
        self.num_heads = num_heads
        if h_dim % num_heads != 0:
            raise ValueError(f"h_dim ({h_dim}) must be divisible by num_heads ({num_heads}).")
        self.heads = nn.ModuleList([Head(h_dim, h_dim // num_heads) for _ in range(num_heads)])
        self.linear = nn.Linear((h_dim // num_heads) * num_heads, h_dim)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = [head(q, k, v, mask=mask) for head in self.heads]
        x = torch.cat(x, -1)
        x = self.linear(x)
        return x
