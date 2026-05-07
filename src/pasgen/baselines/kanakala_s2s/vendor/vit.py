"""Vendorized from devalab/Spectra2Structure models/vit.py (minimal subset)."""

from __future__ import annotations

import torch
import torch.nn as nn

from .transformer import MultiHeadAttention


class Transpose(nn.Module):
    def __init__(self, d0: int, d1: int) -> None:
        super().__init__()
        self.d0 = d0
        self.d1 = d1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.transpose(self.d0, self.d1)


class ViTransformerEncoderLayer(nn.Module):
    def __init__(self, h_dim: int, num_heads: int, d_ff: int = 2048, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(h_dim)
        self.mha = MultiHeadAttention(h_dim, num_heads)
        self.norm2 = nn.LayerNorm(h_dim)
        self.ffn = nn.Sequential(
            nn.Linear(h_dim, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, h_dim),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x_ = self.norm1(x)
        x = self.mha(x_, x_, x_, mask=mask) + x
        x_ = self.norm2(x)
        x = self.ffn(x_) + x
        return x


class ViTransformerEncoder(nn.Module):
    def __init__(
        self,
        num_layers: int,
        h_dim: int,
        num_heads: int,
        d_ff: int = 2048,
        max_time_steps: int | None = None,
        use_clf_token: bool = False,
        dropout: float = 0.0,
        dropout_emb: float = 0.0,
    ) -> None:
        super().__init__()
        if max_time_steps is None:
            raise ValueError("max_time_steps must be provided.")
        self.layers = nn.ModuleList(
            [ViTransformerEncoderLayer(h_dim, num_heads, d_ff=d_ff, dropout=dropout) for _ in range(num_layers)]
        )
        self.pos_emb = nn.Embedding(max_time_steps, h_dim)
        self.use_clf_token = use_clf_token
        if self.use_clf_token:
            self.clf_token = nn.Parameter(torch.randn(1, h_dim))
        self.dropout_emb = nn.Dropout(dropout_emb)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.use_clf_token:
            clf_token = self.clf_token.unsqueeze(0).repeat(x.shape[0], 1, 1)
            x = torch.cat([clf_token, x], 1)
            if mask is not None:
                raise ValueError("clf_token with mask is not supported")
        embs = self.pos_emb.weight[: x.shape[1]]
        x = x + embs
        x = self.dropout_emb(x)
        for layer in self.layers:
            x = layer(x, mask=mask)
        return x


class ViT(nn.Module):
    def __init__(
        self,
        patch_size: int,
        num_layers: int,
        h_dim: int,
        num_heads: int,
        output_size: int,
        d_ff: int = 2048,
        max_time_steps: int | None = None,
        use_clf_token: bool = True,
        dropout: float = 0.0,
        dropout_emb: float = 0.0,
    ) -> None:
        super().__init__()
        self.proc = nn.Sequential(
            nn.Unfold((1, patch_size), stride=(1, patch_size)),
            Transpose(1, 2),
            nn.Linear(patch_size, h_dim),
        )
        self.enc = ViTransformerEncoder(
            num_layers,
            h_dim,
            num_heads,
            d_ff=d_ff,
            max_time_steps=max_time_steps,
            use_clf_token=use_clf_token,
            dropout=dropout,
            dropout_emb=dropout_emb,
        )
        self.mlp = nn.Linear(h_dim, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proc(x)
        x = self.enc(x)
        x = x[:, 0] if self.enc.use_clf_token else x.mean(1)
        x = self.mlp(x)
        return x
