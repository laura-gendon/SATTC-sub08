#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Self-contained ATMS EEG encoder definition matching sub-08_final.pth.

Architecture mirrors the iTransformer + ShallowNet-style PatchEmbedding +
residual projection head used by ATM-S / SATTC (CVPR 2026) on THINGS-EEG2
(63 channels, 250 time points at 250 Hz -> 1024-d ViT-H-14 embedding space).

Checkpoint ``sub-08_final.pth`` specifications:
- ``num_subjects = 9`` (subject_embedding weight shape (9, 250))
- ``subject_wise_linear`` present for 9 subjects (unused when ``use_swl=False``)
- ``logit_scale`` parameter present (learned scalar ~4.0764)
- Strictly loads all 67 state_dict keys with zero missing/unexpected keys.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange
from torch import Tensor


class ATMSConfig:
    """Default ATMS iTransformer configuration for THINGS-EEG2."""

    def __init__(self, channels_num: int = 63, seq_len: int = 250) -> None:
        self.task_name = "classification"
        self.seq_len = seq_len
        self.pred_len = seq_len
        self.output_attention = False
        self.d_model = seq_len
        self.embed = "timeF"
        self.freq = "h"
        self.dropout = 0.25
        self.factor = 1
        self.n_heads = 4
        self.e_layers = 1
        self.d_ff = 256
        self.activation = "gelu"
        self.enc_in = channels_num


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (
            torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)
        ).exp()
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: Tensor) -> Tensor:
        return self.pe[:, : x.size(1)]


class TimeFeatureEmbedding(nn.Module):
    def __init__(self, d_model: int, embed_type: str = "timeF", freq: str = "h") -> None:
        super().__init__()
        freq_map = {"h": 4, "t": 5, "s": 6, "m": 1, "a": 1, "w": 2, "d": 3, "b": 3}
        self.embed = nn.Linear(freq_map[freq], d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.embed(x)


class SubjectEmbedding(nn.Module):
    def __init__(self, num_subjects: int, d_model: int) -> None:
        super().__init__()
        self.subject_embedding = nn.Embedding(num_subjects, d_model)
        self.shared_embedding = nn.Parameter(torch.randn(1, d_model))
        self.mask_embedding = nn.Parameter(torch.randn(1, d_model))

    def forward(self, subject_ids: Optional[Tensor]) -> Tensor:
        if (
            subject_ids is None
            or subject_ids[0] is None
            or torch.any(subject_ids >= self.subject_embedding.num_embeddings)
        ):
            batch_size = 1 if subject_ids is None else subject_ids.size(0)
            return self.shared_embedding.expand(batch_size, 1, -1)
        return self.subject_embedding(subject_ids).unsqueeze(1)


class DataEmbedding(nn.Module):
    def __init__(
        self,
        c_in: int,
        d_model: int,
        embed_type: str = "timeF",
        freq: str = "h",
        dropout: float = 0.1,
        num_subjects: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.value_embedding = nn.Linear(c_in, d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.temporal_embedding = TimeFeatureEmbedding(
            d_model=d_model, embed_type=embed_type, freq=freq
        )
        self.dropout = nn.Dropout(p=dropout)
        self.subject_embedding = (
            SubjectEmbedding(num_subjects, d_model) if num_subjects is not None else None
        )
        self.mask_token = nn.Parameter(torch.randn(1, d_model))

    def forward(
        self,
        x: Tensor,
        x_mark: Optional[Tensor],
        subject_ids: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        x = self.value_embedding(x)
        if x_mark is not None:
            x = x + self.temporal_embedding(x_mark) + self.position_embedding(x)
        if mask is not None:
            x = x * (~mask.bool()) + self.mask_token * mask.float()
        if self.subject_embedding is not None:
            subject_emb = self.subject_embedding(subject_ids)
            x = torch.cat([subject_emb, x], dim=1)
        return self.dropout(x)


class FullAttention(nn.Module):
    def __init__(
        self,
        mask_flag: bool = False,
        factor: int = 1,
        scale: Optional[float] = None,
        attention_dropout: float = 0.1,
        output_attention: bool = False,
    ) -> None:
        super().__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def forward(
        self,
        queries: Tensor,
        keys: Tensor,
        values: Tensor,
        attn_mask: Optional[Tensor] = None,
        tau=None,
        delta=None,
    ):
        _, _, _, E = queries.shape
        scale = self.scale or 1.0 / math.sqrt(E)
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        if self.mask_flag and attn_mask is not None:
            scores.masked_fill_(attn_mask, -np.inf)
        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)
        if self.output_attention:
            return V.contiguous(), A
        return V.contiguous(), None


class AttentionLayer(nn.Module):
    def __init__(
        self,
        attention: nn.Module,
        d_model: int,
        n_heads: int,
        d_keys: Optional[int] = None,
        d_values: Optional[int] = None,
    ) -> None:
        super().__init__()
        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)
        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(
        self,
        queries: Tensor,
        keys: Tensor,
        values: Tensor,
        attn_mask: Optional[Tensor] = None,
        tau=None,
        delta=None,
    ):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads
        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)
        out, attn = self.inner_attention(queries, keys, values, attn_mask, tau=tau, delta=delta)
        out = out.view(B, L, -1)
        return self.out_projection(out), attn


class EncoderLayer(nn.Module):
    def __init__(
        self,
        attention: nn.Module,
        d_model: int,
        d_ff: Optional[int] = None,
        dropout: float = 0.1,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x: Tensor, attn_mask: Optional[Tensor] = None, tau=None, delta=None):
        new_x, attn = self.attention(x, x, x, attn_mask=attn_mask, tau=tau, delta=delta)
        x = x + self.dropout(new_x)
        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y), attn


class Encoder(nn.Module):
    def __init__(self, attn_layers, norm_layer: Optional[nn.Module] = None) -> None:
        super().__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.norm = norm_layer

    def forward(self, x: Tensor, attn_mask: Optional[Tensor] = None, tau=None, delta=None):
        attns = []
        for attn_layer in self.attn_layers:
            x, attn = attn_layer(x, attn_mask=attn_mask, tau=tau, delta=delta)
            attns.append(attn)
        if self.norm is not None:
            x = self.norm(x)
        return x, attns


class iTransformer(nn.Module):
    def __init__(self, configs: ATMSConfig, num_subjects: int = 9) -> None:
        super().__init__()
        self.configs = configs
        self.enc_embedding = DataEmbedding(
            configs.seq_len,
            configs.d_model,
            configs.embed,
            configs.freq,
            configs.dropout,
            num_subjects=num_subjects,
        )
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            False,
                            configs.factor,
                            attention_dropout=configs.dropout,
                            output_attention=configs.output_attention,
                        ),
                        configs.d_model,
                        configs.n_heads,
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for _ in range(configs.e_layers)
            ],
            norm_layer=nn.LayerNorm(configs.d_model),
        )

    def forward(
        self,
        x_enc: Tensor,
        x_mark_enc: Optional[Tensor] = None,
        subject_ids: Optional[Tensor] = None,
    ) -> Tensor:
        enc_out = self.enc_embedding(x_enc, x_mark_enc, subject_ids)
        enc_out, _ = self.encoder(enc_out, attn_mask=None)
        return enc_out[:, : self.configs.enc_in, :]


class PatchEmbedding(nn.Module):
    def __init__(self, emb_size: int = 40, configs: Optional[ATMSConfig] = None) -> None:
        super().__init__()
        enc_in = 63 if configs is None else configs.enc_in
        self.tsconv = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), stride=(1, 1)),
            nn.AvgPool2d((1, 51), (1, 5)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Conv2d(40, 40, (enc_in, 1), stride=(1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Dropout(0.5),
        )
        self.projection = nn.Sequential(
            nn.Conv2d(40, emb_size, (1, 1), stride=(1, 1)),
            Rearrange("b e (h) (w) -> b (h w) e"),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x.unsqueeze(1)
        x = self.tsconv(x)
        return self.projection(x)


class ResidualAdd(nn.Module):
    def __init__(self, fn: nn.Module) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x: Tensor, **kwargs) -> Tensor:
        return x + self.fn(x, **kwargs)


class FlattenHead(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.contiguous().view(x.size(0), -1)


class Enc_eeg(nn.Sequential):
    def __init__(self, emb_size: int = 40, configs: Optional[ATMSConfig] = None) -> None:
        super().__init__(PatchEmbedding(emb_size, configs), FlattenHead())


class Proj_eeg(nn.Sequential):
    def __init__(
        self, embedding_dim: int = 1440, proj_dim: int = 1024, drop_proj: float = 0.5
    ) -> None:
        super().__init__(
            nn.Linear(embedding_dim, proj_dim),
            ResidualAdd(
                nn.Sequential(
                    nn.GELU(),
                    nn.Linear(proj_dim, proj_dim),
                    nn.Dropout(drop_proj),
                )
            ),
            nn.LayerNorm(proj_dim),
        )


class ATMS(nn.Module):
    """Self-contained ATMS model matching the SATTC sub-08_final.pth checkpoint."""

    def __init__(
        self,
        channels_num: int = 63,
        feature_dim: int = 1024,
        eeg_sample_points: int = 250,
        num_subjects: int = 9,
        use_swl: bool = False,
    ) -> None:
        super().__init__()
        self.use_swl = use_swl
        default_config = ATMSConfig(channels_num=channels_num, seq_len=eeg_sample_points)
        self.encoder = iTransformer(default_config, num_subjects=num_subjects)
        self.subject_wise_linear = nn.ModuleList(
            [nn.Linear(default_config.d_model, eeg_sample_points) for _ in range(num_subjects)]
        )
        self.enc_eeg = Enc_eeg(configs=default_config)
        if eeg_sample_points == 200:
            embedding_dim = 1040
        elif eeg_sample_points == 250:
            embedding_dim = 1440
        else:
            raise ValueError(f"Unsupported eeg_sample_points={eeg_sample_points}")
        self.proj_eeg = Proj_eeg(embedding_dim=embedding_dim, proj_dim=feature_dim)
        self.logit_scale = nn.Parameter(torch.ones([]) * float(np.log(1.0 / 0.07)))

    def forward(self, x: Tensor, subject_ids: Optional[Tensor] = None) -> Tensor:
        if x.ndim == 4:
            x = x.squeeze(1)
        x = self.encoder(x, None, subject_ids)
        if self.use_swl and subject_ids is not None:
            x = torch.stack(
                [self.subject_wise_linear[int(sid.item())](x[i]) for i, sid in enumerate(subject_ids)]
            )
        eeg_embedding = self.enc_eeg(x)
        return self.proj_eeg(eeg_embedding)


def load_atms_checkpoint(
    ckpt_path: Path | str,
    device: torch.device,
    *,
    num_subjects: int = 9,
    use_swl: bool = False,
) -> tuple[ATMS, dict]:
    """Instantiate ATMS and strictly load all 67 checkpoint keys."""
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Unexpected checkpoint object type: {type(ckpt)}")
    if "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt

    model = ATMS(
        channels_num=63,
        feature_dim=1024,
        eeg_sample_points=250,
        num_subjects=num_subjects,
        use_swl=use_swl,
    )
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    meta = {
        "n_keys": len(state_dict),
        "n_params": sum(p.numel() for p in model.parameters()),
        "logit_scale_raw": float(model.logit_scale.detach().cpu().item()),
        "logit_scale_exp": float(torch.clamp(model.logit_scale.detach(), max=math.log(100.0)).exp().cpu().item()),
        "num_subjects": num_subjects,
        "use_swl": use_swl,
    }
    return model, meta
