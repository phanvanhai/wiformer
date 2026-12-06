"""
ViT baseline, ported from SenseFi (WiFi-CSI-Sensing-Benchmark, UT_HAR_model.py: PatchEmbedding,
MultiHeadAttention, ResidualAdd, FeedForwardBlock, TransformerEncoderBlock, ClassificationHead, UT_HAR_ViT;
MIT License, Copyright (c) 2022 Xinyan Chen). The blocks are kept as in SenseFi, including:
  - embedding size = patch area (Conv2d patch projection), learnable class token + positional embedding,
  - attention: softmax(QK^T) / sqrt(emb_size) (scaling after the softmax, as in SenseFi),
  - pre-LN encoder blocks, 1 block, 5 heads, FFN x4, no dropout, mean pooling over all tokens.

The CSI matrix is the "image" (time x channels), one input channel:
  ut_har    : (90, 250)  -> (1, 250, 90),  patch 50 time x 18 channels (SenseFi UT_HAR_ViT): 5 x 5 = 25 patches,
              emb 900
  sshar_esp : (168, 1000) -> (1, 1000, 168), patch 50 time x 14 channels (14 divides the 56 subcarriers of an RX,
              so no patch mixes two receivers): 20 x 12 = 240 patches, emb 700
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange, Reduce

from .base import BaseModel

# dataset -> (patch along time, patch along channels)
VIT_PATCH = {
    "ut_har": (50, 18),
    "sshar_esp": (50, 14),
}


class PatchEmbedding(nn.Module):
    def __init__(self, in_channels=1, patch_size_w=50, patch_size_h=18, emb_size=50 * 18, img_size=250 * 90):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Conv2d(in_channels, emb_size, kernel_size=(patch_size_w, patch_size_h),
                      stride=(patch_size_w, patch_size_h)),
            Rearrange("b e (h) (w) -> b (h w) e"),
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, emb_size))
        self.position = nn.Parameter(torch.randn(int(img_size / emb_size) + 1, emb_size))

    def forward(self, x):
        b = x.shape[0]
        x = self.projection(x)
        cls_tokens = repeat(self.cls_token, "() n e -> b n e", b=b)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.position
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_size=900, num_heads=5, dropout=0.0):
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.qkv = nn.Linear(emb_size, emb_size * 3)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x, mask=None):
        qkv = rearrange(self.qkv(x), "b n (h d qkv) -> (qkv) b h n d", h=self.num_heads, qkv=3)
        queries, keys, values = qkv[0], qkv[1], qkv[2]
        energy = torch.einsum("bhqd, bhkd -> bhqk", queries, keys)
        if mask is not None:
            energy = energy.masked_fill(~mask, torch.finfo(torch.float32).min)
        scaling = self.emb_size ** (1 / 2)
        att = F.softmax(energy, dim=-1) / scaling                # as in SenseFi (scaled after the softmax)
        att = self.att_drop(att)
        out = torch.einsum("bhal, bhlv -> bhav", att, values)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.projection(out)


class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(x, **kwargs) + x


class FeedForwardBlock(nn.Sequential):
    def __init__(self, emb_size, expansion=4, drop_p=0.0):
        super().__init__(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )


class TransformerEncoderBlock(nn.Sequential):
    def __init__(self, emb_size=900, drop_p=0.0, forward_expansion=4, forward_drop_p=0.0, **kwargs):
        super().__init__(
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                MultiHeadAttention(emb_size, **kwargs),
                nn.Dropout(drop_p),
            )),
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                FeedForwardBlock(emb_size, expansion=forward_expansion, drop_p=forward_drop_p),
                nn.Dropout(drop_p),
            )),
        )


class TransformerEncoder(nn.Sequential):
    def __init__(self, depth=1, **kwargs):
        super().__init__(*[TransformerEncoderBlock(**kwargs) for _ in range(depth)])


class ClassificationHead(nn.Sequential):
    def __init__(self, emb_size=900, n_classes=7):
        super().__init__(
            Reduce("b n e -> b e", reduction="mean"),
            nn.LayerNorm(emb_size),
            nn.Linear(emb_size, n_classes),
        )


class ViT(BaseModel):
    """SenseFi ViT on a (channels, time) input; the patch size is set per dataset (VIT_PATCH)."""

    def __init__(self, input_shape, num_classes, dataset=None, depth=1, num_heads=5, **kwargs):
        super().__init__(input_shape=input_shape, num_classes=num_classes)
        if len(input_shape) != 2:
            raise ValueError(f"ViT expects a 2d input (channels, time), got {input_shape}")
        n_ch, n_t = input_shape
        if dataset not in VIT_PATCH:
            raise ValueError(f"ViT: no patch size for dataset {dataset!r} (known: {list(VIT_PATCH)})")
        pw, ph = VIT_PATCH[dataset]
        if n_t % pw or n_ch % ph:
            raise ValueError(f"ViT: input {input_shape} not divisible by the patch (time {pw}, channels {ph})")
        emb = pw * ph
        self.net = nn.Sequential(
            PatchEmbedding(1, pw, ph, emb, n_t * n_ch),
            TransformerEncoder(depth, emb_size=emb, num_heads=num_heads),
            ClassificationHead(emb, num_classes),
        )

    def forward(self, x):
        # (B, channels, time) -> (B, 1, time, channels), the SenseFi "image" layout
        return self.net(x.transpose(1, 2).unsqueeze(1))
