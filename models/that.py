"""
THAT baseline: Two-stream convolution augmented Transformer for human activity recognition
(B. Li, W. Cui, W. Wang, L. Zhang, Z. Chen, M. Wu, AAAI 2021; official code: github.com/windofshadow/THAT,
HARTrans in Model.py / TransCNN.py / transformer_encoder.py). The official repo has no license, so this is a
re-implementation that follows that code (same blocks, same hard-coded sizes), not a copy.

Input (B, C, T) with C = streams x subcarriers (stream-major, as the loaders give it), turned into (B, T, C):
  temporal stream : mean over `sample` consecutive time steps (T -> T / sample), Gaussian range encoding
                    (K learnable Gaussians over the positions, softmax-weighted learnable embeddings, added),
                    `h_layers` pre-LN encoder layers whose FFN is a multi-scale CNN (Conv1d k = 1, 3, 5,
                    BatchNorm, dropout 0.1, ReLU, averaged), final LayerNorm  -> (B, T / sample, C)
  channel stream  : sum over the streams (antennas in the original) -> (B, subcarriers, T): one token per
                    subcarrier holding its whole time series (full resolution), `v_layers` standard pre-LN
                    encoder layers (FFN x4, ReLU), no position encoding  -> (B, subcarriers, T)
  heads           : temporal Conv1d(C -> 128, k = 10 and 40), channel Conv1d(T -> 16, k = 2 and 4), ReLU,
                    global max pool, concat (288), dropout 0.5, ReLU, Linear(288 -> classes)
Differences from the official code: logits are returned (it returns LogSoftmax + NLLLoss = the same
CrossEntropy), no hard-coded CUDA / sizes, and per-dataset sizes below (original: 2000 x 90, sample 4,
temporal d 90 / 9 heads, channel d 2000 / 200 heads, i.e. 10 dims per head; kept at ~10 dims per head here):

  dataset    streams x sub   T     sample  temporal: d / heads   channel: tokens x d / heads
  ut_har     3 x 30          250   1       90 / 9                30 x 250 / 25
  sshar_esp  3 x 56          1000  4       168 / 14              56 x 1000 / 100
  xrf55      9 x 30          1000  4       270 / 27              30 x 1000 / 100   (9 streams = 3 RX x 3 antennas)
"""

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseModel

THAT_CFG = {
    #            streams, sub, sample, temporal heads, channel heads
    "ut_har":    dict(n_streams=3, n_sub=30, sample=1, h_heads=9, v_heads=25),
    "sshar_esp": dict(n_streams=3, n_sub=56, sample=4, h_heads=14, v_heads=100),
    "xrf55":     dict(n_streams=9, n_sub=30, sample=4, h_heads=27, v_heads=100),
}


class LayerNorm(nn.Module):
    """LayerNorm of the official code: unbiased std, eps added to the std."""

    def __init__(self, features, eps=1e-6):
        super().__init__()
        self.a_2 = nn.Parameter(torch.ones(features))
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2


class SublayerConnection(nn.Module):
    """Pre-LN residual: x + dropout(sublayer(norm(x)))."""

    def __init__(self, size, dropout):
        super().__init__()
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))


class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        super().__init__()
        assert d_model % h == 0, f"d_model {d_model} not divisible by {h} heads"
        self.d_k, self.h = d_model // h, h
        self.linears = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(4)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B = x.size(0)
        q, k, v = [lin(x).view(B, -1, self.h, self.d_k).transpose(1, 2) for lin in self.linears[:3]]
        att = self.dropout(F.softmax(q @ k.transpose(-2, -1) / math.sqrt(self.d_k), dim=-1))
        out = (att @ v).transpose(1, 2).contiguous().view(B, -1, self.h * self.d_k)
        return self.linears[3](out)


class HAR_CNN(nn.Module):
    """FFN of the temporal stream: Conv1d per kernel size (same length), BN, dropout, ReLU, mean of the branches
    (the official code divides the sum by 3 = number of kernels)."""

    def __init__(self, d_model, d_ff, filters=(1, 3, 5), dropout=0.1):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv1d(d_model, d_ff, k, padding=(k - 1) // 2) for k in filters])
        self.bn = nn.BatchNorm1d(d_ff)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):                                       # (B, L, d)
        x = x.transpose(1, 2)
        outs = [F.relu(self.dropout(self.bn(conv(x)))) for conv in self.convs]
        return (sum(outs) / len(outs)).transpose(1, 2)


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.w_1, self.w_2 = nn.Linear(d_model, d_ff), nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


class EncoderLayer(nn.Module):
    def __init__(self, size, self_attn, feed_forward, dropout=0.1):
        super().__init__()
        self.self_attn, self.feed_forward = self_attn, feed_forward
        self.sublayer = nn.ModuleList([SublayerConnection(size, dropout) for _ in range(2)])

    def forward(self, x):
        x = self.sublayer[0](x, self.self_attn)
        return self.sublayer[1](x, self.feed_forward)


class Encoder(nn.Module):
    def __init__(self, layer, n):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(n)])
        self.norm = LayerNorm(layer.sublayer[0].norm.a_2.numel())

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class GaussianPosition(nn.Module):
    """Gaussian range encoding: K Gaussians (learnable mean mu_k, initialised evenly over the positions, and
    learnable variance sigma_k, initialised to 50); position p gets softmax_k(log N(p; mu_k, sigma_k)) as weights
    of K learnable embeddings, added to the input."""

    def __init__(self, d_model, total_size, K=10):
        super().__init__()
        self.embedding = nn.Parameter(torch.zeros(K, d_model))
        nn.init.xavier_uniform_(self.embedding, gain=1)
        self.register_buffer("positions", torch.arange(total_size, dtype=torch.float).unsqueeze(1).repeat(1, K),
                             persistent=False)
        self.mu = nn.Parameter(torch.arange(K, dtype=torch.float).unsqueeze(0) * (total_size / K))
        self.sigma = nn.Parameter(torch.full((1, K), 50.0))

    def forward(self, x):
        a = self.positions - self.mu
        log_p = -a * a / (2 * self.sigma) - torch.log(self.sigma) / 2
        return x + F.softmax(log_p, dim=1) @ self.embedding


class THAT(BaseModel):
    def __init__(self, input_shape, num_classes, dataset=None, h_layers=5, v_layers=1, K=10, **kwargs):
        super().__init__(input_shape=input_shape, num_classes=num_classes)
        if dataset not in THAT_CFG:
            raise ValueError(f"THAT: no configuration for dataset {dataset!r} (known: {list(THAT_CFG)})")
        cfg = THAT_CFG[dataset]
        C, T = input_shape
        self.n_streams, self.n_sub, self.sample = cfg["n_streams"], cfg["n_sub"], cfg["sample"]
        if C != self.n_streams * self.n_sub or T % self.sample:
            raise ValueError(f"THAT: input {input_shape} does not match {dataset} "
                             f"({self.n_streams} x {self.n_sub} channels, T divisible by {self.sample})")
        L = T // self.sample
        self.pos_encoding = GaussianPosition(C, L, K)
        self.transformer = Encoder(EncoderLayer(C, MultiHeadedAttention(cfg["h_heads"], C), HAR_CNN(C, C)), h_layers)
        self.v_transformer = Encoder(
            EncoderLayer(T, MultiHeadedAttention(cfg["v_heads"], T), PositionwiseFeedForward(T, 4 * T)), v_layers)
        self.encoders = nn.ModuleList([nn.Conv1d(C, 128, k) for k in (10, 40)])
        self.encoders_v = nn.ModuleList([nn.Conv1d(T, 16, k) for k in (2, 4)])
        self.dropout = nn.Dropout(0.5)
        self.dense = nn.Linear(128 * 2 + 16 * 2, num_classes)

    @staticmethod
    def _heads(x, convs, dropout):                             # x: (B, L, d) -> conv over L, global max pool
        feats = [F.relu(conv(x.transpose(1, 2))).amax(dim=-1) for conv in convs]
        return F.relu(dropout(torch.cat(feats, dim=1)))

    def forward(self, x):                                       # (B, C, T)
        B, C, T = x.shape
        data = x.transpose(1, 2)                                # (B, T, C)
        h = data.reshape(B, T // self.sample, self.sample, C).mean(dim=2)
        h = self.transformer(self.pos_encoding(h))              # (B, T / sample, C)
        v = data.reshape(B, T, self.n_streams, self.n_sub).sum(dim=2).transpose(1, 2)   # (B, sub, T)
        v = self.v_transformer(v)
        re = torch.cat([self._heads(h, self.encoders, self.dropout), self._heads(v, self.encoders_v, self.dropout)], 1)
        return self.dense(re)
