"""
WiFormer v5 - an action is a sequence of short moments.

Idea
----
The CSI is cut into short overlapping moments (windows, ~0.3 s). Inside one moment:
  - shape of the motion : seen differently by every channel (rx, subcarrier)
                          -> look at every channel, then aggregate selectively (attention)
  - speed of the motion : the same for every channel (Doppler of the body)
                          -> average the spectrum over all channels (Hann window, STFT style)
Across moments: read the moments in order (signed relative bias).
The shape branch is far larger than the speed branch, so during training it is dropped
for a whole sample with probability `mod_drop` (modality dropout): the temporal block must
also learn to read the speed branch.

Self-contained: every layer (Conv, Block 2, Block 3) is defined in this file.

Input (from datasets.py)
------------------------
2d : (B, N_rx * N_ant * N_sub, T) ; 3d : (B, N_rx * N_ant, N_sub, T) ; 4d : (B, N_rx, N_ant, N_sub, T)
Channel order is (rx, antenna, sub) row-major; antenna[0] of each RX is kept.

Pipeline (R = rx, S = subcarriers, K = n_win, W = window, D = d_model)
--------
preprocess : norm="sub"  -> x - mean_t per (rx, sub), / std per (sample, rx)
             norm="none" -> input as given by the loader              (B, R, S, T)
windows    : W = 2^round(log2(window_sec * fs)), stride W // 2       (B, R, S, K, W)
shape      : Block 1  token = Linear(D, D)(Conv1d x3 -> pool flat4 -> Linear)   per (rx, sub, window)
             Block 2  Rx x Sub attention per window, relative bias, CLS -> h_k  (B, K, D)
speed      : per-window mean removed -> Hann (scaled to mean 1) -> log1p|rfft| without DC (W//2 bins),
             mean over (rx, sub) -> Linear -> a_k                     (B, K, D)
fusion     : linear (default): z_k = Linear(2D, D)([h_k || a_k])
             gate           : h'_k = LN(h_k), a'_k = LN(a_k) (no affine),
                              g_k = sigmoid(w . [h'_k || a'_k] + b)  (one scalar per moment),
                              z_k = g_k h'_k + (1 - g_k) a'_k
             training: h = 0 for a sample w.p. mod_drop (both fusions)
Block 3    : temporal Transformer, signed relative bias b[i - j], CLS
classifier : LayerNorm -> Dropout -> Linear                           (B, C);  loss = CE

Main design = ablation "full" with fusion="linear" (5-fold cross-user: linear 92.90 vs gate 90.25,
6-action accuracy; the gate collapses onto the speed branch, mean g = 0.07).

Ablations (everything else as full):
  wo_shape   : speed branch only, z_k = Linear(D, D)(a_k) -> Block 3
  wo_speed   : shape branch only, z_k = Linear(D, D)(h_k) -> Block 3 (no mod_drop)
  shape_mean : Block 2 replaced by the mean of the R*S tokens of the window
  wo_order   : Block 3 replaced by the mean over the moments
  fusion="gate"   : scalar gate per moment instead of the linear fusion
  k3_bias="sym"   : symmetric Block 3 bias b[|i - j|] (no before / after)
  mod_drop=0, stride=W (no overlap), window=T (one moment): through the CLI
  k2_bias="none"  : Block 2 without positional bias (plain attention over the set of channels)
  speed_level     : per-channel level of each moment added to the speed branch (UT_HAR nonorm)
  k2_abs="sub"    : learned absolute subcarrier embedding E[s] added to the Block 2 tokens
                    (shared by RX and moments; per-channel level fingerprint)
  ant_merge       : the view is the RX, not the antenna. All antennas are kept; the Conv tokens of
                    the n_ant antennas of the same (rx, sub) are merged by Linear(n_ant*D, D) before
                    Block 2, so Block 2 attends over R*S tokens (UT_HAR: 1 RX x 30 subcarriers).
                    Speed branch: spectrum averaged over all R*n_ant*S channels. Norm: mean per
                    (rx, ant, sub), one std per (sample, rx). No effect on data with one antenna.
  (spec_win="rect" = no window before the FFT; kept as an option only).
"""

import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseModel

# Channel layout per dataset (antenna[0] of each RX is kept; UT_HAR: the 3 antennas of its single
# receiver are treated as 3 views)
DATASET_CFG = {
    "sshar_esp": {"n_rx": 3, "n_ant": 1, "n_sub": 56},
    "sshar_asus": {"n_rx": 3, "n_ant": 4, "n_sub": 56},
    "xrf55": {"n_rx": 3, "n_ant": 3, "n_sub": 30},
    "ut_har": {"n_rx": 3, "n_ant": 1, "n_sub": 30},
}
# ant_merge=True: the real layout (antennas of one RX = one view). UT_HAR: 1 receiver x 3 antennas
# (same 90-channel order as above: antenna-major, 30 subcarriers each)
DATASET_CFG_ANT = {
    "ut_har": {"n_rx": 1, "n_ant": 3, "n_sub": 30},
}

DATASET_FS = {
    "sshar_esp": 200,     # 1000 points = 5 s
    "sshar_asus": None,
    "xrf55": None,
    "ut_har": 125,        # 1 kHz x 2 s = 2000 points, resampled to 250 -> 125 Hz
}


ABLATIONS = ("full", "wo_fft", "wo_conv", "wo_block1", "wo_block2", "wo_block3", "freq_mean", "hybrid")


# ============================================================
# Transformer encoder layer with an additive attention bias
# ============================================================
class BiasEncoderLayer(nn.Module):
    """
    Pre-LN / post-LN Transformer encoder layer whose attention takes an
    additive float bias of shape (H, L, L), broadcast over the batch
    (scaled_dot_product_attention does not materialise a (B*H, L, L) copy).
    Same parameter count as nn.TransformerEncoderLayer.
    """

    def __init__(self, d_model, n_heads, dim_ff, dropout, activation="gelu", norm_first=True):
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm_first = norm_first
        self.attn_drop = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.ff1 = nn.Linear(d_model, dim_ff)
        self.ff2 = nn.Linear(dim_ff, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.drop_ff = nn.Dropout(dropout)
        self.act = nn.GELU() if activation == "gelu" else nn.ReLU()

    def _sa(self, x, bias):
        N, L, D = x.shape
        q, k, v = self.qkv(x).view(N, L, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        mask = None if bias is None else bias.unsqueeze(0).to(q.dtype)   # (1, H, L, L)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask,
            dropout_p=self.attn_drop if self.training else 0.0,
        )                                                                  # (N, H, L, d_head)
        return self.drop1(self.out_proj(out.transpose(1, 2).reshape(N, L, D)))

    def _ff(self, x):
        return self.drop2(self.ff2(self.drop_ff(self.act(self.ff1(x)))))

    def forward(self, x, bias=None):
        if self.norm_first:
            x = x + self._sa(self.norm1(x), bias)
            x = x + self._ff(self.norm2(x))
        else:
            x = self.norm1(x + self._sa(x, bias))
            x = self.norm2(x + self._ff(x))
        return x


def _with_cls_bias(body, cls):
    """
    body : (H, L, L) bias between non-CLS tokens
    cls  : (H, 3)    [CLS->token, token->CLS, CLS->CLS]
    -> (H, L+1, L+1) with CLS at index 0, independent of position (CLS untied).
    """
    H, L, _ = body.shape
    top = torch.cat([cls[:, 2:3].unsqueeze(-1), cls[:, 0:1].unsqueeze(-1).expand(H, 1, L)], dim=2)
    rest = torch.cat([cls[:, 1:2].unsqueeze(-1).expand(H, L, 1), body], dim=2)
    return torch.cat([top, rest], dim=1)


# ============================================================
# Block 1 - Conv1d on every (rx, sub, window) segment
# ============================================================
class ConvExtractor(nn.Module):
    """
    3 x Conv1d (+ BN + GELU) -> AdaptiveAvgPool1d(n_pool) -> flatten -> Linear(feat*n_pool, D).
    raw=True (ablation wo_block1): Linear(W, D) on the raw window.
    """

    def __init__(self, d_model, feat, window, n_conv=3, pool="flat4", raw=False):
        super().__init__()
        self.raw = raw
        if raw:
            self.proj = nn.Linear(window, d_model)
            return
        if n_conv not in (2, 3, 4):
            raise ValueError(f"k1_conv must be 2, 3 or 4, got {n_conv}")
        if pool == "avg":
            n_pool = 1
        elif pool.startswith("flat") and pool[4:].isdigit():
            n_pool = int(pool[4:])
        else:
            raise ValueError(f"k1_pool must be avg or flatN, got '{pool}'")
        c1 = max(32, feat // 2)
        layers = [
            nn.Conv1d(1, c1, kernel_size=8, stride=2, padding=3), nn.BatchNorm1d(c1), nn.GELU(),
            nn.Conv1d(c1, feat, kernel_size=4, stride=2, padding=1), nn.BatchNorm1d(feat), nn.GELU(),
        ]
        for _ in range(n_conv - 2):
            layers += [nn.Conv1d(feat, feat, kernel_size=3, padding=1), nn.BatchNorm1d(feat), nn.GELU()]
        layers.append(nn.AdaptiveAvgPool1d(n_pool))
        self.encoder = nn.Sequential(*layers)
        self.proj = nn.Linear(feat * n_pool, d_model)

    def forward(self, seg):
        # seg: (N, W) -> (N, D)
        if self.raw:
            return self.proj(seg)
        return self.proj(self.encoder(seg.unsqueeze(1)).flatten(1))


# ============================================================
# Block 2 - Rx x Sub attention per window, relative bias
# ============================================================
class RxSubAttention(nn.Module):
    """
    Tokens: the R*S (view, sub) tokens of one window + CLS. No absolute PE.
    Bias (shared by all layers):
        same view  : b_sub[h, |s_i - s_j|]   (S values / head, symmetric)
        other view : c_cross[h]              (1 value / head)
        CLS        : 3 values / head (CLS->token, token->CLS, CLS->CLS)
    Only same/other-view relations are used -> equivariant to permuting the views.
    pool=True (ablation wo_block2): mean over the R*S tokens.
    bias="none" (ablation): no positional bias at all -> plain attention over the set of channels
    (content only, invariant to any permutation of the channels).
    abs_pe="sub" (ablation): learned absolute embedding E[s] of the subcarrier index, shared by
    all RX and all moments, added to the channel tokens (zero init) -> the tokens know which
    subcarrier they are (per-channel level profile); still equivariant to permuting the RX.
    """

    def __init__(self, n_view, n_sub, d_model, n_heads, n_layers, dim_ff, dropout,
                 activation="gelu", norm_first=True, pool=False, bias="rel", abs_pe="none"):
        super().__init__()
        self.pool = pool
        if bias not in ("rel", "none"):
            raise ValueError(f"RxSubAttention: bias must be 'rel' or 'none', got '{bias}'")
        if abs_pe not in ("none", "sub"):
            raise ValueError(f"RxSubAttention: abs_pe must be 'none' or 'sub', got '{abs_pe}'")
        self.bias_mode = bias
        self.abs_pe = abs_pe
        if pool:
            return
        self.n_heads = n_heads
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        if abs_pe == "sub":
            self.sub_emb = nn.Parameter(torch.zeros(n_sub, d_model))    # E[s], shared by RX / moments
        if bias == "rel":
            self.sub_bias = nn.Parameter(torch.zeros(n_heads, n_sub))
            self.cross_bias = nn.Parameter(torch.zeros(n_heads))
            self.cls_bias = nn.Parameter(torch.zeros(n_heads, 3))
        self.layers = nn.ModuleList([
            BiasEncoderLayer(d_model, n_heads, dim_ff, dropout, activation, norm_first)
            for _ in range(n_layers)
        ])
        view = torch.arange(n_view).repeat_interleave(n_sub)            # token -> view
        sub = torch.arange(n_sub).repeat(n_view)                         # token -> sub
        self.register_buffer("rel_sub", (sub[:, None] - sub[None, :]).abs(), persistent=False)
        self.register_buffer("same_view", view[:, None] == view[None, :], persistent=False)

    def bias(self):
        if self.bias_mode == "none":
            return None
        H = self.n_heads
        body = torch.where(
            self.same_view.unsqueeze(0),
            self.sub_bias[:, self.rel_sub],                              # (H, RS, RS)
            self.cross_bias.view(H, 1, 1),
        )
        return _with_cls_bias(body, self.cls_bias)                       # (H, RS+1, RS+1)

    def forward(self, x):
        # x: (B, R, K, S, D) -> h: (B, K, D)
        B, R, K, S, D = x.shape
        x = x.permute(0, 2, 1, 3, 4).reshape(B * K, R * S, D)
        if self.pool:
            return x.mean(dim=1).reshape(B, K, D)
        if self.abs_pe == "sub":                                         # token order: (view, sub)
            x = (x.view(B * K, R, S, D) + self.sub_emb).reshape(B * K, R * S, D)
        x = torch.cat([self.cls_token.expand(B * K, -1, -1), x], dim=1)
        bias = self.bias()
        for layer in self.layers:
            x = layer(x, bias)
        return x[:, 0].reshape(B, K, D)



# ============================================================
# Block 3 - temporal Transformer, signed relative bias
# ============================================================
class TemporalTransformer(nn.Module):
    """
    Window tokens + CLS. Bias (shared by all layers):
        two windows : b[h, i - j], i - j in {-(K-1), ..., K-1}  (signed, T5 / Swin style)
        CLS         : 3 values / head (untied from position)
    sym=True (ablation): symmetric bias b[h, |i - j|] (K values / head), no before / after.
    n_layers = 0 (ablation wo_block3): mean over the windows.
    """

    def __init__(self, n_win, d_model, n_heads, n_layers, dim_ff, dropout,
                 activation="gelu", norm_first=True, sym=False):
        super().__init__()
        self.n_layers = n_layers
        self.sym = sym
        if n_layers == 0:
            return
        self.n_heads = n_heads
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.rel_bias = nn.Parameter(torch.zeros(n_heads, n_win if sym else 2 * n_win - 1))
        self.cls_bias = nn.Parameter(torch.zeros(n_heads, 3))
        self.layers = nn.ModuleList([
            BiasEncoderLayer(d_model, n_heads, dim_ff, dropout, activation, norm_first)
            for _ in range(n_layers)
        ])
        pos = torch.arange(n_win)
        rel = pos[:, None] - pos[None, :]
        self.register_buffer("rel_idx", rel.abs() if sym else rel + n_win - 1, persistent=False)

    def bias(self):
        return _with_cls_bias(self.rel_bias[:, self.rel_idx], self.cls_bias)

    def forward(self, x):
        # x: (B, K, D) -> (B, D)
        if self.n_layers == 0:
            return x.mean(dim=1)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1)
        bias = self.bias()
        for layer in self.layers:
            x = layer(x, bias)
        return x[:, 0]

ABLATIONS = ("full", "wo_shape", "wo_speed", "shape_mean", "wo_order")
SPEC_WINDOWS = ("rect", "hann")
FUSIONS = ("linear", "gate")
K3_BIASES = ("signed", "sym")
SINGLE_BRANCH = ("wo_shape", "wo_speed")


class SpeedBranch(nn.Module):
    """
    log1p|rfft(W)| without DC (W//2 bins), mean over the R*S channels -> Linear(W//2, D).
    spec_win="rect": no window (ablation).
    spec_win="hann" (default): per-window mean removed, then periodic Hann window scaled to mean 1
    (same gain as rect) before the FFT -> sidelobes -31 dB instead of -13 dB; Hann with the
    50 % overlap sums to a constant (COLA), so no part of the signal is down-weighted overall.
    n_level > 0 (option, e.g. UT_HAR with the amplitude level kept): the mean amplitude of every
    channel in the window (n_level = R*S values, the static level pattern = posture), projected by
    Linear(R*S, D) and added to the spectrum embedding.
    """

    def __init__(self, window, d_model, spec_win="hann", n_level=0):
        super().__init__()
        self.n_bins = window // 2
        self.spec_win = spec_win
        if spec_win == "hann":
            w = torch.hann_window(window, periodic=True)
            self.register_buffer("win", w / w.mean(), persistent=False)
        self.proj = nn.Linear(self.n_bins, d_model)
        self.level = nn.Linear(n_level, d_model) if n_level else None

    def forward(self, seg):
        # seg: (B, R, S, K, W) -> (B, K, D)
        s = seg.float()
        if self.spec_win == "hann":
            s = (s - s.mean(dim=-1, keepdim=True)) * self.win
        spec = torch.log1p(torch.fft.rfft(s, dim=-1).abs())[..., 1:1 + self.n_bins]
        a = self.proj(spec.mean(dim=(1, 2)).to(seg.dtype))
        if self.level is not None:
            B, R, S, K, _ = seg.shape
            lv = seg.mean(dim=-1).permute(0, 3, 1, 2).reshape(B, K, R * S)        # level per channel
            a = a + self.level(lv)
        return a


class MomentFusion(nn.Module):
    """
    z_k = Linear(2D, D)([h_k || a_k]).
    mod_drop : training only, zero h (whole sequence of a sample) with probability mod_drop.
    `knock` ("shape" / "speed" / None) zeroes one branch at inference (analysis only).
    """

    def __init__(self, d_model, mod_drop=0.5):
        super().__init__()
        self.fuse = nn.Linear(2 * d_model, d_model)
        self.mod_drop = mod_drop
        self.knock = None

    def drop(self, h, a):
        if self.training and self.mod_drop > 0:
            keep = torch.rand(h.shape[0], 1, 1, device=h.device) >= self.mod_drop
            h = h * keep.to(h.dtype)
        if self.knock == "shape":
            h = torch.zeros_like(h)
        elif self.knock == "speed":
            a = torch.zeros_like(a)
        return h, a

    def forward(self, h, a):
        h, a = self.drop(h, a)
        return self.fuse(torch.cat([h, a], dim=-1))


class GateFusion(MomentFusion):
    """
    Scalar gate per moment:  h' = LN(h), a' = LN(a)  (no affine, so both branches have the
    same scale and g reads as the share of the shape branch),
    g_k = sigmoid(w . [h'_k || a'_k] + b),  z_k = g_k h'_k + (1 - g_k) a'_k.
    Same mod_drop / knock as MomentFusion (applied after LN, so a dropped h is exactly 0).
    record=True keeps the last g (B, K) for analysis.
    """

    def __init__(self, d_model, mod_drop=0.5):
        nn.Module.__init__(self)
        self.norm_h = nn.LayerNorm(d_model, elementwise_affine=False)
        self.norm_a = nn.LayerNorm(d_model, elementwise_affine=False)
        self.gate = nn.Linear(2 * d_model, 1)
        self.mod_drop = mod_drop
        self.knock = None
        self.record = False
        self.last_g = None

    def forward(self, h, a):
        h, a = self.drop(self.norm_h(h), self.norm_a(a))
        g = torch.sigmoid(self.gate(torch.cat([h, a], dim=-1)))            # (B, K, 1)
        if self.record:
            self.last_g = g.squeeze(-1)
        return g * h + (1 - g) * a


class WiFormerV5(BaseModel):
    def __init__(
        self,
        input_shape,
        num_classes,
        dataset=None,
        n_rx=None,
        n_ant=None,
        n_sub=None,
        fs=None,
        window_sec=0.3,
        window=None,
        stride=None,
        d_model=64,
        feat=64,
        k1_conv=3,
        k1_pool="flat4",
        k2_layers=2,
        k2_heads=4,
        k2_ff=None,
        k3_layers=6,
        k3_heads=4,
        k3_ff=None,
        dropout=0.1,
        activation="gelu",
        norm_first=True,
        ablation="full",
        norm="sub",
        mod_drop=0.5,
        spec_win="hann",
        fusion="linear",
        k3_bias="signed",
        speed_level=False,
        k2_bias="rel",
        k2_abs="none",
        ant_merge=False,
        **kwargs,
    ):
        super().__init__(input_shape=input_shape, num_classes=num_classes)
        if ablation not in ABLATIONS:
            raise ValueError(f"WiFormerV5: ablation must be one of {ABLATIONS}, got '{ablation}'")
        if norm not in ("sub", "none"):
            raise ValueError(f"WiFormerV5: norm must be 'sub' or 'none', got '{norm}'")
        if spec_win not in SPEC_WINDOWS:
            raise ValueError(f"WiFormerV5: spec_win must be one of {SPEC_WINDOWS}, got '{spec_win}'")
        if fusion not in FUSIONS:
            raise ValueError(f"WiFormerV5: fusion must be one of {FUSIONS}, got '{fusion}'")
        if k3_bias not in K3_BIASES:
            raise ValueError(f"WiFormerV5: k3_bias must be one of {K3_BIASES}, got '{k3_bias}'")
        if ablation in SINGLE_BRANCH and fusion != "linear":
            raise ValueError(f"WiFormerV5: {ablation} has a single branch, fusion must be 'linear'")
        if ablation == "wo_order" and k3_bias != "signed":
            raise ValueError("WiFormerV5: wo_order has no Block 3 bias, k3_bias must be 'signed'")
        self.ablation, self.norm, self.fusion_type = ablation, norm, fusion
        if ablation in SINGLE_BRANCH:
            mod_drop = 0.0                                                # one branch: nothing to drop
        if ablation == "wo_order":
            k3_layers = 0                                                 # Block 3 = mean over moments

        name = (dataset or "").lower()
        cfg = dict((DATASET_CFG_ANT if ant_merge and name in DATASET_CFG_ANT else DATASET_CFG).get(name, {}))
        self.n_rx = n_rx or cfg.get("n_rx")
        self.n_ant = n_ant or cfg.get("n_ant", 1)
        self.n_sub = n_sub or cfg.get("n_sub")
        if self.n_rx is None or self.n_sub is None:
            raise ValueError(f"WiFormerV5: unknown layout for dataset '{dataset}'. Pass n_rx / n_ant / n_sub.")
        if ant_merge and self.n_ant < 2:
            raise ValueError(f"WiFormerV5: ant_merge needs several antennas per RX, '{dataset}' has n_ant={self.n_ant}")
        self.ant_merge = ant_merge
        self.n_ant_used = self.n_ant if ant_merge else 1                 # antennas kept per RX
        T = input_shape[-1]
        if math.prod(input_shape[:-1]) != self.n_rx * self.n_ant * self.n_sub:
            raise ValueError(f"WiFormerV5: input_shape {tuple(input_shape)} does not match "
                             f"n_rx*n_ant*n_sub = {self.n_rx}*{self.n_ant}*{self.n_sub}")

        self.fs = fs or DATASET_FS.get(name)
        if window is None or window <= 0:
            if self.fs is None:
                raise ValueError(f"WiFormerV5: sampling rate of '{dataset}' is unknown. Pass --fs or --window.")
            window = 2 ** round(math.log2(window_sec * self.fs))
        if window < 16 or window > T:
            raise ValueError(f"WiFormerV5: window={window} samples is out of range (16..T={T})")
        stride = stride or window // 2
        self.window, self.stride = window, stride
        self.n_win = (T - window) // stride + 1
        dur = f"{window / self.fs:.3f} s" if self.fs else "fs unknown"
        print(f"[WiFormerV5] window W={window} ({dur}), stride={stride}, n_win={self.n_win}, "
              f"norm={norm}, mod_drop={mod_drop}, spec_win={spec_win}, fusion={fusion}, k3_bias={k3_bias}, "
              f"speed_level={speed_level}, k2_bias={k2_bias}, k2_abs={k2_abs}, ant_merge={ant_merge} (R={self.n_rx}, ant={self.n_ant_used}, S={self.n_sub}), "
              f"ablation={ablation}")

        k2_ff = k2_ff or 4 * d_model
        k3_ff = k3_ff or 4 * d_model
        R, S = self.n_rx, self.n_sub

        if ablation != "wo_shape":
            # shape: per-channel waveform tokens -> selective aggregation over channels
            self.conv = ConvExtractor(d_model, feat, window, k1_conv, k1_pool)
            self.token = nn.Linear(d_model, d_model)
            if ant_merge:                                                 # antennas of one (rx, sub) -> 1 token
                self.ant_fuse = nn.Linear(self.n_ant_used * d_model, d_model)
            self.block2 = RxSubAttention(R, S, d_model, k2_heads, k2_layers, k2_ff, dropout,
                                         activation, norm_first, pool=ablation == "shape_mean",
                                         bias=k2_bias, abs_pe=k2_abs)
        if ablation != "wo_speed":
            # speed: spectrum averaged over all channels
            self.speed = SpeedBranch(window, d_model, spec_win,
                                     n_level=R * self.n_ant_used * S if speed_level else 0)
        # one branch (wo_shape: a_k, wo_speed: h_k): z_k = Linear(D, D)(branch)
        if ablation in SINGLE_BRANCH:
            self.fusion = nn.Linear(d_model, d_model)
        else:
            self.fusion = (GateFusion if fusion == "gate" else MomentFusion)(d_model, mod_drop)
        # order: temporal Transformer over the moments (wo_order: k3_layers = 0 -> mean)
        self.block3 = TemporalTransformer(self.n_win, d_model, k3_heads, k3_layers, k3_ff, dropout,
                                          activation, norm_first, sym=k3_bias == "sym")
        self.classifier = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout),
                                        nn.Linear(d_model, num_classes))
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for blk in (getattr(self, "block2", None), self.block3):
            if hasattr(blk, "cls_token"):                                 # not pooled (shape_mean / wo_order)
                nn.init.trunc_normal_(blk.cls_token, std=0.02)

    def preprocess(self, x):
        # -> (B, R * A, S, T), A = antennas kept per RX (1, or n_ant with ant_merge)
        B, T = x.shape[0], x.shape[-1]
        R, A, S = self.n_rx, self.n_ant_used, self.n_sub
        x = x.reshape(B, R, self.n_ant, S, T)
        x = x if self.ant_merge else x[:, :, :1]                          # (B, R, A, S, T)
        if self.norm != "none":
            x = x - x.mean(dim=-1, keepdim=True)                          # static level per (rx, ant, sub)
            std = x.flatten(2).std(dim=-1).view(B, R, 1, 1, 1) + 1e-6     # one std per (sample, rx)
            x = x / std
        return x.reshape(B, R * A, S, T)

    def forward(self, x):
        x = self.preprocess(x)                                            # (B, C = R*A, S, T)
        B, C, S, _ = x.shape
        seg = x.unfold(-1, self.window, self.stride)                      # (B, C, S, K, W)
        K = seg.shape[3]
        if self.ablation == "wo_shape":
            return self.classifier(self.block3(self.fusion(self.speed(seg))))
        v = self.token(self.conv(seg.permute(0, 1, 3, 2, 4).reshape(-1, self.window)))
        v = v.reshape(B, C, K, S, -1)                                     # (B, C, K, S, D)
        if self.ant_merge:                                                # (B, R, A, K, S, D) -> (B, R, K, S, A*D)
            R, A, D = self.n_rx, self.n_ant_used, v.shape[-1]
            v = self.ant_fuse(v.reshape(B, R, A, K, S, D).permute(0, 1, 3, 4, 2, 5).reshape(B, R, K, S, A * D))
        h = self.block2(v)                                                # shape  (B, K, D)
        if self.ablation == "wo_speed":
            return self.classifier(self.block3(self.fusion(h)))
        a = self.speed(seg)                                               # speed  (B, K, D)
        return self.classifier(self.block3(self.fusion(h, a)))

    @torch.no_grad()
    def analyze(self, loader, device, save_dir):
        """
        After training (best checkpoint), on the test loader:
        - view_contribution.json : fuse weight norm per branch (linear) and test accuracy (overall +
          per class) when one branch is zeroed (knock-out: shape / speed)
        - gate.json (fusion=gate) : g_k (share of the shape branch) on the test set, both branches
          kept: mean over all, mean per class, mean per class and moment k
        - block2_bias.json / block3_bias.json : learned bias tables
        - rx_permutation.json : prediction agreement when the RX are cyclically permuted
        """
        self.eval()
        os.makedirs(save_dir, exist_ok=True)
        R = self.n_rx
        perm = list(range(1, R)) + [0]
        b3 = self.block3
        if b3.n_layers > 0:                                               # wo_order: no Block 3 bias
            offsets = list(range(self.n_win)) if b3.sym else list(range(-(self.n_win - 1), self.n_win))
            with open(os.path.join(save_dir, "block3_bias.json"), "w", encoding="utf-8") as fh:
                json.dump({"offsets(|i-j|)" if b3.sym else "offsets(i-j)": offsets,
                           "rel_bias[h][offset]": b3.rel_bias.tolist(),
                           "cls_bias[h][cls->win, win->cls, cls->cls]": b3.cls_bias.tolist()}, fh, indent=2)
        if self.ablation in SINGLE_BRANCH:
            return                                                        # one branch: no knock-out
        fu = self.fusion
        gated = isinstance(fu, GateFusion)
        g_sum, g_cnt = {}, {}                                             # class -> sum of g (K,), count
        modes = [None, "shape", "speed"]
        hit = {m: {} for m in modes}
        n, agree, max_diff = 0, 0, 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            for mode in modes:
                fu.knock = mode
                if gated:
                    fu.record = mode is None
                logits = self(x)
                pred = logits.argmax(1)
                if gated and mode is None:
                    g = fu.last_g.float()
                    for c in y.unique().tolist():
                        m = y == c
                        g_sum[c] = g_sum.get(c, 0) + g[m].sum(0).cpu()
                        g_cnt[c] = g_cnt.get(c, 0) + int(m.sum().item())
                    fu.record = False
                for c in y.unique().tolist():
                    m = y == c
                    s = hit[mode].setdefault(c, [0, 0])
                    s[0] += m.sum().item()
                    s[1] += (pred[m] == c).sum().item()
                if mode is None:
                    xp = x.reshape(x.shape[0], R, -1, x.shape[-1])[:, perm].reshape(x.shape)
                    logits_p = self(xp)
                    agree += (pred == logits_p.argmax(1)).sum().item()
                    max_diff = max(max_diff, (logits - logits_p).abs().max().item())
            n += y.numel()
        fu.knock = None

        def acc(t):
            return sum(v[1] for v in t.values()) / max(sum(v[0] for v in t.values()), 1)

        names = {None: "both", "shape": "speed_only(shape zeroed)", "speed": "shape_only(speed zeroed)"}
        out = {}
        if not gated:
            D = fu.fuse.weight.shape[0]
            w = fu.fuse.weight
            out["fuse_weight_norm"] = {"shape": w[:, :D].norm().item(), "speed": w[:, D:].norm().item()}
        out["test_acc"] = {names[m]: acc(hit[m]) for m in modes}
        out["recall_by_class"] = {names[m]: {str(c): hit[m][c][1] / hit[m][c][0] for c in sorted(hit[m])}
                                  for m in modes}
        g_mean = None
        if gated:
            cs = sorted(g_sum)
            g_mean = float(sum(g_sum[c].sum() for c in cs) / sum(g_cnt[c] * self.n_win for c in cs))
            with open(os.path.join(save_dir, "gate.json"), "w", encoding="utf-8") as fh:
                json.dump({"note": "g = share of the shape branch (1 - g: speed), test set, both branches",
                           "mean": g_mean,
                           "mean_by_class": {str(c): float(g_sum[c].mean() / g_cnt[c]) for c in cs},
                           "by_class_moment": {str(c): (g_sum[c] / g_cnt[c]).tolist() for c in cs}}, fh, indent=2)
        with open(os.path.join(save_dir, "view_contribution.json"), "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        with open(os.path.join(save_dir, "rx_permutation.json"), "w", encoding="utf-8") as fh:
            json.dump({"perm": perm, "n": n, "agreement": agree / max(n, 1), "max_abs_logit_diff": max_diff},
                      fh, indent=4)
        b2 = self.block2
        if not b2.pool and b2.bias_mode == "rel":                          # shape_mean / k2_bias none: no bias
            with open(os.path.join(save_dir, "block2_bias.json"), "w", encoding="utf-8") as fh:
                json.dump({"sub_bias[h][|ds|]": b2.sub_bias.tolist(),
                           "cross_bias[h]": b2.cross_bias.tolist(),
                           "cls_bias[h][cls->tok, tok->cls, cls->cls]": b2.cls_bias.tolist()}, fh, indent=2)
        if g_mean is not None:
            print("[WiFormerV5] gate: mean share of the shape branch g = {:.3f}".format(g_mean))
        print("[WiFormerV5] test acc both {:.4f} | speed only {:.4f} | shape only {:.4f} | "
              "RX permutation agreement {:.4f}".format(acc(hit[None]), acc(hit["shape"]), acc(hit["speed"]),
                                                       agree / max(n, 1)))
