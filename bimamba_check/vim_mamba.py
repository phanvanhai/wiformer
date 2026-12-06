"""
Mamba with the bidirectional "v1" mixer of Vision Mamba (hustvl/Vim, mamba-1p1p1/mamba_ssm, Apache-2.0), built on
the standard mamba_ssm package (the Vim fork does not build on current Kaggle images).

The original BiMamba code (orig/bidirectional_mamba.py) creates every block with
    Mamba(d_model, layer_idx=i, bimamba_type="v1", if_divide_out=False, init_layer_scale=None)
which only exists in the Vim fork. "v1" = one extra parameter A_b_log (same init as A_log), and the forward
(Vim BiMambaInnerFn, whose reference is bimamba_inner_ref) is:
    xz = in_proj(h);  x, z = split(xz)
    x  = silu(causal_conv1d(x))                       (computed once, forward direction)
    dt, B, C = x_proj(x);  dt = dt_proj.weight @ dt
    y  = scan(x, dt, A, B, C, D, z) + flip(scan(flip(x), flip(dt), A_b, flip(B), flip(C), D, flip(z)))
    out = out_proj(y)
Implemented here exactly as bimamba_inner_ref, with the standard selective_scan_fn (CUDA) and causal_conv1d_fn
(or the equivalent F.conv1d). Parameters are created in the same order as the Vim fork (A_b_log last, no RNG).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

from mamba_ssm.modules import mamba_simple
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

try:
    from causal_conv1d import causal_conv1d_fn
except ImportError:
    causal_conv1d_fn = None

_Mamba = mamba_simple.Mamba


def causal_conv_silu(x, weight, bias):
    """silu(causal depthwise conv1d), x (b, d, l), weight (d, w)."""
    if causal_conv1d_fn is not None and x.is_cuda:
        return causal_conv1d_fn(x, weight, bias, activation="silu")
    w = weight.shape[-1]
    return F.silu(F.conv1d(x, weight.unsqueeze(1), bias, padding=w - 1, groups=x.shape[1])[..., : x.shape[-1]])


def bimamba_v1(xz, conv1d_weight, conv1d_bias, x_proj_weight, delta_proj_weight, out_proj_weight, out_proj_bias,
               A, A_b, D, delta_bias, scan=selective_scan_fn):
    """Vim bimamba_inner_ref (input-dependent B / C, real A, delta_softplus=True)."""
    L = xz.shape[-1]
    delta_rank = delta_proj_weight.shape[1]
    d_state = A.shape[-1]
    x, z = xz.chunk(2, dim=1)
    x = causal_conv_silu(x, rearrange(conv1d_weight, "d 1 w -> d w"), conv1d_bias)
    x_dbl = F.linear(rearrange(x, "b d l -> (b l) d"), x_proj_weight)
    delta = rearrange(delta_proj_weight @ x_dbl[:, :delta_rank].t(), "d (b l) -> b d l", l=L)
    B = rearrange(x_dbl[:, delta_rank:delta_rank + d_state], "(b l) n -> b n l", l=L).contiguous()
    C = rearrange(x_dbl[:, -d_state:], "(b l) n -> b n l", l=L).contiguous()
    y = scan(x, delta, A, B, C, D, z=z, delta_bias=delta_bias, delta_softplus=True)
    y_b = scan(x.flip([-1]), delta.flip([-1]), A_b, B.flip([-1]), C.flip([-1]), D, z.flip([-1]), delta_bias,
               delta_softplus=True)
    return F.linear(rearrange(y + y_b.flip([-1]), "b d l -> b l d"), out_proj_weight, out_proj_bias)


class MambaV1(_Mamba):
    """mamba_ssm Mamba + the Vim arguments bimamba_type / if_divide_out / init_layer_scale ('v1' only)."""

    def __init__(self, d_model, bimamba_type="none", if_divide_out=False, init_layer_scale=None, **kwargs):
        super().__init__(d_model, **kwargs)
        if bimamba_type not in ("none", "v1") or init_layer_scale is not None:
            raise NotImplementedError(f"only bimamba_type 'none' / 'v1' without layer scale "
                                      f"(got {bimamba_type!r}, {init_layer_scale!r})")
        self.bimamba_type, self.if_divide_out = bimamba_type, if_divide_out   # if_divide_out: v2 only in Vim
        if bimamba_type == "v1":
            A_b = repeat(torch.arange(1, self.d_state + 1, dtype=torch.float32, device=self.A_log.device),
                         "n -> d n", d=self.d_inner).contiguous()
            self.A_b_log = nn.Parameter(torch.log(A_b))
            self.A_b_log._no_weight_decay = True

    def forward(self, hidden_states, inference_params=None):
        if self.bimamba_type != "v1":
            return super().forward(hidden_states, inference_params=inference_params)
        assert inference_params is None, "v1: no inference cache"
        seqlen = hidden_states.shape[1]
        xz = rearrange(self.in_proj.weight @ rearrange(hidden_states, "b l d -> d (b l)"), "d (b l) -> b d l",
                       l=seqlen)
        if self.in_proj.bias is not None:
            xz = xz + rearrange(self.in_proj.bias.to(dtype=xz.dtype), "d -> d 1")
        A = -torch.exp(self.A_log.float())
        A_b = -torch.exp(self.A_b_log.float())
        return bimamba_v1(xz, self.conv1d.weight, self.conv1d.bias, self.x_proj.weight, self.dt_proj.weight,
                          self.out_proj.weight, self.out_proj.bias, A, A_b, self.D.float(), self.dt_proj.bias.float())


def patch():
    """Make `from mamba_ssm.modules.mamba_simple import Mamba` (orig/bidirectional_mamba.py) return MambaV1.
    Call before importing the original model file."""
    mamba_simple.Mamba = MambaV1
