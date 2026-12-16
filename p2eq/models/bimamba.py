"""BiMamba equalizer (Stage 3, section 4).

    x [B, C_in, 2L]  -> stem Conv1d(C_in, d, k=4, s=2, p=1)        -> [B, L, d]  (1 token/symbol)
                     -> n_layers x  x + Fwd(Norm(x)) + Flip(Bwd(Flip(Norm(x))))
                     -> RMSNorm -> Linear(d, C_out)                   -> [B, C_out, L]

Each direction is a Mamba layer (Gu & Dao 2023) with its own weights. The selective scan
runs on the `mamba-ssm` CUDA kernel when it is installed and the tensors are on a GPU;
otherwise on `selective_scan_ref`, an exact pure-PyTorch version (chunked, numerically
stable), so the model also runs on CPU for sanity checks and on any GPU without
compiling anything. Both paths use the same parameters and give the same output
(tests/test_models.py checks this on a GPU with mamba-ssm).

Ablation switches: bidirectional=False (causal, forward only), selective=False (delta, B,
C input-independent: a linear time-invariant state-space layer), fusion='concat'.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # optional fused kernel
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
except Exception:  # noqa: BLE001  (ImportError, or a broken CUDA build)
    selective_scan_fn = None


def selective_scan_ref(u, delta, A, B, C, D, z=None, chunk=32):
    """Exact selective scan.

    u, delta, z: [b, d, l]; A: [d, n]; B, C: [b, n, l]; D: [d]  (delta already softplus'ed)
        h_t = exp(delta_t A) h_{t-1} + delta_t B_t u_t,   y_t = C_t h_t + D u_t,  y *= silu(z)
    Within a chunk the recurrence is solved in closed form with weights
    exp(cumsum(delta A)_t - cumsum(delta A)_s) <= 1 (s <= t), so nothing overflows."""
    b, d, l = u.shape
    dA = delta.unsqueeze(-1) * A[None, :, None, :]                        # [b, d, l, n]
    dBu = (delta * u).unsqueeze(-1) * B.transpose(1, 2).unsqueeze(1)      # [b, d, l, n]
    h = u.new_zeros(b, d, A.shape[1])
    ys = []
    for t0 in range(0, l, chunk):
        a, bb = dA[:, :, t0:t0 + chunk], dBu[:, :, t0:t0 + chunk]
        c = a.shape[2]
        cs = torch.cumsum(a, dim=2)                                       # [b, d, c, n]
        seg = cs.unsqueeze(3) - cs.unsqueeze(2)                           # [b, d, t, s, n]
        mask = torch.tril(torch.ones(c, c, dtype=torch.bool, device=u.device))[None, None, :, :, None]
        W = torch.exp(seg.masked_fill(~mask, float("-inf")))
        hs = torch.einsum("bdtsn,bdsn->bdtn", W, bb) + torch.exp(cs) * h.unsqueeze(2)
        ys.append(torch.einsum("bdtn,bnt->bdt", hs, C[:, :, t0:t0 + chunk]))
        h = hs[:, :, -1]
    y = torch.cat(ys, dim=-1) + u * D[None, :, None]
    if z is not None:
        y = y * F.silu(z)
    return y


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps, self.weight = eps, nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class MambaLayer(nn.Module):
    """Mamba (v1) mixer with the reference parameterisation and initialisation."""

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, selective=True, use_kernel=True,
                 dt_min=1e-3, dt_max=1e-1, dt_init_floor=1e-4, scan_chunk=32):
        super().__init__()
        self.d_inner, self.d_state = expand * d_model, d_state
        self.dt_rank = math.ceil(d_model / 16)
        self.selective, self.use_kernel, self.scan_chunk = selective, use_kernel, scan_chunk
        di, n, R = self.d_inner, d_state, self.dt_rank
        self.in_proj = nn.Linear(d_model, 2 * di, bias=False)
        self.conv1d = nn.Conv1d(di, di, d_conv, groups=di, padding=d_conv - 1)
        if selective:
            self.x_proj = nn.Linear(di, R + 2 * n, bias=False)
        else:   # LTI ablation: B, C shared constants, delta = softplus(bias) per channel
            self.B = nn.Parameter(torch.randn(n) / math.sqrt(n))
            self.C = nn.Parameter(torch.randn(n) / math.sqrt(n))
        self.dt_proj = nn.Linear(R, di, bias=True)
        nn.init.uniform_(self.dt_proj.weight, -R ** -0.5, R ** -0.5)
        dt = torch.exp(torch.rand(di) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        dt = dt.clamp(min=dt_init_floor)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))      # inverse softplus
        self.A_log = nn.Parameter(torch.log(torch.arange(1, n + 1, dtype=torch.float32)).repeat(di, 1))
        self.D = nn.Parameter(torch.ones(di))
        self.out_proj = nn.Linear(di, d_model, bias=False)

    def forward(self, x):                                   # x: [b, l, d_model]
        b, l, _ = x.shape
        u, z = self.in_proj(x).transpose(1, 2).chunk(2, dim=1)            # [b, di, l] each
        u = F.silu(self.conv1d(u)[..., :l])                               # causal depthwise conv
        n = self.d_state
        if self.selective:
            dt, Bm, Cm = self.x_proj(u.transpose(1, 2)).split([self.dt_rank, n, n], dim=-1)
            delta = F.linear(dt, self.dt_proj.weight).transpose(1, 2)    # [b, di, l], no bias
            Bm, Cm = Bm.transpose(1, 2).contiguous(), Cm.transpose(1, 2).contiguous()
        else:
            delta = u.new_zeros(b, self.d_inner, l)
            Bm = self.B[None, :, None].expand(b, n, l).contiguous()
            Cm = self.C[None, :, None].expand(b, n, l).contiguous()
        A = -torch.exp(self.A_log.float())
        if self.use_kernel and selective_scan_fn is not None and u.is_cuda:
            y = selective_scan_fn(u.contiguous(), delta.contiguous(), A, Bm, Cm, self.D.float(),
                                  z=z.contiguous(), delta_bias=self.dt_proj.bias.float(),
                                  delta_softplus=True)
        else:
            delta = F.softplus(delta + self.dt_proj.bias[None, :, None])
            y = selective_scan_ref(u, delta, A, Bm, Cm, self.D, z, self.scan_chunk)
        return self.out_proj(y.transpose(1, 2))

    def scan_mults_per_token(self):
        """Multiplications inside the scan, per token (not visible to Linear/Conv hooks):
        delta*A, delta*u, (delta u)*B, exp(.)*h, C*h per state  -> about 5 * d_inner * d_state;
        plus D*u and the silu(z) gate  -> 2 * d_inner;
        plus dt_proj (applied with F.linear, so the Linear hook does not see it) -> dt_rank * d_inner."""
        dt = self.dt_rank * self.d_inner if self.selective else 0
        return 5 * self.d_inner * self.d_state + 2 * self.d_inner + dt


class BiMambaLayer(nn.Module):
    def __init__(self, d_model, bidirectional=True, fusion="sum", **mamba_kw):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.fwd = MambaLayer(d_model, **mamba_kw)
        self.bwd = MambaLayer(d_model, **mamba_kw) if bidirectional else None
        self.fusion = fusion
        self.mix = nn.Linear(2 * d_model, d_model, bias=False) if (bidirectional and fusion == "concat") else None

    def forward(self, x):                                   # [b, l, d]
        h = self.norm(x)
        f = self.fwd(h)
        if self.bwd is None:
            return x + f
        r = self.bwd(h.flip(1)).flip(1)
        return x + (self.mix(torch.cat([f, r], -1)) if self.mix is not None else f + r)


class BiMambaEqualizer(nn.Module):
    """x: [B, in_channels, 2L] (2 samples/symbol) -> [B, out_channels, L]."""

    def __init__(self, in_channels=1, out_channels=1, d_model=64, n_layers=5, d_state=16,
                 d_conv=4, expand=2, bidirectional=True, selective=True, fusion="sum",
                 use_kernel=True, scan_chunk=32):
        super().__init__()
        self.stem = nn.Conv1d(in_channels, d_model, kernel_size=4, stride=2, padding=1)
        kw = dict(d_state=d_state, d_conv=d_conv, expand=expand, selective=selective,
                  use_kernel=use_kernel, scan_chunk=scan_chunk)
        self.layers = nn.ModuleList([BiMambaLayer(d_model, bidirectional, fusion, **kw)
                                     for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, out_channels)
        self.receptive_field = None          # the scans see the whole input window

    def forward(self, x):
        h = self.stem(x).transpose(1, 2)                    # [B, L, d]
        for layer in self.layers:
            h = layer(h)
        return self.head(self.norm_f(h)).transpose(1, 2)    # [B, C_out, L]
