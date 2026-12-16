"""PyTorch checks (CPU is enough; the kernel comparison needs a GPU with mamba-ssm).
Run:  python tests/test_models.py"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p2eq.complexity import count                                       # noqa: E402
from p2eq.models import build_model                                     # noqa: E402
from p2eq.models.bimamba import MambaLayer, selective_scan_fn, selective_scan_ref  # noqa: E402
from p2eq.utils import load_config                                      # noqa: E402

CFG = Path(__file__).resolve().parents[1] / "configs"
MAIN = {"tcnn_1": (1, 1), "tcnn_3": (3, 1), "tcnn_5": (5, 1), "tcnn_all": (11, 1), "tcnn_6": (6, 6),
        "bimamba_1": (1, 1), "bimamba_3": (3, 1), "bimamba_5": (5, 1), "bimamba_all": (11, 1), "bimamba_6": (6, 6)}


def test_phase1_tcnn_unchanged():
    m = build_model(load_config(CFG / "tcnn_1.yaml")["model"], 1, 1)
    assert sum(p.numel() for p in m.parameters()) == 324_993          # Phase 1 printout
    assert m.receptive_field == 3067


def test_shapes_and_complexity():
    torch.manual_seed(0)
    print(f"  {'config':12s} {'params':>10s} {'mults/symbol':>14s}")
    for name, (cin, cout) in MAIN.items():
        m = build_model(load_config(CFG / f"{name}.yaml")["model"], cin, cout)
        y = m(torch.randn(2, cin, 2 * 96))
        assert y.shape == (2, cout, 96), (name, y.shape)
        cx = count(m, cin, cout, L=256)
        print(f"  {name:12s} {cx['params']:>10,} {cx['mults_per_symbol']:>14,.0f}")


def test_scan_matches_sequential():
    torch.manual_seed(0)
    b, d, l, n = 2, 5, 70, 4
    u, z = torch.randn(b, d, l, dtype=torch.float64), torch.randn(b, d, l, dtype=torch.float64)
    delta = torch.nn.functional.softplus(torch.randn(b, d, l, dtype=torch.float64)) * 3
    A = -torch.exp(torch.randn(d, n, dtype=torch.float64))
    B, C = torch.randn(b, n, l, dtype=torch.float64), torch.randn(b, n, l, dtype=torch.float64)
    D = torch.randn(d, dtype=torch.float64)
    h = torch.zeros(b, d, n, dtype=torch.float64); ys = []
    for t in range(l):
        h = torch.exp(delta[:, :, t, None] * A) * h + (delta[:, :, t] * u[:, :, t])[..., None] * B[:, None, :, t]
        ys.append((h * C[:, None, :, t]).sum(-1))
    ref = (torch.stack(ys, -1) + u * D[None, :, None]) * torch.nn.functional.silu(z)
    out = selective_scan_ref(u, delta, A, B, C, D, z, chunk=16)
    assert torch.allclose(out, ref, atol=1e-10), (out - ref).abs().max()


def test_bidirectional_sees_future_and_causal_does_not():
    torch.manual_seed(0)
    for bidir, expect_change in ((True, True), (False, False)):
        m = build_model({"name": "bimamba", "d_model": 16, "n_layers": 2, "bidirectional": bidir}, 1, 1).eval()
        x = torch.randn(1, 1, 200)
        x2 = x.clone(); x2[..., 150:] += 1.0                               # change the future only
        with torch.no_grad():
            d = (m(x) - m(x2))[..., :60].abs().max().item()                # outputs well before it
        assert (d > 1e-6) == expect_change, (bidir, d)


def test_gradients_flow():
    for name, (cin, cout) in (("tcnn_6", (6, 6)), ("bimamba_6", (6, 6))):
        cfg = load_config(CFG / f"{name}.yaml")["model"]
        if cfg["name"] == "tcnn":
            cfg["dilations"] = [1, 2, 4]
        else:
            cfg["n_layers"] = 1
        m = build_model(cfg, cin, cout)
        m(torch.randn(2, cin, 128)).pow(2).mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()), name


def test_kernel_matches_reference():
    if not (torch.cuda.is_available() and selective_scan_fn is not None):
        print("  (skipped: needs a CUDA GPU with mamba-ssm installed)")
        return
    torch.manual_seed(0)
    for sel in (True, False):
        m = MambaLayer(32, selective=sel).cuda()
        x = torch.randn(2, 300, 32, device="cuda")
        m.use_kernel = True;  a = m(x)
        m.use_kernel = False; b = m(x)
        assert torch.allclose(a, b, atol=1e-4, rtol=1e-3), (sel, (a - b).abs().max())


if __name__ == "__main__":
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            fn()
            print("PASS", k, flush=True)
