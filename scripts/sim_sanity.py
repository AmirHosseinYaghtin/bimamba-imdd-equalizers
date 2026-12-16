"""Quick checks of the data-centre link simulator on YOUR machine (needs torch for parts 2-3).

    python scripts/sim_sanity.py                 # numpy tests + torch CPU/GPU agreement + timing + BER table

1. tests/test_sim.py (validation checks 1-8, numpy, about a minute)
2. numpy and torch backends give the same noiseless output (CPU, and the GPU if present)
3. time per training batch (64 crops x 4 lanes x 4096 symbols) on each backend
4. BER vs received power with a 17-tap least-squares FFE for the three presets: a first look
   at where the link sits (calibration to IEEE 802.3dj is the next stage)
"""
import subprocess, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p2eq.dsp import bit_errors                       # noqa: E402
from p2eq.models.linear import LSEqualizer            # noqa: E402
from p2eq.sim import Link, load_link_config           # noqa: E402


def backends():
    out = [("numpy", "cpu")]
    try:
        import torch
        out.append(("torch", "cpu"))
        if torch.cuda.is_available():
            out.append(("torch", "cuda"))
    except ImportError:
        print("torch not installed: skipping the torch checks")
    return out


def agreement():
    print("\n2. backend agreement (noiseless, fr4_200g, crosstalk on)")
    cfg = load_link_config("fr4_200g", {"xtalk": {"optical_db": -20, "tx_electrical_db": -25,
                                                   "rx_electrical_db": -25}})
    ref = Link(cfg)
    sym = np.random.default_rng(0).integers(0, 4, (2, 4, 2048 + 2 * ref.guard))
    x0 = ref.simulate(2048, -4.0, symbols=sym, noise=False)["x"]
    for name, dev in backends()[1:]:
        link = Link(cfg, backend=name, device=dev)
        link.delays = ref.delays
        x = link.simulate(2048, -4.0, symbols=sym, noise=False)["x"]
        err = np.max(np.abs(x - x0)) / np.std(x0)
        print(f"   {name}/{dev}: max difference {err:.2e} of the signal rms (float32: expect < 1e-3)")
        assert err < 1e-3


def timing():
    print("\n3. time per batch of 64 crops x 4 lanes x 4096 symbols (noise on)")
    cfg = load_link_config("fr4_200g")
    for name, dev in backends():
        link = Link(cfg, backend=name, device=dev)
        b = 8 if name == "numpy" else 64
        link.simulate(4096, -4.0, seed=0, batch=b)                    # warm-up
        if dev == "cuda":
            import torch; torch.cuda.synchronize()
        t = time.time()
        reps = 1 if name == "numpy" else 5
        for r in range(reps):
            link.simulate(4096, -4.0, seed=r + 1, batch=b)
        if dev == "cuda":
            import torch; torch.cuda.synchronize()
        dt = (time.time() - t) / reps * (64 / b)
        print(f"   {name}/{dev}: {dt * 1e3:.0f} ms per 64-crop batch")


def ber_table():
    print("\n4. BER vs received power (average, per lane), 17-tap LS FFE, 4 lanes x 20k symbols")
    for preset, rops in (("fr4_200g", [-10, -8, -6, -4, -2]), ("dr4_200g", [-10, -8, -6, -4, -2]),
                         ("fr4_400g", [-6, -4, -2, 0, 2])):
        link = Link(load_link_config(preset))
        row = []
        for r in rops:
            tr, te = link.simulate(20000, r, seed=1), link.simulate(20000, r, seed=2)
            e = 0
            for k in range(link.cfg.n_lanes):
                eq = LSEqualizer(0, {"mem_self": 8}).fit(tr["x"][0, k:k + 1].astype(float),
                                                          tr["levels"][0, k].astype(float), np.arange(50, 19950))
                p = eq.predict(te["x"][0, k:k + 1].astype(float), np.arange(50, 19950))
                e += bit_errors(p, te["levels"][0, k, 50:19950])[0]
            row.append(f"{r:+d} dBm: {e / (link.cfg.n_lanes * 2 * 19900):.1e}")
        print(f"   {preset:9s} " + " | ".join(row))
    print("   thresholds: 4.85e-3 (KP4 + inner code, 200G 2 km), 2.4e-4 (KP4)")


if __name__ == "__main__":
    print("1. validation tests")
    r = subprocess.run([sys.executable, str(ROOT / "tests" / "test_sim.py")], cwd=ROOT)
    if r.returncode:
        sys.exit("FAILED: tests/test_sim.py")
    agreement()
    timing()
    ber_table()
    print("\nSIMULATOR SANITY CHECKS PASSED")
