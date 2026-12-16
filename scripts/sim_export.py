"""Write a simulated data set to .npy files (for the MATLAB cross-check, for sharing, or for
the numpy baselines).

    python scripts/sim_export.py --preset fr4_200g --rop -6 -4 -2 --symbols 100000 --out ../data/sim/fr4_200g
    python scripts/sim_export.py --preset fr4_200g --set xtalk.optical_db=-20 --rop -4 --clean

Per received power: rop<P>_x.npy [lanes, 2*N] float32 (ADC output, 2 samples/symbol, symbol units),
rop<P>_symbols.npy [lanes, N] int8 (0..3, Gray table as Phase 1), optional rop<P>_x_clean.npy,
and meta.json with the full simulator configuration, seed and delays.
"""
import argparse, json, sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p2eq.sim import Link, load_link_config           # noqa: E402


def parse_sets(items):
    """['xtalk.optical_db=-20', ...] -> nested dict."""
    out = {}
    for it in items:
        key, val = it.split("=", 1)
        d = out
        *head, last = key.split(".")
        for h in head:
            d = d.setdefault(h, {})
        d[last] = yaml.safe_load(val)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="fr4_200g")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--rop", nargs="+", type=float, default=[-6.0, -4.0])
    ap.add_argument("--symbols", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--clean", action="store_true", help="also save the noiseless output")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = load_link_config(a.preset, parse_sets(a.set))
    link = Link(cfg)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, rop in enumerate(a.rop):
        o = link.simulate(a.symbols, rop, seed=[a.seed, i], return_clean=a.clean)
        tag = f"rop{rop:+.1f}"
        np.save(out / f"{tag}_x.npy", o["x"][0])
        np.save(out / f"{tag}_symbols.npy", o["symbols"][0].astype(np.int8))
        if a.clean:
            np.save(out / f"{tag}_x_clean.npy", o["x_clean"][0])
        print(f"{tag}: x {o['x'][0].shape}")
    (out / "meta.json").write_text(json.dumps({"preset": a.preset, "overrides": a.set, "config": asdict(cfg),
                                                "seed": a.seed, "rop_dbm": a.rop, "symbols": a.symbols,
                                                "delays_samples": link.delays.tolist(), "guard": link.guard}, indent=1))
    print("written to", out)


if __name__ == "__main__":
    main()
