"""Calibration of the data-centre simulator against IEEE 802.3dj (validation check 10).

    python scripts/sim_calibrate.py                         # default preset, report only
    python scripts/sim_calibrate.py --preset fr4_200g --set rx.tia_noise_pa_rthz=30 --bw-scale 0.8 1.0

For a configuration it measures, with the IEEE-style reference receiver (15-tap T-spaced FFE):
  * receiver sensitivity: lowest received power (average and OMA, per lane) meeting each BER
    threshold, interpolated in log BER
  * transmitter penalty, a TDECQ-like number: sensitivity of the real transmitter minus that
    of an ideal transmitter (no DAC/driver/modulator bandwidth or quantization, linear
    modulator with the same extinction ratio), same receiver, at BER 2.4e-4
  * optionally the same for scaled component bandwidths (--bw-scale)
802.3dj targets (2 km, inner-code option): OMA sensitivity <= -3.6 dBm for TECQ < 1.3 dB,
TDECQ <= 2.8-3.4 dB. Writes results/sim_calibration_<time>.json.
"""
import argparse, datetime, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p2eq.dsp import bit_errors                          # noqa: E402
from p2eq.metrics import required_snr                    # noqa: E402
from p2eq.sim import Link, load_link_config              # noqa: E402
from p2eq.sim.config import _merge                       # noqa: E402
from p2eq.sim.equalizers import REFERENCE                # noqa: E402
from p2eq.utils import to_jsonable                       # noqa: E402

THRESHOLDS = {"KP4 2.4e-4": 2.4e-4, "KP4+inner 4.85e-3": 4.85e-3}


def parse_sets(items):
    import yaml
    out = {}
    for it in items:
        key, val = it.split("=", 1)
        d = out
        *head, last = key.split(".")
        for h in head:
            d = d.setdefault(h, {})
        d[last] = yaml.safe_load(val)
    return out


def ber_curve(link, rops, eq="ffe15", n_train=20000, n_test=40000, seed=1):
    """BER per lane and overall for each received power, with a reference equalizer."""
    cls, kw = REFERENCE[eq]
    out = []
    for i, r in enumerate(rops):
        tr = link.simulate(n_train, r, seed=[seed, i, 0])
        te = link.simulate(n_test, r, seed=[seed, i, 1])
        e = []
        for k in range(link.cfg.n_lanes):
            m = cls(**kw).fit(tr["x"][0, k:k + 1], tr["levels"][0, k].astype(np.float64),
                              np.arange(32, n_train - 32))
            idx = np.arange(32, n_test - 32)
            e.append(bit_errors(m.decide(te["x"][0, k:k + 1], idx), te["levels"][0, k, idx])[0] / (2 * len(idx)))
        out.append({"rop_dbm": r, "ber_per_lane": e, "ber": float(np.mean(e))})
    return out


def oma_ratio(link):
    """OMA / average power and ER from the modulator's settled (static) levels, the way
    OMA and ER are defined for a square-wave test pattern."""
    from p2eq.sim.blocks import static_levels
    st = static_levels(link.cfg.modulator)
    n = link.cfg.n_lanes
    return np.full(n, st["oma_over_avg"]), np.full(n, st["er_db"])


def ideal_transmitter(cfg, er_db):
    return _merge(cfg, {"tx": {"dac_enob": None, "dac_bw_ghz": None, "driver_bw_ghz": None, "tx_ffe": None},
                        "modulator": {"kind": "linear", "bw_ghz": None, "er_db": float(er_db)},
                        "laser": {"rin_db_hz": None}})


def scale_bw(cfg, k):
    s = lambda v: None if v is None else v * k
    return _merge(cfg, {"tx": {"dac_bw_ghz": s(cfg.tx.dac_bw_ghz), "driver_bw_ghz": s(cfg.tx.driver_bw_ghz)},
                        "modulator": {"bw_ghz": s(cfg.modulator.bw_ghz)},
                        "rx": {"tia_bw_ghz": s(cfg.rx.tia_bw_ghz), "adc_bw_ghz": s(cfg.rx.adc_bw_ghz)}})


def sensitivities(curve, ratio_db):
    rops = [p["rop_dbm"] for p in curve]
    res = {}
    for name, thr in THRESHOLDS.items():
        avg = required_snr(rops, [p["ber"] for p in curve], thr)
        res[name] = {"avg_dbm": avg, "oma_dbm": None if avg is None else avg + ratio_db}
    return res


def calibrate(cfg, rops, eq="ffe15"):
    link = Link(cfg)
    ratio, er_db = oma_ratio(link)
    ratio_db = float(10 * np.log10(ratio.mean()))
    real = ber_curve(link, rops, eq)
    ideal = ber_curve(Link(ideal_transmitter(cfg, er_db.mean())), rops, eq)
    s_real, s_ideal = sensitivities(real, ratio_db), sensitivities(ideal, ratio_db)
    pen = None
    a, b = s_real["KP4 2.4e-4"]["avg_dbm"], s_ideal["KP4 2.4e-4"]["avg_dbm"]
    if a is not None and b is not None:
        pen = a - b
    return {"er_db": er_db.tolist(), "oma_over_avg_db": ratio_db, "curve": real, "curve_ideal_tx": ideal,
            "sensitivity": s_real, "sensitivity_ideal_tx": s_ideal, "tx_penalty_db": pen}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="fr4_200g")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--rops", nargs="+", type=float, default=[-12, -10, -8, -7, -6, -5, -4, -3, -2, 0])
    ap.add_argument("--bw-scale", nargs="*", type=float, default=[1.0])
    ap.add_argument("--eq", default="ffe15", choices=sorted(REFERENCE))
    a = ap.parse_args()
    base = load_link_config(a.preset, parse_sets(a.set))
    report = {"preset": a.preset, "overrides": a.set, "eq": a.eq, "runs": {}}
    print(f"{'bw x':>5s} {'ER dB':>6s} | {'sens 4.85e-3 avg/OMA':>22s} | {'sens 2.4e-4 avg/OMA':>21s} | "
          f"{'ideal-Tx 2.4e-4 OMA':>19s} | {'Tx penalty':>10s}")
    for k in a.bw_scale:
        r = calibrate(scale_bw(base, k), a.rops, a.eq)
        report["runs"][str(k)] = r
        f = lambda d: "  n/a " if d["avg_dbm"] is None else f"{d['avg_dbm']:6.2f}/{d['oma_dbm']:6.2f}"
        pen = "n/a" if r["tx_penalty_db"] is None else f"{r['tx_penalty_db']:.2f} dB"
        print(f"{k:5.2f} {np.mean(r['er_db']):6.2f} | {f(r['sensitivity']['KP4+inner 4.85e-3']):>22s} | "
              f"{f(r['sensitivity']['KP4 2.4e-4']):>21s} | {f(r['sensitivity_ideal_tx']['KP4 2.4e-4']):>19s} | {pen:>10s}",
              flush=True)
    out = ROOT / "results" / f"sim_calibration_{datetime.datetime.now():%Y%m%d-%H%M%S}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(to_jsonable(report), indent=1))
    print("->", out)


if __name__ == "__main__":
    main()
