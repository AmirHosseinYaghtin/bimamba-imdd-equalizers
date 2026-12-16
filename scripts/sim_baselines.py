"""Reference and least-squares baselines on the simulated data-centre link (numpy, CPU).

    python scripts/sim_baselines.py --baseline ffe15_mlse1 [--config configs/dc/base.yaml] [--set ...]
    python scripts/sim_baselines.py --baseline all

Baselines: ffe5, ffe15 (IEEE-style T-spaced reference FFEs), ffe15_dfe2, ffe15_mlse1
(FFE + 1-tap MLSE), volterra (Phase 2 spec, single lane), mimo_ffe_3 (lane + neighbours),
mimo_ffe (all lanes, T/2-spaced LS), and the joint classical references mimo3_ffe15 (15 T-spaced
taps on the lane and its neighbours), mimo3_ffe15_mlse1 and mimoall_ffe15_mlse1 (MIMO-FFE shaped
to 1 + alpha D, then the 4-state Viterbi detector). One equalizer per lane and per received power, trained on --train-symbols
at that power; scored on exactly the test segments the networks use (same seeds, same margins).
Writes results/dcbaseline_<name>_<preset>_<time>/results.json (same layout as network runs).
"""
import argparse, datetime, json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p2eq.dsp import bit_errors                                      # noqa: E402
from p2eq.metrics import nmse_db                                      # noqa: E402
from p2eq.models.linear import BASELINES, LSEqualizer                 # noqa: E402
from p2eq.sim.dataset import make_link, test_segment, train_segment   # noqa: E402
from p2eq.sim.equalizers import FFE, REFERENCE, lane_shifts, reference_rows  # noqa: E402
from p2eq.utils import load_config, to_jsonable                       # noqa: E402

LS = {"volterra": "volterra", "mimo_ffe_3": "mimo_ffe_3", "mimo_ffe": "mimo_ffe"}
ALL = sorted(REFERENCE) + sorted(LS)
THRESHOLDS = {"KP4+inner 4.85e-3": 4.85e-3, "KP4 2.4e-4": 2.4e-4}     # same as p2eq.train_sim (torch-free here)


def sensitivity(per_rop):
    from p2eq.metrics import required_snr
    keys = sorted(per_rop, key=float); rops = [float(k) for k in keys]
    L = len(per_rop[keys[0]]["ber_per_lane"])
    return {n: {"overall": required_snr(rops, [per_rop[k]["ber"] for k in keys], t),
                "per_lane": [required_snr(rops, [per_rop[k]["ber_per_lane"][c] for k in keys], t) for c in range(L)]}
            for n, t in THRESHOLDS.items()}


def make_eq(name, lane, n_lanes, link=None):
    """-> (equalizer, input rows, mults/symbol function). MIMO references get their neighbour
    windows aligned to the output lane's sampling time (lane_shifts)."""
    if name in REFERENCE:
        cls, kw = REFERENCE[name]
        eq, rows = cls(**kw), reference_rows(name, lane, n_lanes)
        if len(rows) > 1 and link is not None:
            ffe = eq if isinstance(eq, FFE) else eq.ffe
            ffe.shifts = lane_shifts(link.delays, lane, rows, link.cfg.signal.sps, link.cfg.signal.out_sps)
        return eq, rows, "decide"
    rows_kind, spec = BASELINES[LS[name]]
    spec = dict(spec)
    if rows_kind == "self":
        return LSEqualizer(0, spec), [lane], "predict"
    for key in ("neighbours", "cross_rows"):
        if spec.get(key) == "adjacent":
            spec[key] = [r for r in (lane - 1, lane + 1) if 0 <= r < n_lanes]
    return LSEqualizer(lane, spec), list(range(n_lanes)), "predict"


def run(name, cfg, n_train, seeds):
    link = make_link(cfg["data"].get("sim"))
    L, edge = link.cfg.n_lanes, cfg["crop"]["margin"]
    n = cfg["eval"].get("symbols", 40000)
    res, t0, mults = {}, time.time(), None
    for rop in cfg["eval"]["rops"]:
        xtr, ltr = train_segment(link, rop, n_train)
        eqs = []
        for c in range(L):
            eq, rows, how = make_eq(name, c, L, link)
            eq.fit(xtr[rows].astype(np.float64), ltr[c].astype(np.float64), np.arange(64, n_train - 64))
            eqs.append((eq, rows, how))
            mults = eq.mults_per_symbol() if how == "predict" else eq.mults_per_symbol(len(rows))
        e = np.zeros(L, dtype=np.int64); b = np.zeros(L, dtype=np.int64); outs, tgts = [], []
        for k in range(seeds):
            x, lv = test_segment(link, rop, k, n, edge)
            idx = np.arange(edge, edge + n)
            for c, (eq, rows, how) in enumerate(eqs):
                y = getattr(eq, how)(x[rows].astype(np.float64), idx)
                ec, bc = bit_errors(y, lv[c, idx]); e[c] += ec; b[c] += bc
                outs.append(y); tgts.append(lv[c, idx])
        res[str(rop)] = {"ber": float(e.sum() / b.sum()), "errors": int(e.sum()), "bits": int(b.sum()),
                         "ber_per_lane": (e / b).tolist(), "errors_per_lane": e.tolist(),
                         "nmse_db": nmse_db(np.concatenate(outs), np.concatenate(tgts))}
        print(f"{name} ROP {rop:+5.1f} dBm | BER {res[str(rop)]['ber']:.3e} | per lane "
              + " ".join(f"{v:.1e}" for v in res[str(rop)]["ber_per_lane"]) + f" | {time.time() - t0:.0f}s", flush=True)
    return {"per_rop": res, "sensitivity": sensitivity(res)}, mults, link


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True, nargs="+", choices=ALL + ["all"],
                    help="one or more baselines, or all")
    ap.add_argument("--config", default=str(ROOT / "configs/dc/base.yaml"))
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. data.sim.set.xtalk.optical_db=-20")
    ap.add_argument("--train-symbols", type=int, default=40000)
    ap.add_argument("--seeds", type=int, default=None, help="noise draws (default: eval.noise_seeds)")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    seeds = a.seeds or cfg["eval"].get("noise_seeds", 1)
    for name in (ALL if "all" in a.baseline else a.baseline):
        test, mults, link = run(name, cfg, a.train_symbols, seeds)
        preset = (cfg["data"].get("sim") or {}).get("preset", "fr4_200g")
        out = ROOT / "results" / f"dcbaseline_{name}_{preset}_{datetime.datetime.now():%Y%m%d-%H%M%S}"
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(json.dumps(to_jsonable(
            {"name": f"dcbaseline_{name}", "cfg": cfg, "mults_per_symbol": mults, "train_symbols": a.train_symbols,
             "test": test, "simulator": link.cfg.to_dict()}), indent=1))
        print("sensitivity:", {k: v["overall"] for k, v in test["sensitivity"].items()}, "->", out)


if __name__ == "__main__":
    main()
