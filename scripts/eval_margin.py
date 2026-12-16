"""Re-test trained windowed models (BiMamba, BiLSTM) with smaller inference margins. No retraining.

At test time a windowed model runs on windows of crop.len symbols, keeps the centre and drops
`margin` symbols at each end (p2eq.train.infer). Training used margin 767, so the window overhead
is crop / (crop - 2 margin) = 4096 / 2562 = 1.60x the per-symbol complexity. The margin is not
part of the weights: it only decides which outputs are kept, so the same checkpoint can be
re-tested with any margin. This script does that on exactly the same test waveforms as the
original test (same seeds, same scored symbols: the scoring edge stays at the training margin),
and checks that margin 767 reproduces the stored results.

    python scripts/eval_margin.py --configs bimamba_1 bilstm_1_m ...   # downloads runs from S3
    python scripts/eval_margin.py --run-dirs results/<run> ...          # runs already on disk

Run names looked up in S3: results/dc_<config>_<scenario>_final_s<seed>_*  (latest one).
Writes results/margin/<run>.json and prints a sensitivity table per margin.
"""
import argparse, copy, json, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from p2eq.models import build_model                                     # noqa: E402
from p2eq.sim.dataset import make_link, test_segment                    # noqa: E402
from p2eq.train import predict_segment                                  # noqa: E402
from p2eq.train_sim import decide_errors, io_channels, sensitivity      # noqa: E402
from p2eq.utils import to_jsonable                                      # noqa: E402

THR = ("KP4+inner 4.85e-3", "KP4 2.4e-4")


def fetch(name, dst):
    """Download best.pt + results.json of the latest S3 run whose directory starts with name_."""
    from s3 import client
    s3 = client()
    keys = [k for k, _ in s3.keys(f"results/{name}_") if k.endswith(("best.pt", "results.json"))]
    runs = sorted({k.split("/")[1] for k in keys})
    if not runs:
        print(f"SKIP {name}: not found in S3", flush=True)
        return None
    run = runs[-1]
    for f in ("best.pt", "results.json"):
        out = dst / run / f
        out.parent.mkdir(parents=True, exist_ok=True)
        s3.download(f"results/{run}/{f}", out)
    return dst / run


@torch.inference_mode()
def eval_run(run_dir, margins, device):
    ck = torch.load(run_dir / "best.pt", map_location=device)
    cfg = ck["cfg"]
    old = json.loads((run_dir / "results.json").read_text())
    if cfg["eval"].get("infer", "full") != "windowed":
        print(f"SKIP {run_dir.name}: not a windowed model", flush=True)
        return None
    link = make_link(cfg["data"].get("sim"))
    if list(map(float, link.delays)) != list(map(float, old["delays"])):
        print(f"WARNING {run_dir.name}: lane delays differ from the training run", flush=True)
    L = link.cfg.n_lanes
    cin, cout = io_channels(cfg, L)
    model = build_model(cfg["model"], cin, cout).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    alpha = None if ck.get("alpha") is None else np.asarray(ck["alpha"], dtype=np.float64)

    crop, edge = cfg["crop"]["len"], cfg["crop"]["margin"]      # edge: scored symbols as in training
    ev = cfg["eval"]
    rops, draws, n = ev["rops"], ev.get("noise_seeds", 1), ev.get("symbols", 40000)
    pcfg = {}
    for m in margins:
        assert 0 <= m and crop - 2 * m > 0, f"margin {m} too large for crop {crop}"
        pcfg[m] = copy.deepcopy(cfg)
        pcfg[m]["crop"]["margin"] = m
    e = {m: {r: np.zeros(L, np.int64) for r in rops} for m in margins}
    b = {m: {r: np.zeros(L, np.int64) for r in rops} for m in margins}
    t0 = time.time()
    for r in rops:
        for k in range(draws):
            x, lv = test_segment(link, r, k, n, edge)                   # identical waveform to the test
            t = lv[:, edge:edge + n]
            for m in margins:
                y = predict_segment(model, x, pcfg[m], device)[:, edge:edge + n]
                for c in range(L):
                    ee, bb = decide_errors(y[c], t[c], alpha)
                    e[m][r][c] += ee; b[m][r][c] += bb
    out = {"run": run_dir.name, "name": cfg["name"], "crop": crop, "train_margin": edge,
           "symbols": n, "noise_seeds": draws, "seconds": time.time() - t0, "margins": {}}
    for m in margins:
        per_rop = {str(r): {"ber": float(e[m][r].sum() / b[m][r].sum()), "errors": int(e[m][r].sum()),
                            "bits": int(b[m][r].sum()), "ber_per_lane": (e[m][r] / b[m][r]).tolist(),
                            "errors_per_lane": e[m][r].tolist()} for r in rops}
        out["margins"][str(m)] = {"overhead": crop / (crop - 2 * m), "per_rop": per_rop,
                                  "sensitivity": sensitivity(per_rop)}
    # reproduction check: the training margin must give the stored test errors
    ref = old["test"]["per_rop"]
    diff = [abs(out["margins"][str(edge)]["per_rop"][str(r)]["errors"] - ref[str(r)]["errors"])
            for r in rops if str(edge) in out["margins"] and str(r) in ref]
    out["reproduction_max_error_diff"] = max(diff) if diff else None
    return out


def show(o):
    s = lambda v: "  never" if v is None else f"{v:7.2f}"
    print(f"\n{o['run']}  ({o['seconds']:.0f} s; margin {o['train_margin']} reproduces the stored test "
          f"to within {o['reproduction_max_error_diff']} errors per point)")
    print(f"  margin  overhead   sens@4.85e-3  sens@2.4e-4   (dBm)")
    for m, v in o["margins"].items():
        sv = v["sensitivity"]
        print(f"  {int(m):6d}  {v['overhead']:7.2f}x  {s(sv[THR[0]]['overall'])}       {s(sv[THR[1]]['overall'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=[], help="e.g. bimamba_1 bilstm_1_m (looked up in S3)")
    ap.add_argument("--scenarios", nargs="*", default=["main", "eml", "eml-a1", "400g"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-dirs", nargs="*", default=[])
    ap.add_argument("--margins", nargs="*", type=int, default=[767, 384, 256, 128, 64, 32, 16, 0])
    ap.add_argument("--out", default="results/margin")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / a.out
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = [Path(p) for p in a.run_dirs]
    for c in a.configs:
        for st in a.scenarios:
            d = fetch(f"dc_{c}_{st}_final_s{a.seed}", ROOT / "runs")
            if d is not None:
                runs.append(d)
    print(f"{len(runs)} runs, margins {a.margins}, device {device}", flush=True)
    for d in runs:
        o = eval_run(d, a.margins, device)
        if o is None:
            continue
        (out_dir / f"{d.name}.json").write_text(json.dumps(to_jsonable(o), indent=1))
        show(o)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
