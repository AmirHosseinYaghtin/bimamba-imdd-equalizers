"""Training loop and evaluation (Stage 3, sections 5-8). Generalises the Phase 1 loop:
MSE on levels masked to the crop centre, Adam (no weight decay), ReduceLROnPlateau on
validation BER, early stopping and best checkpoint on validation BER. Differences: a
fixed step budget instead of epochs, fresh noise per crop, gradient clipping, and the
same fixed validation noise for every model."""
import json, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from .complexity import count
from .data import CropSampler, Record, gather_rows, io_rows
from .metrics import (FEC, ber_counts, fit_gaussian, gaussian_llr, gmi_from_llr, nmse_db,
                      required_snr)
from .models import build_model
from .utils import Logger, git_commit, seed_everything, to_jsonable

VAL_SEED = 20261021          # identical validation noise for every model and every run
TEST_SEED = 777


class TorchCrops(Dataset):
    def __init__(self, sampler):
        self.s = sampler

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        x, y, snr = self.s.get(i)
        return torch.from_numpy(x), torch.from_numpy(y)


def channels_in_out(cfg, C):
    mode, r = cfg["io"]["mode"], cfg["io"].get("radius", 1)
    i, o = io_rows(mode, 0, C, r)
    return len(i), len(o)


# ------------------------------------------------------------------ inference
@torch.no_grad()
def infer(model, x, how, crop, margin, device, batch=8):
    """x: [C_in, 2n] numpy -> [C_out, n] numpy. 'full': one pass (TCNN, Phase 1);
    'windowed': crop-length windows at stride crop - 2*margin, keep each centre."""
    model.eval()
    n = x.shape[1] // 2
    if how == "full" or n <= crop:
        return model(torch.from_numpy(x)[None].to(device)).squeeze(0).cpu().numpy()
    step = crop - 2 * margin
    starts = list(range(0, n - crop + 1, step))
    if starts[-1] != n - crop:
        starts.append(n - crop)
    out = None
    filled_to = 0
    for k in range(0, len(starts), batch):
        ss = starts[k:k + batch]
        xb = torch.stack([torch.from_numpy(x[:, 2 * s:2 * (s + crop)]) for s in ss]).to(device)
        yb = model(xb).cpu().numpy()
        if out is None:
            out = np.zeros((yb.shape[1], n), dtype=np.float32)
        for s, y in zip(ss, yb):
            lo = 0 if s == 0 else max(s + margin, filled_to)      # keep centres; edges from first/last
            hi = n if s == n - crop else s + crop - margin
            out[:, lo:hi] = y[:, lo - s:hi - s]
            filled_to = hi
    return out


def predict_segment(model, rx2_all, cfg, device):
    """Equalize every output channel of one segment. rx2_all: [C, 2n] -> [C, n]."""
    C = rx2_all.shape[0]
    mode, r = cfg["io"]["mode"], cfg["io"].get("radius", 1)
    how, crop, margin = cfg["eval"]["infer"], cfg["crop"]["len"], cfg["crop"]["margin"]
    if mode == "joint":
        return infer(model, rx2_all, how, crop, margin, device)
    out = np.zeros((C, rx2_all.shape[1] // 2), dtype=np.float32)
    for c in range(C):
        i_rows, _ = io_rows(mode, c, C, r)
        out[c] = infer(model, gather_rows(rx2_all, i_rows), how, crop, margin, device)[0]
    return out


def evaluate(model, rec, span, snrs, seeds, cfg, device, gauss=None, edge=None):
    """BER / NMSE / GMI per SNR, per channel and overall, on symbols [span), dropping
    `edge` symbols at each end (no full context). gauss: per-SNR Gaussian fits for the
    LLRs (from validation); fitted on this span when None (validation use only)."""
    edge = cfg["crop"]["margin"] if edge is None else edge
    a, b = span
    lev = rec.levels[a + edge:b - edge].T                                  # [C, n]
    res, fits = {}, {}
    for snr in snrs:
        per_ch_e = np.zeros(rec.C, dtype=np.int64); per_ch_b = np.zeros(rec.C, dtype=np.int64)
        ys = []
        for k in range(seeds):
            rx2 = rec.segment(span, snr, [TEST_SEED, int(round(10 * snr)), k])
            y = predict_segment(model, rx2, cfg, device)[:, edge:(b - a) - edge]
            ys.append(y)
            for c in range(rec.C):
                bc = ber_counts(y[c], lev[c]); per_ch_e[c] += bc["errors"]; per_ch_b[c] += bc["bits"]
        Y = np.concatenate(ys, 1); Lv = np.concatenate([lev] * seeds, 1)
        g = fit_gaussian(Y.ravel(), Lv.ravel()) if gauss is None else gauss[str(snr)]
        fits[str(snr)] = g
        res[str(snr)] = {
            "ber": float(per_ch_e.sum() / per_ch_b.sum()), "errors": int(per_ch_e.sum()),
            "bits": int(per_ch_b.sum()),
            "ber_per_channel": (per_ch_e / per_ch_b).tolist(),
            "errors_per_channel": per_ch_e.tolist(),
            "nmse_db": nmse_db(Y, Lv),
            "gmi": gmi_from_llr(gaussian_llr(Y.ravel(), g), Lv.ravel()),
        }
    summary = {}
    for name, thr in FEC.items():
        summary[name] = required_snr([float(s) for s in snrs], [res[str(s)]["ber"] for s in snrs], thr)
    return {"per_snr": res, "required_snr": summary, "gauss": fits}


# ------------------------------------------------------------------ training
def validate(model, val_loader, margin, device):
    model.eval()
    mse, err, bits = 0.0, 0, 0
    with torch.no_grad():
        for x, y in val_loader:
            p = model(x.to(device))[:, :, margin:-margin].cpu().numpy()
            t = y[:, :, margin:-margin].numpy()
            mse += float(((p - t) ** 2).sum()); bc = ber_counts(p, t)
            err += bc["errors"]; bits += bc["bits"]
    model.train()
    return mse / (bits / 2), err / bits


def run(cfg, out_dir, seed, device=None):
    out_dir = Path(out_dir)
    log = Logger(out_dir / "log.txt")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg["train"].get("tf32", False))
    torch.backends.cudnn.allow_tf32 = bool(cfg["train"].get("tf32", False))
    seed_everything(seed)

    d, cr, tr_cfg = cfg["data"], cfg["crop"], cfg["train"]
    rec = Record(d["packed"], d.get("variant", "TX_CD_SPM_XPM"), d.get("splits", "default"))
    mode, radius = cfg["io"]["mode"], cfg["io"].get("radius", 1)
    chans = cfg["io"].get("channels")
    margin = cr["margin"]
    tr_span = rec.splits["train"]
    if d.get("train_symbols"):              # learning-curve runs: use only the first N training symbols
        tr_span = (tr_span[0], min(tr_span[1], tr_span[0] + int(d["train_symbols"])))
    train_samplers = [CropSampler(rec, tr_span, cr["len"], cr["stride"], mode, radius, chans,
                                  snr_range=tuple(d["snr_train"]), seed=seed)]
    # Extra training records (other symbol seeds, e.g. seed 3): used WHOLE for training, since the
    # validation and development-test segments come from the main record only. Their noise level
    # uses the main record's power reference, so an SNR means the same everywhere.
    for j, extra in enumerate(d.get("extra_train") or [], start=1):
        r2 = Record(extra, d.get("variant", "TX_CD_SPM_XPM"), "test_only")
        r2.set_power(rec.power)
        train_samplers.append(CropSampler(r2, (0, r2.N), cr["len"], cr["stride"], mode, radius, chans,
                                          snr_range=tuple(d["snr_train"]), seed=seed * 1000 + j))
    val_s = CropSampler(rec, rec.splits["val"], cr["len"], cr["len"] - 2 * margin, mode, radius, chans,
                        snr_list=d["snr_val"], seed=VAL_SEED)
    nw = tr_cfg.get("num_workers", 2)
    val_loader = DataLoader(TorchCrops(val_s), batch_size=tr_cfg["batch"], shuffle=False, num_workers=nw)

    cin, cout = channels_in_out(cfg, rec.C)
    model = build_model(cfg["model"], cin, cout).to(device)
    cx = count(model, cin, cout)
    log(f"config {cfg['name']} seed {seed} device {device}")
    log(f"data {rec.dir.name} / {rec.variant}  splits {rec.splits}  noise power ref {np.round(rec.power, 4).tolist()}")
    n_train = sum(len(t) for t in train_samplers)
    log(f"io {mode} (in {cin}, out {cout})  train span {tr_span} + extra {[str(t.rec.dir.name) for t in train_samplers[1:]]}"
        f"  train symbols {sum(t.items[-1][0] + cr['len'] - t.items[0][0] for t in train_samplers):,}"
        f"  train items {n_train}  val items {len(val_s)}")
    if cfg["model"]["name"] == "bimamba":
        from .models.bimamba import selective_scan_fn
        log("BiMamba scan:", "mamba-ssm CUDA kernel" if (selective_scan_fn is not None and device == "cuda")
            else "pure-PyTorch reference (slow; install mamba-ssm for real runs)")
    log(f"params {cx['params']:,}  real mults/symbol {cx['mults_per_symbol']:,.0f}  "
        f"receptive field {getattr(model, 'receptive_field', None)}")

    opt = torch.optim.Adam(model.parameters(), lr=float(tr_cfg["lr"]),
                           weight_decay=float(tr_cfg.get("weight_decay", 0.0)))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.1, patience=tr_cfg.get("sched_patience", 8))
    loss_fn = nn.MSELoss()
    max_steps, eval_every = tr_cfg["max_steps"], tr_cfg["eval_every"]
    clip = tr_cfg.get("grad_clip", 1.0)
    best, best_step, bad = math.inf, 0, 0
    curves = {"step": [], "train_mse": [], "val_mse": [], "val_ber": [], "lr": []}
    step, epoch, run_loss, run_n, t0 = 0, 0, 0.0, 0, time.time()
    model.train()
    done = False
    while not done:
        for t in train_samplers:
            t.epoch = epoch                         # fresh noise each pass, reproducible
        loader = DataLoader(ConcatDataset([TorchCrops(t) for t in train_samplers]), batch_size=tr_cfg["batch"], shuffle=True,
                            num_workers=nw, drop_last=True,
                            generator=torch.Generator().manual_seed(seed * 1000 + epoch))
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x)[:, :, margin:-margin], y[:, :, margin:-margin])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if clip:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            run_loss += loss.item(); run_n += 1; step += 1
            if step % eval_every == 0 or step == max_steps:
                vm, vb = validate(model, val_loader, margin, device)
                sched.step(vb)
                lr = opt.param_groups[0]["lr"]
                for k, v in zip(curves, (step, run_loss / run_n, vm, vb, lr)):
                    curves[k].append(v)
                log(f"step {step}/{max_steps} | train MSE {run_loss / run_n:.4e} | val MSE {vm:.4e} | "
                    f"val BER {vb:.3e} | lr {lr:.1e} | {time.time() - t0:.0f}s")
                run_loss, run_n = 0.0, 0
                if vb < best:
                    best, best_step, bad = vb, step, 0
                    torch.save({"model": model.state_dict(), "cfg": cfg, "step": step}, out_dir / "best.pt")
                else:
                    bad += 1
                if bad >= tr_cfg.get("early_stop_patience", 20) or step >= max_steps:
                    done = True
                    break
        epoch += 1
    log(f"best val BER {best:.3e} at step {best_step}; training time {time.time() - t0:.0f}s")

    # ---------------------------------------------------------- final evaluation
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device)["model"])
    ev = cfg["eval"]
    val_eval = evaluate(model, rec, rec.splits["val"], ev["snrs"], 1, cfg, device)
    test_eval = evaluate(model, rec, rec.splits["test"], ev["snrs"], ev.get("noise_seeds", 1), cfg,
                         device, gauss=val_eval["gauss"])
    for s in ev["snrs"]:
        r = test_eval["per_snr"][str(s)]
        log(f"test SNR {s:5.1f} dB | BER {r['ber']:.3e} ({r['errors']} errors / {r['bits']:,} bits) | "
            f"GMI {r['gmi']:.4f} | NMSE {r['nmse_db']:.2f} dB")
    log("required SNR:", test_eval["required_snr"])
    results = {"name": cfg["name"], "seed": seed, "cfg": cfg, "complexity": cx,
               "best_val_ber": best, "best_step": best_step, "curves": curves,
               "val": val_eval, "test": test_eval, "power_ref": rec.power,
               "data_meta": {"dir": str(rec.dir), "sha256": {k: v.get("sha256") for k, v in rec.meta["files"].items()}},
               "git": git_commit(Path(__file__).resolve().parents[1])}
    (out_dir / "results.json").write_text(json.dumps(to_jsonable(results), indent=1))
    return results
