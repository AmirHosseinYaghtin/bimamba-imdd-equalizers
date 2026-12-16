"""Training and evaluation on the simulated data-centre link (configs/dc/*.yaml, data.source: sim).

Same loop as p2eq/train.py (MSE on levels on the crop centre, Adam, ReduceLROnPlateau on the
validation BER, early stopping, best checkpoint), with these differences:
  * every step draws NEW crops from the simulator on the GPU (no epochs, no overfitting to a
    fixed record); received power is uniform per crop and lane over data.rop_train
  * validation: fixed crops at data.rop_val (numpy, fixed seeds)
  * test: BER per lane and overall at every received power in eval.rops, on long fixed segments
    (eval.symbols per lane per noise draw, eval.noise_seeds draws), identical for every model and
    for the baselines; sensitivity = lowest received power meeting each FEC threshold
  * train.target = levels (default: the network outputs the PAM-4 levels, hard decisions) or
    pr1 / pr2 ("network + MLSE": the network is trained to the partial-response target
    s[n] + a_1 s[n-1] (+ a_2 s[n-2]) with the a_k learned jointly, the monic MMSE target design,
    and validation / test decode its output with the same Viterbi detector as the classical
    FFE + MLSE and Volterra + MLSE receivers, p2eq.sim.equalizers.viterbi)
  * train.early_stop_metric = ber (default) or mse: what early stopping follows (2026-11-12)
  * train.sched_metric = ber (default) or mse: what ReduceLROnPlateau follows. The validation BER
    is noisy (about 27k symbols), so with `ber` the learning rate of small models was cut to
    ~1e-6 within a few thousand steps; the best checkpoint is always chosen on validation BER
"""
import json, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .complexity import count
from .dsp import bit_errors
from .metrics import ber_counts, nmse_db, required_snr
from .models import build_model
from .sim.equalizers import viterbi
from .sim.dataset import (TEST_SEED, TrainStream, fixed_crops, gather_inputs, items_for, make_link,
                          test_segment)
from .train import predict_segment
from .utils import Logger, git_commit, seed_everything, to_jsonable

THRESHOLDS = {"KP4+inner 4.85e-3": 4.85e-3, "KP4 2.4e-4": 2.4e-4}


def io_channels(cfg, n_lanes):
    i, o = items_for(cfg["io"]["mode"], n_lanes, cfg["io"].get("radius", 1))[0]
    return len(i), len(o)


def pr_mem(cfg):
    """Partial-response memory of the training target: 0 (levels), 1 (pr1) or 2 (pr2)."""
    t = cfg["train"].get("target", "levels")
    if t not in ("levels", "pr1", "pr2"):
        raise ValueError(f"train.target must be levels, pr1 or pr2, not {t!r}")
    return 0 if t == "levels" else int(t[2])


def pr_target(y, alpha):
    """y [..., n] levels (torch or numpy) -> s[n] + sum_k alpha_k s[n-k] (zeros before the start)."""
    t = y
    for k in range(1, len(alpha) + 1):
        if isinstance(y, np.ndarray):
            prev = np.concatenate([np.zeros_like(y[..., :k]), y[..., :-k]], -1)
        else:
            prev = torch.cat([torch.zeros_like(y[..., :k]), y[..., :-k]], -1)
        t = t + alpha[k - 1] * prev
    return t


def decide_errors(p, t, alpha):
    """(bit errors, bits) of soft outputs p against true levels t, both [..., n] numpy: hard
    decisions, or with alpha (network + MLSE) the Viterbi detector on each row."""
    if alpha is None or len(alpha) == 0:
        return bit_errors(p, t)
    rows_p, rows_t = p.reshape(-1, p.shape[-1]), t.reshape(-1, t.shape[-1])
    e = b = 0
    for pr, tr in zip(rows_p, rows_t):
        ee, bb = bit_errors(viterbi(pr, alpha), tr)
        e += ee; b += bb
    return e, b


def validate(model, val, items, margin, device, alpha=None):
    model.eval()
    mse, err, bits = 0.0, 0, 0
    with torch.no_grad():
        for _, o in val:
            x, y = gather_inputs(o["x"], o["levels"], items)
            p = model(torch.from_numpy(x).to(device))[:, :, margin:-margin].cpu().numpy()
            t = y[:, :, margin:-margin]
            tgt = t if alpha is None else pr_target(y, alpha)[:, :, margin:-margin]
            mse += float(((p - tgt) ** 2).sum())
            e, b = decide_errors(p, t, alpha)
            err += e; bits += b
    model.train()
    return mse / (bits / 2), err / bits


def evaluate_sim(model, link, cfg, device, rops=None, seeds=None, n_symbols=None, alpha=None):
    """BER per received power (per lane + overall) on the fixed test segments; with alpha
    (network + MLSE) each lane's output is decoded by the Viterbi detector."""
    ev = cfg["eval"]
    rops = ev["rops"] if rops is None else rops
    seeds = ev.get("noise_seeds", 1) if seeds is None else seeds
    n = ev.get("symbols", 40000) if n_symbols is None else n_symbols
    edge = cfg["crop"]["margin"]
    L = link.cfg.n_lanes
    res = {}
    for rop in rops:
        e = np.zeros(L, dtype=np.int64); b = np.zeros(L, dtype=np.int64); ys, ls = [], []
        for k in range(seeds):
            x, lv = test_segment(link, rop, k, n, edge)
            y = predict_segment(model, x, cfg, device)[:, edge:edge + n]
            t = lv[:, edge:edge + n]
            for c in range(L):
                ee, bb = decide_errors(y[c], t[c], alpha); e[c] += ee; b[c] += bb
            ys.append(y); ls.append(t if alpha is None else pr_target(lv, alpha)[:, edge:edge + n])
        res[str(rop)] = {"ber": float(e.sum() / b.sum()), "errors": int(e.sum()), "bits": int(b.sum()),
                         "ber_per_lane": (e / b).tolist(), "errors_per_lane": e.tolist(),
                         "nmse_db": nmse_db(np.concatenate(ys, 1), np.concatenate(ls, 1))}
    return {"per_rop": res, "sensitivity": sensitivity(res)}


def sensitivity(per_rop):
    """Lowest received power (dBm) meeting each threshold, overall and per lane (None = never)."""
    keys = sorted(per_rop, key=float)
    rops = [float(k) for k in keys]
    L = len(per_rop[keys[0]]["ber_per_lane"])
    out = {}
    for name, thr in THRESHOLDS.items():
        out[name] = {
            "overall": required_snr(rops, [per_rop[k]["ber"] for k in keys], thr),
            "per_lane": [required_snr(rops, [per_rop[k]["ber_per_lane"][c] for k in keys], thr) for c in range(L)],
        }
    return out


def run_sim(cfg, out_dir, seed, device=None):
    out_dir = Path(out_dir)
    log = Logger(out_dir / "log.txt")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg["train"].get("tf32", False))
    torch.backends.cudnn.allow_tf32 = bool(cfg["train"].get("tf32", False))
    seed_everything(seed)
    d, cr, tr_cfg = cfg["data"], cfg["crop"], cfg["train"]
    margin = cr["margin"]

    link_np = make_link(d.get("sim"))                                   # validation / test (numpy)
    link_tr = make_link(d.get("sim"), backend="torch", device=device)   # training (GPU)
    link_tr.delays = link_np.delays                                     # same clock phase everywhere
    L = link_np.cfg.n_lanes
    stream = TrainStream(link_tr, cfg, seed)
    items = stream.items
    val = fixed_crops(link_np, d["rop_val"], d.get("val_crops", 4), cr["len"])

    cin, cout = io_channels(cfg, L)
    model = build_model(cfg["model"], cin, cout).to(device)
    cx = count(model, cin, cout)
    mem = pr_mem(cfg)
    alpha_t = torch.zeros(mem, device=device, requires_grad=True) if mem else None   # learned PR target
    if mem:
        cx = dict(cx, mults_per_symbol=cx["mults_per_symbol"] + 4 ** (mem + 1), mlse_states=4 ** mem)
    log(f"config {cfg['name']} seed {seed} device {device}")
    log(f"simulator {d.get('sim')}  lanes {L}  baud {link_np.cfg.signal.baud / 1e9:.4g} GBd  guard {link_np.guard}"
        f"  delays {link_np.delays.tolist()}")
    log(f"io {cfg['io']['mode']} (in {cin}, out {cout})  items/crop {len(items)}  crops/step {stream.crops}"
        f"  ROP train {d['rop_train']} dBm  val {d['rop_val']} dBm")
    if cfg["model"]["name"] == "bimamba":
        from .models.bimamba import selective_scan_fn
        log("BiMamba scan:", "mamba-ssm CUDA kernel" if (selective_scan_fn is not None and device == "cuda")
            else "pure-PyTorch reference (slow; install mamba-ssm for real runs)")
    log(f"params {cx['params']:,}  real mults/symbol {cx['mults_per_symbol']:,.0f}  "
        f"receptive field {getattr(model, 'receptive_field', None)}")
    sched_metric = tr_cfg.get("sched_metric", "ber")
    es_metric, es_best = tr_cfg.get("early_stop_metric", "ber"), math.inf
    log(f"target {tr_cfg.get('target', 'levels')}"
        + (f" (network + {mem}-tap MLSE, {4 ** mem}-state Viterbi)" if mem else " (hard decisions)")
        + f"  lr schedule on val {sched_metric}, early stopping on val {es_metric}")

    params = list(model.parameters()) + ([alpha_t] if mem else [])
    opt = torch.optim.Adam(params, lr=float(tr_cfg["lr"]),
                           weight_decay=float(tr_cfg.get("weight_decay", 0.0)))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.1, patience=tr_cfg.get("sched_patience", 8))
    loss_fn = nn.MSELoss()
    max_steps, eval_every, clip = tr_cfg["max_steps"], tr_cfg["eval_every"], tr_cfg.get("grad_clip", 1.0)
    best, best_step, bad = math.inf, 0, 0
    curves = {"step": [], "train_mse": [], "val_mse": [], "val_ber": [], "lr": []}
    run_loss, run_n, t0, t_sim = 0.0, 0, time.time(), 0.0
    model.train()
    for step in range(1, max_steps + 1):
        ts = time.time()
        x, y = stream.next(step)
        x, y = x.float(), y.float()
        t_sim += time.time() - ts
        tgt = y if not mem else pr_target(y, alpha_t)
        loss = loss_fn(model(x)[:, :, margin:-margin], tgt[:, :, margin:-margin])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if clip:
            nn.utils.clip_grad_norm_(params, clip)
        opt.step()
        run_loss += loss.item(); run_n += 1
        if step % eval_every == 0 or step == max_steps:
            alpha = alpha_t.detach().cpu().numpy().astype(np.float64) if mem else None
            vm, vb = validate(model, val, items, margin, device, alpha)
            sched.step(vm if sched_metric == "mse" else vb)
            lr = opt.param_groups[0]["lr"]
            for k, v in zip(curves, (step, run_loss / run_n, vm, vb, lr)):
                curves[k].append(v)
            log(f"step {step}/{max_steps} | train MSE {run_loss / run_n:.4e} | val MSE {vm:.4e} | val BER {vb:.3e} | "
                f"lr {lr:.1e}" + (f" | alpha {np.round(alpha, 3).tolist()}" if mem else "")
                + f" | {time.time() - t0:.0f}s (simulator {t_sim:.0f}s)")
            run_loss, run_n = 0.0, 0
            if vb < best:                                   # checkpoint: always the best val BER
                best, best_step = vb, step
                torch.save({"model": model.state_dict(), "cfg": cfg, "step": step,
                            "alpha": None if alpha is None else alpha.tolist()}, out_dir / "best.pt")
            es_val = vm if es_metric == "mse" else vb       # early stopping: val BER (default) or MSE
            if es_val < es_best:
                es_best, bad = es_val, 0
            else:
                bad += 1
            if bad >= tr_cfg.get("early_stop_patience", 20):
                break
    log(f"best val BER {best:.3e} at step {best_step}; training time {time.time() - t0:.0f}s")

    ck = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(ck["model"])
    alpha = None if ck.get("alpha") is None else np.asarray(ck["alpha"], dtype=np.float64)
    if alpha is not None:
        log(f"MLSE target alpha {np.round(alpha, 4).tolist()}")
    test = evaluate_sim(model, link_np, cfg, device, alpha=alpha)
    for r in cfg["eval"]["rops"]:
        t = test["per_rop"][str(r)]
        log(f"test ROP {r:+5.1f} dBm | BER {t['ber']:.3e} ({t['errors']} errors / {t['bits']:,} bits) | per lane "
            + " ".join(f"{v:.1e}" for v in t["ber_per_lane"]))
    log("sensitivity (dBm, average ROP per lane):",
        {k: v["overall"] for k, v in test["sensitivity"].items()})
    results = {"name": cfg["name"], "seed": seed, "cfg": cfg, "complexity": cx, "best_val_ber": best,
               "target": tr_cfg.get("target", "levels"), "pr_alpha": None if alpha is None else alpha.tolist(),
               "best_step": best_step, "curves": curves, "test": test,
               "simulator": link_np.cfg.to_dict(), "delays": link_np.delays.tolist(),
               "git": git_commit(Path(__file__).resolve().parents[1])}
    (out_dir / "results.json").write_text(json.dumps(to_jsonable(results), indent=1))
    return results
