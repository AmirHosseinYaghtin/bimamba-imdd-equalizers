# Numbers of Sections VI-E (crosstalk, joint processing) and VI-F (network + MLSE).
# python paper/figures/xt_pr_numbers.py   (run from phase2/). Differences use the rounded values.
import glob, json, math, os
A, B = "KP4+inner 4.85e-3", "KP4 2.4e-4"

def load(d):
    r = json.load(open(d + "/results.json")); t = r["test"]; out = []
    for k in (A, B):
        x = t["sensitivity"][k]
        out.append((x["overall"], x.get("per_lane")) if isinstance(x, dict) else (x, None))
    return out, r

def net(cfg, st, kind="final", seed=0):
    ds = [d for d in glob.glob(f"results/dc_{cfg}_{st}_{kind}_s{seed}_*") if os.path.exists(d + "/results.json")]
    assert len(ds) == 1, (cfg, st, kind, seed, ds)
    return load(ds[0])

def scen_of(x):
    if not x: return "main"
    if x.get("optical_db") is not None: return {-20: "xo20", -12: "xo12"}[int(x["optical_db"])]
    return {-25: "xe25", -17: "xe17"}[int(x["tx_electrical_db"])]

base = {}   # final-protocol baselines of the crosstalk sweep (after the lane-delay fix)
for d in glob.glob("results/dcbaseline_*"):
    if os.path.basename(d)[-15:] < "20261120" or not os.path.exists(d + "/results.json"): continue
    s, r = load(d)
    assert r["cfg"]["eval"]["symbols"] == 71000 and r["cfg"]["eval"]["noise_seeds"] == 10
    key = (r["name"].replace("dcbaseline_", ""), scen_of(r["cfg"]["data"]["sim"].get("set", {}).get("xtalk")))
    assert key not in base, key
    base[key] = s

R2 = lambda v: None if v is None else round(v, 2)
fmt = lambda v: "--" if v is None else f"{v:.2f}"
SC = ["main", "xo20", "xo12", "xe25", "xe17"]
rows = [(b, [base[(b, s)] for s in SC]) for b in
        ["ffe15_mlse1", "volterra15_mlse1", "mimo3_ffe15_mlse1", "mimoall_ffe15_mlse1"]]
rows += [(c, [net(c, s)[0] for s in SC]) for c in ["bimamba_1_m", "bimamba_3_m", "bimamba_1", "bimamba_3"]]
print("== VI-E: sensitivity (dBm) A / B ==", SC)
for n, v in rows: print(f"{n:22s}", " | ".join(fmt(R2(x[0][0])) + "/" + fmt(R2(x[1][0])) for x in v))
print("== penalty vs no crosstalk (dB) A / B ==")
for n, v in rows:
    print(f"{n:22s}", " | ".join(f"{R2(x[0][0]) - R2(v[0][0][0]):.2f}/{R2(x[1][0]) - R2(v[0][1][0]):.2f}" for x in v[1:]))
print("== per-lane penalty at -12 dB optical, A ==")
for n, v in rows:
    print(f"{n:22s}", [round(R2(b) - R2(a), 2) for a, b in zip(v[0][0][1], v[2][0][1])])
for lanes, name in ((1, "edge"), (2, "inner")):
    for db in (-20, -12):
        adj = 10 ** (db / 10); nn = 10 ** ((db - 10) / 10)
        print(f"signal-power share loss {name} lanes at {db} dB: {10 * math.log10(1 + lanes * adj + nn):.3f} dB")
print("== VI-F: network + MLSE (seed 0); gain = levels - pr1 (positive = MLSE helps) ==")
for c in ["bimamba_1_s", "bimamba_1_m", "bimamba_1", "tcnn_1_l"]:
    for st in ["main", "eml", "eml-a1", "400g"]:
        pr, r = net(c, st, "pr1_final")
        try: lv = net(c, st)[0]
        except AssertionError: lv = None
        g = "" if lv is None else " gain " + "/".join(
            "n/a" if (R2(lv[i][0]) is None or R2(pr[i][0]) is None) else f"{R2(lv[i][0]) - R2(pr[i][0]):+.2f}" for i in (0, 1))
        print(f"{c:12s}{st:7s} levels {'none' if lv is None else fmt(R2(lv[0][0])) + '/' + fmt(R2(lv[1][0]))}"
              f"  +MLSE {fmt(R2(pr[0][0]))}/{fmt(R2(pr[1][0]))}{g}  alpha {r['pr_alpha'][0]:.3f}"
              f"  MLSE mults {r['complexity']['mults_per_symbol'] - r['complexity']['mults_per_time_step']:.0f}")
