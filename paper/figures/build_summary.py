# Builds paper/data_summary.json from results/: python figures/build_summary.py <phase2 dir> data_summary.json
import json, glob, os, re, sys
R = sys.argv[1] + "/results"
A, B = "KP4+inner 4.85e-3", "KP4 2.4e-4"
def ov(x): return x["overall"] if isinstance(x, dict) else x
def scen(cfg):
    sim = cfg["data"].get("sim") or {}; s = sim.get("set") or {}
    if "400g" in str(sim.get("preset", "")): base = "400g"
    else: base = "fr4"
    mod = s.get("modulator", {}); xt = s.get("xtalk", {}); lanes = s.get("lanes", {})
    tag = base
    if mod.get("kind") == "eml": tag += "-eml-a%g" % mod.get("chirp", 0)
    elif base == "fr4": tag += "-mzm"
    if any(v is not None for v in xt.values()) or lanes: tag += "-xt"
    return tag
def pack(r):
    t = r["test"]
    return {"sens": [ov(t["sensitivity"][A]), ov(t["sensitivity"][B])],
            "sens_lane": [t["sensitivity"][A].get("per_lane") if isinstance(t["sensitivity"][A], dict) else None,
                          t["sensitivity"][B].get("per_lane") if isinstance(t["sensitivity"][B], dict) else None],
            "rops": [float(k) for k in sorted(t["per_rop"], key=float)],
            "ber": [t["per_rop"][k]["ber"] for k in sorted(t["per_rop"], key=float)],
            "bits": [t["per_rop"][k]["bits"] for k in sorted(t["per_rop"], key=float)],
            "ber_lane": [t["per_rop"][k]["ber_per_lane"] for k in sorted(t["per_rop"], key=float)]}
out = {"nets": [], "base": [], "margin": []}
for d in sorted(glob.glob(R + "/dc_*_final*_s*")):
    f = d + "/results.json"
    if not os.path.exists(f): continue
    r = json.load(open(f)); m = re.match(r".*/dc_(.+)_(main|eml|eml-a1|400g)_(final|final80k)_s(\d)_", d)
    if not m: continue
    e = {"cfg": m.group(1), "st": m.group(2), "kind": m.group(3), "seed": int(m.group(4)), "dir": os.path.basename(d),
         "scen": scen(r["cfg"]), "params": r["complexity"]["params"], "mults_hook": r["complexity"]["mults_per_symbol"],
         "best_step": r["best_step"], "last_step": r["curves"]["step"][-1],
         "symbols": r["cfg"]["eval"].get("symbols"), "seeds": r["cfg"]["eval"].get("noise_seeds")}
    e.update(pack(r)); out["nets"].append(e)
for d in sorted(glob.glob(R + "/dcbaseline_*")):
    f = d + "/results.json"
    if not os.path.exists(f): continue
    r = json.load(open(f))
    e = {"name": r["name"].replace("dcbaseline_", ""), "dir": os.path.basename(d), "scen": scen(r["cfg"]),
         "mults": r.get("mults_per_symbol"), "symbols": r["cfg"]["eval"].get("symbols"),
         "seeds": r["cfg"]["eval"].get("noise_seeds")}
    e.update(pack(r)); out["base"].append(e)
for f in sorted(glob.glob(R + "/margin/*.json")):
    o = json.load(open(f))
    out["margin"].append({"run": o["run"], "repro": o["reproduction_max_error_diff"], "seconds": o["seconds"],
        "m": {k: {"overhead": v["overhead"], "sens": [ov(v["sensitivity"][A]), ov(v["sensitivity"][B])],
                  "ber": {r: v["per_rop"][r]["ber"] for r in v["per_rop"]}} for k, v in o["margins"].items()}})
json.dump(out, open(sys.argv[2], "w"))
print(len(out["nets"]), len(out["base"]), len(out["margin"]))
