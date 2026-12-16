"""Every number quoted in Sections IV-B and VI, computed from data_summary.json."""
import json, collections, re
import numpy as np
D = json.load(open("data_summary.json"))
runs = collections.defaultdict(list)
for e in D["nets"]:
    if e["kind"] == "final": runs[(e["cfg"], e["st"])].append(e)
BS = {"main": "fr4-mzm", "eml": "fr4-eml-a0", "eml-a1": "fr4-eml-a1", "400g": "400g"}
def net(c, st, lane=False):
    es = runs[(c, st)]
    if lane:
        return [[None if any(e["sens_lane"][i][l] is None for e in es) else np.mean([e["sens_lane"][i][l] for e in es]) for l in range(4)] for i in (0, 1)]
    return [None if any(e["sens"][i] is None for e in es) else float(np.mean([e["sens"][i] for e in es])) for i in (0, 1)]
def base(n, st, lane=False):
    e = [e for e in D["base"] if e["name"] == n and e["scen"] == BS[st] and e["symbols"] == 71000][0]
    return e["sens_lane"] if lane else e["sens"]
f = lambda v: "never" if v is None else f"{v:.2f}"
d = lambda a, b: "n/a" if (a is None or b is None) else f"{b - a:+.2f}"   # b better than a by (a-b) since lower is better
gain = lambda ref, x: [None if (ref[i] is None or x[i] is None) else ref[i] - x[i] for i in (0, 1)]
g = lambda v: "/".join("n/a" if x is None else f"{x:.2f}" for x in v)
for st in ["main", "eml", "eml-a1", "400g"]:
    print(f"\n== {st}")
    for n in ["ffe15", "ffe15_dfe2", "ffe15_mlse1", "ffe31_mlse2", "volterra", "volterra15_mlse1", "volterra_mlse1", "volterra_mlse2"]:
        print(f"  {n:18} {g(base(n, st))}")
    v = base("volterra15_mlse1", st)
    for c in ["bimamba_1", "bilstm_1", "tcnn_1", "bimamba_1_l", "tcnn_1_l", "bilstm_1_l", "bimamba_1_m", "bilstm_1_m", "tcnn_1_m", "bimamba_1_s", "tcnn_1_s", "bimamba_1_xs", "tcnn_1_xs"]:
        if (c, st) in runs:
            s = net(c, st); print(f"  {c:18} {g(s)}  gain over V15+MLSE {g(gain(v, s))}  seeds {len(runs[(c, st)])}")
print("\nMLSE / DFE gain over FFE (main):", g(gain(base("ffe15", "main"), base("ffe15_mlse1", "main"))), g(gain(base("ffe15", "main"), base("ffe15_dfe2", "main"))))
print("\nequal complexity:")
for st in ["main", "eml", "eml-a1"]:
    print(st, "BiMamba-m vs BiLSTM-m", g(gain(net("bilstm_1_m", st), net("bimamba_1_m", st))),
          "| BiMamba-m vs TCNN-l", g(gain(net("tcnn_1_l", st), net("bimamba_1_m", st))),
          "| BiMamba-l vs TCNN-l", g(gain(net("tcnn_1_l", st), net("bimamba_1_l", st))),
          "| BiMamba-l vs BiLSTM-l", g(gain(net("bilstm_1_l", st), net("bimamba_1_l", st))),
          "| M-1 vs BiMamba-m", g(gain(net("bimamba_1_m", st), net("bimamba_1", st))),
          "| BiMamba-xs vs TCNN-s", g(gain(net("tcnn_1_s", st), net("bimamba_1_xs", st))),
          "| BiMamba-s vs TCNN-m", g(gain(net("tcnn_1_m", st), net("bimamba_1_s", st))))
print("\nchirp +1 vs 0 (gain), overall and per lane [1271,1291,1311,1331]:")
for name, fn in [("V15+MLSE", lambda st, l=False: base("volterra15_mlse1", st, l)), ("M-1", lambda st, l=False: net("bimamba_1", st, l)),
                 ("BiLSTM-1", lambda st, l=False: net("bilstm_1", st, l)), ("T-1", lambda st, l=False: net("tcnn_1", st, l)),
                 ("BiMamba-m", lambda st, l=False: net("bimamba_1_m", st, l))]:
    a, b = fn("eml"), fn("eml-a1"); la, lb = fn("eml", True), fn("eml-a1", True)
    print(f"  {name:10}", g(gain(a, b)), "| lanes A:", [round(la[0][k] - lb[0][k], 2) for k in range(4)], "B:", [None if (la[1][k] is None or lb[1][k] is None) else round(la[1][k] - lb[1][k], 2) for k in range(4)])
print("\nseed ranges:")
for (c, st), es in sorted(runs.items()):
    if len(es) == 3:
        r = [max(e["sens"][i] for e in es) - min(e["sens"][i] for e in es) for i in (0, 1)]
        print(f"  {c:12}{st:7}", g(r))
print("\nmargin: smallest margin with all scenarios within 0.02 dB at both thresholds (all larger margins too)")
by = collections.defaultdict(list)
for o in D["margin"]:
    m = re.match(r"dc_(.+)_(main|eml|eml-a1|400g)_final_s0", o["run"]); by[m.group(1)].append((m.group(2), o))
RM = {"bilstm_1_m": 13760, "bilstm_1_l": 40880, "bilstm_1": 390500, "bimamba_1_xs": 788, "bimamba_1_s": 1960, "bimamba_1_m": 14416, "bimamba_1_l": 41632, "bimamba_1": 407360}
for c, lst in sorted(by.items()):
    ok_m = None
    for mm in ["767", "384", "256", "128", "64", "32", "16", "0"]:
        good = True; worst = 0
        for st, o in lst:
            b, s = o["m"]["767"]["sens"], o["m"][mm]["sens"]
            for i in (0, 1):
                if b[i] is None: continue
                if s[i] is None or s[i] - b[i] > 0.02 + 1e-9: good = False
        if not good: break
        ok_m = mm
    ov = 4096 / (4096 - 2 * int(ok_m))
    w0 = max((o["m"]["0"]["sens"][i] - o["m"]["767"]["sens"][i]) if o["m"]["0"]["sens"][i] is not None else 99 for st, o in lst for i in (0, 1) if o["m"]["767"]["sens"][i] is not None)
    print(f"  {c:13} margin {ok_m:>4} overhead {ov:.3f} effective RM {RM[c] * ov:,.0f}  scen {[s for s, _ in lst]}  repro max {max(o['repro'] for _, o in lst)}  worst loss at margin 0: {w0:.2f}")

print("\n=== differences computed from the ROUNDED table values (what the reader can check) ===")
R2 = lambda v: [None if x is None else round(x, 2) for x in v]
gr = lambda ref, x: g([None if (a is None or b is None) else round(a - b, 2) for a, b in zip(R2(ref), R2(x))])
for st in ["main", "eml", "eml-a1", "400g"]:
    v = base("volterra15_mlse1", st)
    print(st, " ".join(f"{c}:{gr(v, net(c, st))}" for c in ["bimamba_1", "bilstm_1", "tcnn_1", "bimamba_1_m", "tcnn_1_l", "bilstm_1_m"] if (c, st) in runs))
for st in ["main", "eml", "eml-a1"]:
    print(st, "Bm-m vs BL-m", gr(net("bilstm_1_m", st), net("bimamba_1_m", st)), "Bm-m vs T-l", gr(net("tcnn_1_l", st), net("bimamba_1_m", st)),
          "M-1 vs Bm-m", gr(net("bimamba_1_m", st), net("bimamba_1", st)), "Bm-l vs T-l", gr(net("tcnn_1_l", st), net("bimamba_1_l", st)),
          "Bm-l vs BL-l", gr(net("bilstm_1_l", st), net("bimamba_1_l", st)), "Bm-xs vs T-s", gr(net("tcnn_1_s", st), net("bimamba_1_xs", st)),
          "Bm-s vs T-m", gr(net("tcnn_1_m", st), net("bimamba_1_s", st)), "EML chirp", "")
for nm, fa in [("V15", lambda st: base("volterra15_mlse1", st)), ("M-1", lambda st: net("bimamba_1", st)), ("BL-1", lambda st: net("bilstm_1", st)), ("T-1", lambda st: net("tcnn_1", st)), ("Bm-m", lambda st: net("bimamba_1_m", st))]:
    print("chirp gain", nm, gr(fa("eml"), fa("eml-a1")), " EML0 vs MZM", gr(fa("main"), fa("eml")))
print("MLSE gain over FFE main", gr(base("ffe15", "main"), base("ffe15_mlse1", "main")), "DFE", gr(base("ffe15", "main"), base("ffe15_dfe2", "main")),
      "V15+MLSE vs FFE+MLSE", gr(base("ffe15_mlse1", "main"), base("volterra15_mlse1", "main")), "Volterra vs FFE", gr(base("ffe15", "main"), base("volterra", "main")))
for st in ["eml", "eml-a1"]:
    print(st, "V15+MLSE vs Volterra", gr(base("volterra", st), base("volterra15_mlse1", st)), "FFE+MLSE A", R2(base("ffe15_mlse1", st)))
