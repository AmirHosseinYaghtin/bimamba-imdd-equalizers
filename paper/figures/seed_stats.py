"""Seed statistics (Table tab:seeds), ablation (Table tab:ablation) and the Welch t-tests
quoted in Sections V-C, VI-C and VI-D, computed from data_summary.json.
Run: python seed_stats.py data_summary.json      (needs numpy and scipy)"""
import json, sys, math, collections
import numpy as np
from scipy import stats

D = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "data_summary.json"))
runs = collections.defaultdict(list)
for e in D["nets"]:
    if e["kind"] == "final":
        runs[(e["cfg"], e["st"])].append(e)
SC = ["main", "eml", "eml-a1"]
TH = ["4.85e-3", "2.4e-4"]


def S(c, st, i):
    return np.array([e["sens"][i] for e in sorted(runs[(c, st)], key=lambda e: e["seed"])])


def ci95(x):
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))


def welch(a, b):
    return stats.ttest_ind(a, b, equal_var=False).pvalue


print("== Table tab:seeds: SD and 95 % CI half-width (dB), at 4.85e-3/2.4e-4")
for c, nm in [("bimamba_1", "BiMamba-xl"), ("bilstm_1", "BiLSTM-xl"), ("tcnn_1", "TCNN-xl"),
              ("bimamba_1_m", "BiMamba-m"), ("tcnn_1_l", "TCNN-l"), ("bilstm_1_m", "BiLSTM-m")]:
    cells = []
    for st in SC:
        a, b = S(c, st, 0), S(c, st, 1)
        cells.append(f"{a.std(ddof=1):.3f}/{b.std(ddof=1):.3f} & {ci95(a):.3f}/{ci95(b):.3f}")
    print(f"{nm:11s} & {len(S(c, SC[0], 0))} & " + " & ".join(cells) + r"\\")

print("\n== Table tab:ablation: mean over seeds (dBm)")
for c, nm in [("bimamba_1_m", "BiMamba-m"), ("bimamba_1_m_lti", "Non-selective"), ("bimamba_1_m_fwd", "Forward-only"),
              ("tcnn_1_l", "TCNN-l"), ("bilstm_1_m", "BiLSTM-m")]:
    hook = {round(e["mults_hook"], 1) for e in runs[(c, "main")]}
    print(f"{nm:13s} n={len(S(c, SC[0], 0))} mults hook {hook} ",
          "  ".join(f"{S(c, st, 0).mean():.2f}/{S(c, st, 1).mean():.2f}" for st in SC))
print("effective RM/sym with the windowing overhead of BiMamba-m (margin 384):",
      {c: round(m * 4096 / (4096 - 2 * 384)) for c, m in [("fwd", 7248.75), ("lti", 12113.5)]})

print("\n== differences (other minus BiMamba-m, dB; positive: BiMamba-m better) and Welch p")
for o in ["bilstm_1_m", "tcnn_1_l", "bimamba_1_m_fwd", "bimamba_1_m_lti"]:
    for st in SC:
        for i in (0, 1):
            a, b = S("bimamba_1_m", st, i), S(o, st, i)
            print(f"  {o:16s} {st:7s} {TH[i]:8s} d={b.mean() - a.mean():+.3f}  p={welch(a, b):.2g}")
print("\n== non-selective variant against TCNN-l and BiLSTM-m")
for o in ["tcnn_1_l", "bilstm_1_m"]:
    for st in SC:
        for i in (0, 1):
            a, b = S("bimamba_1_m_lti", st, i), S(o, st, i)
            print(f"  {o:12s} {st:7s} {TH[i]:8s} d={b.mean() - a.mean():+.3f}  p={welch(a, b):.2g}")
print("\n== SD ratio BiLSTM-m / BiMamba-m:",
      [round(S("bilstm_1_m", st, i).std(ddof=1) / S("bimamba_1_m", st, i).std(ddof=1), 1) for st in SC for i in (0, 1)])
print("seeds of BiMamba-m and BiLSTM-m overlap:",
      any(S("bimamba_1_m", st, i).max() >= S("bilstm_1_m", st, i).min() for st in SC for i in (0, 1)))
