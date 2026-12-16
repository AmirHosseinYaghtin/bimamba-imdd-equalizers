"""Figures 3 and 4 of the paper from paper/data_summary.json (built by the summary script from
results/). Run: python make_figures.py data_summary.json  -> fig_ber.pdf, fig_complexity.pdf,
fig_data.json (every plotted number, for checking the text)."""
import json, sys, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = json.load(open(sys.argv[1]))
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "pdf.fonttype": 42})
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GRID = "#e4e3df"
THR = (4.85e-3, 2.4e-4)
SCEN = {"main": "MZM", "eml": r"EML, $\alpha=0$", "eml-a1": r"EML, $\alpha=+1$"}
BSCEN = {"main": "fr4-mzm", "eml": "fr4-eml-a0", "eml-a1": "fr4-eml-a1"}

# ---- networks: mean over the available seeds of the final (40k-step) runs --------------------
runs = collections.defaultdict(list)
for e in D["nets"]:
    if e["kind"] == "final":
        runs[(e["cfg"], e["st"])].append(e)

def net(cfg, st):
    es = runs[(cfg, st)]
    s = [[e["sens"][i] for e in es] for i in (0, 1)]
    sens = [None if None in v else float(np.mean(v)) for v in s]
    # 95 % confidence interval of the mean over seeds, t-distribution (two-sided)
    T975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}
    ci = [None if (None in v or len(v) < 2) else T975[len(v)] * float(np.std(v, ddof=1)) / np.sqrt(len(v))
          for v in s]
    ber = np.mean([e["ber"] for e in es], 0)          # equal bits per seed: mean = pooled BER
    return {"sens": sens, "ci": ci, "rops": es[0]["rops"], "ber": ber.tolist(), "n_seeds": len(es)}

def base(name, st):
    es = [e for e in D["base"] if e["name"] == name and e["scen"] == BSCEN[st] and e["symbols"] == 71000
          and e["seeds"] == 10]
    # the no-crosstalk baselines of Section VI-E repeat some of these runs on the same
    # waveforms; their results are identical, so take the first
    assert len(es) >= 1 and all(e["sens"] == es[0]["sens"] and e["ber"] == es[0]["ber"] for e in es), (name, st, len(es))
    return {"sens": es[0]["sens"], "rops": es[0]["rops"], "ber": es[0]["ber"], "mults": es[0]["mults"]}

# real multiplications per symbol (Table III) and window overhead at the smallest margin with
# unchanged sensitivity (Section IV; from results/margin)
RM = {"tcnn_1_xs": 416, "tcnn_1_s": 1984, "tcnn_1_m": 7808, "tcnn_1_l": 38208, "tcnn_1": 639488,
      "bilstm_1_m": 13760, "bilstm_1_l": 40880, "bilstm_1": 390500,
      "bimamba_1_xs": 788, "bimamba_1_s": 1960, "bimamba_1_m": 14416, "bimamba_1_l": 41632, "bimamba_1": 407360}
MARGIN = {"bilstm_1_m": 767, "bilstm_1_l": 384, "bilstm_1": 256,
          "bimamba_1_xs": 767, "bimamba_1_s": 767, "bimamba_1_m": 384, "bimamba_1_l": 256, "bimamba_1": 128}
over = lambda c: 4096 / (4096 - 2 * MARGIN[c]) if c in MARGIN else 1.0
FAM = [("BiMamba", BLUE, "o", ["bimamba_1_xs", "bimamba_1_s", "bimamba_1_m", "bimamba_1_l", "bimamba_1"]),
       ("TCNN", ORANGE, "s", ["tcnn_1_xs", "tcnn_1_s", "tcnn_1_m", "tcnn_1_l", "tcnn_1"]),
       ("BiLSTM", AQUA, "^", ["bilstm_1_m", "bilstm_1_l", "bilstm_1"])]
CLASSIC = [("ffe15", "FFE", "x"), ("ffe15_dfe2", "FFE+DFE", "+"), ("ffe15_mlse1", "FFE+MLSE", "D"),
           ("ffe31_mlse2", "FFE31+MLSE2", "d"), ("volterra", "Volterra", "v"),
           ("volterra15_mlse1", "Volterra15+MLSE", "P"), ("volterra_mlse1", "Volterra+MLSE", "X")]
GRAYS = ["#9a998f", "#7a7970", "#5c5b54", "#5c5b54", "#9a998f", "#2b2b28", "#2b2b28"]
out = {"fig4": {}, "fig3": {}}

# ---- Fig. 4: sensitivity vs effective complexity -------------------------------------------------
fig, axs = plt.subplots(2, 3, figsize=(7.16, 4.6), sharex=True)
for j, st in enumerate(["main", "eml", "eml-a1"]):
    for i in (0, 1):
        ax = axs[i, j]
        rec = out["fig4"].setdefault(f"{st}|{THR[i]:g}", {})
        for k, (cname, lab, mk) in enumerate(CLASSIC):
            b = base(cname, st)
            if b["sens"][i] is not None:
                ax.plot(b["mults"], b["sens"][i], mk, color=GRAYS[k], ms=4.5, mew=1.0, zorder=3,
                        mfc="none" if mk in "Dd" else GRAYS[k], label=lab)
            rec[lab] = [b["mults"], b["sens"][i]]
        for fam, col, mk, cfgs in FAM:
            xs, ys, es = [], [], []
            for c in cfgs:
                nv = net(c, st); v, ci = nv["sens"][i], nv["ci"][i]
                rec[c] = [RM[c] * over(c), v, ci, nv["n_seeds"]]
                if v is not None:
                    xs.append(RM[c] * over(c)); ys.append(v); es.append(ci if ci else np.nan)
            ax.plot(xs, ys, "-", color=col, lw=1.4, marker=mk, ms=4.5, mec="white", mew=0.6, zorder=4, label=fam)
            # error bars: 95 % CI of the mean over seeds (multi-seed configurations only)
            ax.errorbar(xs, ys, yerr=es, fmt="none", ecolor=col, elinewidth=0.9, capsize=2.0,
                        capthick=0.9, zorder=5)
        ax.set_xscale("log")
        ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        if i == 0: ax.set_title(SCEN[st], fontsize=8)
        if j == 0: ax.set_ylabel(f"Sensitivity at {'4.85' if i == 0 else '2.4'}"
                                 + (r"$\times10^{-3}$" if i == 0 else r"$\times10^{-4}$") + " (dBm)")
        if i == 1: ax.set_xlabel("Effective real multiplications per symbol")
        ax.set_xlim(8, 1.2e6)
        ax.invert_yaxis()
h, l = axs[0, 0].get_legend_handles_labels()
order = [l.index(x) for x in ["BiMamba", "TCNN", "BiLSTM"]] + [l.index(c[1]) for c in CLASSIC if c[1] in l]
fig.legend([h[k] for k in order], [l[k] for k in order], loc="upper center", ncol=5, frameon=False,
           bbox_to_anchor=(0.5, 1.0), handlelength=1.6, columnspacing=1.0)
fig.tight_layout(rect=(0, 0, 1, 0.91), h_pad=0.6, w_pad=0.8)
fig.savefig("fig_complexity.pdf"); fig.savefig("fig_complexity.png", dpi=200)

# ---- Fig. 3: BER vs ROP ------------------------------------------------------------------------------
CUR = [("bimamba_1", "BiMamba-xl", BLUE, "-", "o"), ("bimamba_1_m", "BiMamba-m", BLUE, "--", "o"),
       ("tcnn_1", "TCNN-xl", ORANGE, "-", "s"), ("bilstm_1", "BiLSTM-xl", AQUA, "-", "^")]
CB = [("ffe15", "FFE", "#9a998f", ":", "x"), ("ffe15_dfe2", "FFE+DFE", "#7a7970", "-.", "+"),
      ("ffe15_mlse1", "FFE+MLSE", "#5c5b54", "--", "D"), ("volterra15_mlse1", "Volterra15+MLSE", "#2b2b28", "-", "P")]
fig, axs = plt.subplots(2, 1, figsize=(3.5, 4.9), sharex=True)
for ax, st in zip(axs, ["main", "eml-a1"]):
    rec = out["fig3"].setdefault(st, {})
    for c, lab, col, ls, mk in CB:
        b = base(c, st); r, y = np.array(b["rops"]), np.array(b["ber"])
        ax.semilogy(r, np.where(y > 0, y, np.nan), ls, color=col, marker=mk, ms=3.5, lw=1.0,
                    mfc="none" if mk == "D" else col, label=lab)
        rec[lab] = dict(zip(b["rops"], b["ber"]))
    for c, lab, col, ls, mk in CUR:
        v = net(c, st); r, y = np.array(v["rops"]), np.array(v["ber"])
        ax.semilogy(r, np.where(y > 0, y, np.nan), ls, color=col, marker=mk, ms=3.5, lw=1.3,
                    mec="white", mew=0.5, label=lab)
        rec[lab] = dict(zip(v["rops"], v["ber"]))
    for t, nm in zip(THR, (r"$4.85\times10^{-3}$", r"$2.4\times10^{-4}$")):
        ax.axhline(t, color="#6b6a62", lw=0.6, ls=(0, (4, 3)), zorder=1)
        ax.text(-10.95, t * 1.25, nm, fontsize=6.5, color="#52514b")
    ax.set_xlim(-11, -3); ax.set_ylim(3e-6, 0.2)
    ax.grid(True, which="major", color=GRID, lw=0.5); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.set_ylabel("BER"); ax.set_title(SCEN[st], fontsize=8)
axs[1].set_xlabel("Received optical power per lane (dBm)")
axs[0].legend(loc="lower left", ncol=2, frameon=False, fontsize=6.5, handlelength=2.2)
fig.tight_layout(h_pad=0.6)
fig.savefig("fig_ber.pdf"); fig.savefig("fig_ber.png", dpi=200)
json.dump(out, open("fig_data.json", "w"), indent=1)
print("ok")
