"""Validation checks 1-8 of the data-centre simulator spec, plus the stress-scenario features
(level pre-distortion, per-lane ROP offsets, 2-tap MLSE, MIMO window alignment, Volterra + MLSE, chirp sign); numpy, CPU, ~1 min.
Run:  python tests/test_sim.py
Check 9 (nonlinearity negligible) uses the MATLAB split-step code; check 10 (calibration
to IEEE 802.3dj) is scripts/sim_calibrate.py (next stage)."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p2eq.sim import Link, LinkConfig, ideal, load_link_config      # noqa: E402
from p2eq.sim import blocks as bk                                    # noqa: E402
from p2eq.sim.backend import NumpyBackend                            # noqa: E402
from p2eq.sim.config import _merge                                   # noqa: E402

B = NumpyBackend()


def _ber(x_even, levels, thresholds=(-2.0, 0.0, 2.0)):
    """Gray BER with given decision thresholds (levels -3..3)."""
    d = np.searchsorted(np.asarray(thresholds), x_even)
    t = ((levels + 3) / 2).astype(int)
    e = bk.GRAY[d] ^ bk.GRAY[t]
    return float(((e >> 1) & 1).sum() + (e & 1).sum()) / (2 * t.size)


def test_1_ideal_back_to_back():
    """Ideal blocks, no fibre, no noise: the four levels come out exact, zero errors."""
    cfg = _merge(ideal(), {"fibre": {"length_km": 0.0}})
    o = Link(cfg).simulate(2000, 0.0, seed=1, batch=2)
    x, lv = o["x"][..., 0::2], o["levels"]
    a = np.sum(x * lv, -1, keepdims=True) / np.sum(lv * lv, -1, keepdims=True)    # AGC gain per crop
    assert np.max(np.abs(x - a * lv)) < 1e-3 and np.all(np.abs(a - 1) < 0.05)
    assert _ber(x, lv) == 0.0


def test_2_thermal_noise_matches_analytic_ber():
    """Thermal noise only, ideal filters, no fibre: BER = 3/4 Q(d/sigma) = 3/8 erfc(d / (sqrt2 sigma)) with
    d = half the level spacing, computed from the received OMA and the noise density."""
    cfg = _merge(ideal(), {"fibre": {"length_km": 0.0}, "signal": {"sps": 8},   # unfiltered noise: band = fs/2
                           "rx": {"tia_noise_pa_rthz": 17.0, "agc_rms_fraction": 0.1}})   # no ADC clipping
    link = Link(cfg)
    fs = cfg.fs
    for rop in (-5.0, -3.5):          # BER about 1e-2 .. 1e-3 with the unfiltered (full-band) noise
        o = link.simulate(100_000, rop, seed=3, batch=1, return_clean=True)
        x = o["x"][..., 0::2]
        # analytic: linear modulator P = Pavg (1 + m u), OMA = 2 m Pavg, spacing = OMA / 3
        er = 10 ** (cfg.modulator.er_db / 10); m = (er - 1) / (er + 1)
        p_pd = bk.dbm_to_w(rop) * 10 ** (-cfg.rx.demux_il_db / 10)
        d_amp = cfg.rx.responsivity * 2 * m * p_pd / 3 / 2               # A, half spacing
        sigma = bk.thermal_sigma(17.0, fs)                               # A per sample (no filter)
        ber_th = 0.375 * math.erfc(d_amp / (math.sqrt(2) * sigma))     # 3/4 Q(d/sigma)
        # decisions at the midpoints of the clean levels (removes the AGC's noise-induced scaling)
        clean = o["x_clean"][..., 0::2].ravel(); lv = o["levels"].ravel()
        mids = [(clean[lv == a].mean() + clean[lv == b].mean()) / 2 for a, b in ((-3, -1), (-1, 1), (1, 3))]
        ber = _ber(x.ravel(), lv, mids)
        assert abs(math.log10(ber) - math.log10(ber_th)) < 0.1, (rop, ber, ber_th)


def test_3_noise_variances():
    """Each noise source alone has the variance of its formula (per simulation sample).
    The ADC full scale is set to 10 x rms here so clipping does not shrink the noise."""
    base = _merge(ideal(), {"fibre": {"length_km": 0.0}, "rx": {"agc_rms_fraction": 0.1}})
    fs = base.fs
    # thermal: std of (noisy - clean) at the ADC samples, in amps, against i_n * sqrt(fs/2)
    link = Link(_merge(base, {"rx": {"tia_noise_pa_rthz": 20.0}}))
    o = link.simulate(50_000, -10.0, seed=4, return_clean=True)
    scale = _amps_per_unit(o, link)
    s_meas = np.std(o["x"] - o["x_clean"]) * scale
    assert abs(s_meas / bk.thermal_sigma(20.0, fs) - 1) < 0.02
    # shot: variance q * fs * I_mean on average
    link = Link(_merge(base, {"rx": {"shot_noise": True}}))
    o = link.simulate(50_000, 0.0, seed=5, return_clean=True)
    scale = _amps_per_unit(o, link)
    i_mean = link.cfg.rx.responsivity * bk.dbm_to_w(0.0) * 10 ** (-link.cfg.rx.demux_il_db / 10)
    s_meas = np.std(o["x"] - o["x_clean"]) * scale
    assert abs(s_meas / math.sqrt(bk.Q_E * fs * i_mean) - 1) < 0.03
    # RIN: relative intensity variance RIN * fs / 2
    link = Link(_merge(base, {"laser": {"rin_db_hz": -140.0}}))
    o = link.simulate(50_000, 0.0, seed=6, return_clean=True)
    scale = _amps_per_unit(o, link)
    rel = (o["x"] - o["x_clean"]) * scale / (link.cfg.rx.responsivity * _at_samples(o["p_rx"], link, 50_000))
    assert abs(np.std(rel) / math.sqrt(10 ** -14 * fs / 2) - 1) < 0.03
    # quantization: uniform noise, variance step^2 / 12 in full-scale units
    link = Link(_merge(base, {"rx": {"adc_enob": 5.0}}))
    o = link.simulate(50_000, 0.0, seed=7, return_clean=True)
    to_fs = link.cfg.rx.agc_rms_fraction / math.sqrt(5.0)
    s_meas = np.std((o["x"] - o["x_clean"]) * to_fs)
    assert abs(s_meas / ((2 / 2 ** 5) / math.sqrt(12)) - 1) < 0.02


def _at_samples(arr, link, n):
    """Values of a full-rate array [b, L, T] at each lane's own ADC sampling instants."""
    c = link.cfg
    out = []
    for k in range(arr.shape[1]):
        idx = link.delays[k] + link.guard * c.signal.sps + np.arange(2 * n) * (c.signal.sps // 2)
        out.append(arr[:, k, idx % arr.shape[-1]])
    return np.stack(out, 1)


def _amps_per_unit(o, link):
    """Conversion of the output (symbol units) back to TIA amps, from the clean signal."""
    c = link.cfg
    p = _at_samples(o["p_rx"], link, o["levels"].shape[-1])     # optical power at the same samples
    i_ac = c.rx.responsivity * (p - p.mean(-1, keepdims=True))
    xc = o["x_clean"] - o["x_clean"].mean(-1, keepdims=True)
    return float(np.sum(i_ac * xc) / np.sum(xc * xc))


def test_4_modulator_extinction():
    """MZM: measured ER at full drive equals the closed form; launch power is as set."""
    for swing in (0.2, 0.3, 0.5):
        cfg = _merge(ideal(), {"fibre": {"length_km": 0.0},
                               "modulator": {"kind": "mzm", "swing": swing, "launch_dbm": 1.0}})
        link = Link(cfg)
        o = link.simulate(4000, 0.0, seed=8, return_clean=True)
        p = o["p_tx"][..., ::cfg.signal.sps]                    # one sample per symbol (ideal ZOH)
        lv = o["levels"]
        g = link.guard
        p = p[..., g:g + lv.shape[-1]]
        er = 10 * np.log10(p[lv == 3].mean() / p[lv == -3].mean())
        assert abs(er - bk.mzm_extinction_db(swing)) < 1e-6, (swing, er)
        assert abs(10 * np.log10(o["p_tx"].mean() / 1e-3) - 1.0) < 0.05     # long-run mean is set; one crop varies


def test_5_filter_bandwidths():
    """Each Butterworth block has |H(f3dB)|^2 = 1/2 and is flat at DC."""
    f = np.array([0.0, 40e9, 55e9])
    for order in (1, 2, 4):
        H = bk.butterworth_response(B, f, 55e9, order)
        assert abs(abs(H[0]) - 1) < 1e-12 and abs(abs(H[2]) ** 2 - 0.5) < 1e-9


def test_6_dispersion_fading_null():
    """Small-signal IM/DD after CD: the response |I(f)/drive(f)| has its first null at
    sqrt(c / (2 |D| L lambda^2)). 10 km at 1271 nm puts it inside the band."""
    cfg = _merge(ideal(), {"lanes": {"wavelengths_nm": [1271.0]},
                           "fibre": {"length_km": 10.0, "lambda0_nm": 1324.0, "group_delay": False},
                           "modulator": {"er_db": 0.5}, "signal": {"guard": 16}})
    link = Link(cfg)
    lv = bk.symbols_to_levels(np.random.default_rng(9).integers(0, 4, (1, 1, 8192)))
    o = link._chain(lv, 0.0, B.rng(0), noise=False, xtalk=False)
    drive = o["drive"][0, 0]
    i_ac = o["i_tia"][0, 0]
    T = drive.size
    with np.errstate(divide="ignore", invalid="ignore"):     # the hold has nulls at multiples of the baud
        H = np.abs(np.fft.fft(i_ac) / np.fft.fft(drive))
    f = np.fft.fftfreq(T, 1 / cfg.fs)
    D = bk.dispersion_ps_nm_km(1271.0, 1324.0, 0.092)
    f_null = bk.first_fading_null_hz(1271.0, D, 10.0)
    sel = (f > 0.5 * f_null) & (f < 1.3 * f_null)
    f_meas = f[sel][np.argmin(H[sel])]
    assert abs(f_meas / f_null - 1) < 0.02, (f_meas, f_null)


def test_7_sampling_rate():
    """4 and 8 samples/symbol give the same equalized quality (FFE error after least squares)
    and the same noise level, so 4 samples/symbol is enough for the main configuration.
    (Raw waveforms differ slightly: a discrete hold sits a fraction of a sample apart at
    different rates, which any equalizer absorbs.)"""
    from p2eq.models.linear import LSEqualizer
    nmse, noise = {}, {}
    for sps in (4, 8):
        link = Link(_merge(LinkConfig(), {"signal": {"sps": sps}}))
        tr = link.simulate(20000, -6.0, seed=10)
        te = link.simulate(20000, -6.0, seed=11, return_clean=True)
        noise[sps] = np.std(te["x"] - te["x_clean"])
        e = []
        for k in range(4):
            eq = LSEqualizer(0, {"mem_self": 8}).fit(tr["x"][0, k:k + 1].astype(np.float64),
                                                      tr["levels"][0, k].astype(np.float64), np.arange(50, 19950))
            p = eq.predict(te["x"][0, k:k + 1].astype(np.float64), np.arange(50, 19950))
            e.append(np.mean((p - te["levels"][0, k, 50:19950]) ** 2))
        nmse[sps] = np.array(e)
    assert np.all(np.abs(nmse[4] / nmse[8] - 1) < 0.06), nmse      # different noise draws: ~2% scatter
    assert abs(noise[4] / noise[8] - 1) < 0.05, noise


def test_8_crosstalk():
    """(a) Crosstalk off: every lane equals its single-lane simulation exactly.
    (b) The coupling matrix has the set ratios (adjacent, next-nearest, none beyond).
    (c) A linear MIMO equalizer removes linear optical crosstalk that a single-lane one cannot."""
    from p2eq.models.linear import LSEqualizer
    cfg = _merge(LinkConfig(), {"rx": {"tia_sat_ma": None}, "fibre": {"group_delay": False}})
    link4 = Link(cfg)
    n = 3000
    sym = np.random.default_rng(11).integers(0, 4, (1, 4, n + 2 * link4.guard))
    o4 = link4.simulate(n, -4.0, symbols=sym, noise=False)
    for k, lam in enumerate(cfg.lanes.wavelengths_nm):
        l1 = Link(_merge(cfg, {"lanes": {"wavelengths_nm": [lam]}}))
        l1.delays = link4.delays[k:k + 1]          # same clock phase (the probe data differ)
        l1._p_ref = link4._p_ref[k:k + 1]
        o1 = l1.simulate(n, -4.0, symbols=sym[:, k:k + 1], noise=False)
        assert np.max(np.abs(o1["x"][0, 0] - o4["x"][0, k])) < 1e-4, k
    # (b) coupling matrix
    xt = -20.0
    M = bk.neighbour_matrix(4, xt, cfg.xtalk.optical_nn_offset_db)
    assert abs(M[0, 1] - 10 ** (xt / 10)) < 1e-15 and abs(M[0, 2] - 10 ** ((xt - 10) / 10)) < 1e-15 and M[0, 3] == 0
    # (c) noiseless, strong crosstalk: lane 1 with a single-lane FFE vs a 4-lane MIMO-FFE
    lx = Link(_merge(cfg, {"xtalk": {"optical_db": -12.0}}))
    tr = lx.simulate(20000, -4.0, seed=13, noise=False)
    te = lx.simulate(8000, -4.0, seed=14, noise=False)
    res = {}
    for name, spec, rows in (("ffe", {"mem_self": 8}, [1]), ("mimo", {"mem_self": 8, "mem_cross": 8}, [1, 0, 2, 3])):
        eq = LSEqualizer(0, spec).fit(tr["x"][0, rows].astype(np.float64), tr["levels"][0, 1].astype(np.float64),
                                      np.arange(50, 19950))
        p = eq.predict(te["x"][0, rows].astype(np.float64), np.arange(50, 7950))
        res[name] = np.mean((p - te["levels"][0, 1, 50:7950]) ** 2)
    assert res["mimo"] < 0.2 * res["ffe"], res


def test_presets_load():
    for name in ("fr4_200g", "dr4_200g", "fr4_400g"):
        cfg = load_link_config(name)
        assert cfg.n_lanes == 4


def test_stress_level_predistortion():
    """Tx level pre-distortion makes the STATIC optical levels equally spaced (EML: RLM 0.65 -> 1)."""
    for mod in ({"kind": "eml", "er_db": 5.0, "chirp": 1.0}, {"kind": "mzm", "swing": 0.5}):
        m = _merge(LinkConfig(), {"modulator": mod}).modulator
        t = bk.predistorted_levels(m)
        p = np.abs(bk.modulate(B, t / 3.0, m)) ** 2
        assert abs(t[0] + 3) < 1e-12 and abs(t[3] - 3) < 1e-12
        assert np.allclose(np.diff(p), (p[3] - p[0]) / 3, rtol=1e-6), (mod, p)
    assert np.allclose(bk.map_levels(np.array([-3.0, 3.0, -1.0, 1.0]), [10, 11, 12, 13]), [10, 13, 11, 12])


def test_stress_rop_offsets():
    """lanes.rop_offset_db shifts each lane's received power (photocurrent mean) by its offset."""
    link = Link(_merge(LinkConfig(), {"lanes": {"rop_offset_db": [0.0, 10.0, 0.0, 3.0]}}))
    o = link._chain(bk.symbols_to_levels(np.random.default_rng(0).integers(0, 4, (1, 4, 2048))), -6.0,
                    B.rng(0), noise=False, xtalk=False)
    db = 10 * np.log10(o["i_mean"][0] / o["i_mean"][0, 0])
    assert np.allclose(db, [0.0, 10.0, 0.0, 3.0], atol=1e-9), db


def test_stress_mlse_and_mimo_alignment():
    """400G, 1271 nm lane (long memory): the 1-tap MLSE now picks alpha above the old 0.7 grid cap and
    the 2-tap MLSE is at least as good; MIMO windows are aligned to absolute time."""
    from p2eq.dsp import bit_errors
    from p2eq.sim.dataset import train_segment, test_segment
    from p2eq.sim.equalizers import FFEMLSE, lane_shifts
    assert lane_shifts([57, 3, -16, -1], 0, [0, 1], 4) == [0, 27]
    link = Link(load_link_config("fr4_400g"))
    xtr, ltr = train_segment(link, -2.0, 20000)
    x, lv = test_segment(link, -2.0, 0, 16000, 767)
    idx = np.arange(767, 767 + 16000)
    err, alpha = {}, {}
    for mem in (1, 2):
        eq = FFEMLSE(15, mem=mem).fit(xtr[[0]].astype(float), ltr[0].astype(float), np.arange(64, 20000 - 64))
        err[mem] = bit_errors(eq.decide(x[[0]].astype(float), idx), lv[0, idx])[0]
        alpha[mem] = eq.alpha
    assert alpha[1][0] > 0.75, alpha
    assert err[2] <= 1.1 * err[1] + 5, err


def test_volterra_mlse():
    """EML (ER 5 dB, pre-distorted): Volterra + MLSE beats FFE + MLSE (nonlinearity with memory)."""
    from p2eq.dsp import bit_errors
    from p2eq.sim.dataset import train_segment, test_segment
    from p2eq.sim.equalizers import REFERENCE
    link = Link(_merge(LinkConfig(), {"modulator": {"kind": "eml", "er_db": 5.0}, "tx": {"level_predistort": True}}))
    xtr, ltr = train_segment(link, -6.0, 20000)
    x, lv = test_segment(link, -6.0, 0, 16000, 767)
    idx = np.arange(767, 767 + 16000)
    err = {}
    for name in ("ffe15_mlse1", "volterra15_mlse1"):
        cls, kw = REFERENCE[name]
        eq = cls(**kw).fit(xtr[[1]].astype(float), ltr[1].astype(float), np.arange(64, 20000 - 64))
        err[name] = bit_errors(eq.decide(x[[1]].astype(float), idx), lv[1, idx])[0]
    assert err["volterra15_mlse1"] < 0.5 * err["ffe15_mlse1"], err


def test_chirp_sign_is_physical():
    """1331 nm (positive dispersion) over 10 km: a positively chirped EML (alpha > 0) must be
    distorted more than a chirp-free one, and a negatively chirped one less (pulse compression).
    Measured as the residual of a 15-tap FFE on the noiseless signal (fixed 2026-11-12)."""
    from p2eq.sim.equalizers import FFE
    res = {}
    for a in (-1.0, 0.0, 1.0):
        cfg = _merge(LinkConfig(), {"lanes": {"wavelengths_nm": [1331.0]}, "fibre": {"length_km": 10.0},
                                    "modulator": {"kind": "eml", "er_db": 5.0, "chirp": a},
                                    "tx": {"level_predistort": True}})
        o = Link(cfg).simulate(8000, -4.0, seed=5, noise=False)
        x, lv = o["x"][0].astype(float), o["levels"][0, 0].astype(float)
        idx = np.arange(64, 8000 - 64)
        res[a] = float(np.mean((FFE(15).fit(x, lv, idx).predict(x, idx) - lv[idx]) ** 2))
    assert res[-1.0] < res[0.0] < res[1.0], res


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name, flush=True)
