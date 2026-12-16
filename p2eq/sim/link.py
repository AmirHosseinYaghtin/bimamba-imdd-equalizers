"""The data-centre link: symbols -> transmitter -> fibre -> receiver -> 2-sps ADC samples.

    link = Link(load_link_config("fr4_200g"))            # numpy backend by default
    out = link.simulate(n_symbols=4096, rop_dbm=-4.0, seed=1)
    out["x"]      [batch, lanes, 2*n]  ADC output, symbol units (rms = sqrt(5), like levels -3..+3)
    out["levels"] [batch, lanes, n]    transmitted PAM-4 levels (labels)

Chain per lane (spec section "Signal chain"); lanes interact only in the crosstalk steps:
 1 symbols  2 Tx FFE + DAC (hold, quantization, filter)  3 driver (+ Tx electrical crosstalk)
 4 laser RIN  5 modulator (filter on drive, transfer curve; launch power set)  6 mux
 7 fibre (CD, group delay)  8 demux (optical crosstalk) + attenuator (sets ROP)
 9 photodiode (responsivity, shot noise)  10 TIA (thermal noise, Rx electrical crosstalk,
 filter, saturation)  11 AGC + ADC (filter, sampling at 2 sps, quantization)
Timing recovery is ideal: each lane is sampled at the delay that best aligns it with its
own symbols, found once from a noiseless probe in __init__.
"""
import numpy as np

from . import blocks as bk
from .backend import get_backend
from .config import LinkConfig, _merge


def rop_array(rop_dbm, batch, lanes):
    """Scalar, [batch] or [batch, lanes] received power (dBm) -> [batch, lanes] numpy."""
    r = np.asarray(rop_dbm, dtype=np.float64)
    if r.ndim == 1:
        r = r[:, None]
    return np.broadcast_to(r, (batch, lanes)).copy()


class Link:
    def __init__(self, cfg=None, backend="numpy", device="cpu"):
        self.cfg = cfg or LinkConfig()
        self.B = backend if not isinstance(backend, str) else get_backend(backend, device)
        s = self.cfg.signal
        if s.sps % s.out_sps:
            raise ValueError("signal.sps must be a multiple of signal.out_sps")
        self._cache = {}
        self._predist = bk.predistorted_levels(self.cfg.modulator) if self.cfg.tx.level_predistort else None
        # guard symbols: at least the largest relative lane delay plus filter memory
        tau = bk.group_delay_ps(np.asarray(self.cfg.lanes.wavelengths_nm), self.cfg.fibre.lambda0_nm,
                                self.cfg.fibre.s0_ps_nm2_km, self.cfg.fibre.length_km) * 1e-12
        spread = np.max(np.abs(tau - tau.mean())) * s.baud if self.cfg.fibre.group_delay else 0.0
        self.guard = max(s.guard, int(np.ceil(spread)) + 32)
        self._p_ref = None                         # long-run mean modulator power per lane
        self._p_ref = self._reference_power()
        self.delays = self._find_delays()          # samples, per lane

    # -------------------------------------------------------------- responses (cached per length)
    def _responses(self, T):
        if T in self._cache:
            return self._cache[T]
        B, c = self.B, self.cfg
        f = B.fftfreq(T, 1.0 / c.fs)
        bw = lambda g: None if g is None else g * 1e9
        r = {
            "f": f,
            "dac": bk.butterworth_response(B, f, bw(c.tx.dac_bw_ghz), c.tx.dac_order),
            "drv": bk.butterworth_response(B, f, bw(c.tx.driver_bw_ghz), c.tx.driver_order),
            "mod": bk.butterworth_response(B, f, bw(c.modulator.bw_ghz), c.modulator.order),
            "fib": bk.fibre_response(B, f, c.lanes.wavelengths_nm, c.fibre),
            "tia": bk.butterworth_response(B, f, bw(c.rx.tia_bw_ghz), c.rx.tia_order),
            "adc": bk.butterworth_response(B, f, bw(c.rx.adc_bw_ghz), c.rx.adc_order),
        }
        self._cache[T] = r
        return r

    # -------------------------------------------------------------- one run of the chain
    def _chain(self, levels, rop_dbm, gen, noise=True, xtalk=True, stop_at=None):
        """levels: numpy [b, L, N]. Returns dict of backend arrays at full simulation rate."""
        B, c = self.B, self.cfg
        b, L, N = levels.shape
        sps, fs = c.signal.sps, c.fs
        T = N * sps
        R = self._responses(T)
        out = {}

        # 2 transmit DSP + DAC: levels -> normalised drive in about [-1, 1]
        if c.tx.level_predistort:
            levels = bk.map_levels(levels, self._predist)
        lv = bk.tx_ffe(levels, c.tx.tx_ffe)
        if c.tx.tx_ffe:
            lv = lv / (3.0 * np.sum(np.abs(c.tx.tx_ffe)))
        else:
            lv = lv / 3.0
        # the DAC converts one value per symbol: quantize at that rate, then hold
        v = bk.quantization_noise(B, B.asarray(lv), c.tx.dac_enob if noise else None, gen)
        v = bk.zero_order_hold(B, v, sps)
        v = bk.apply_freq(B, v, R["dac"])
        # 3 driver (+ electrical crosstalk between adjacent driver lines)
        v = bk.apply_freq(B, v, R["drv"])
        if xtalk:
            v = bk.electrical_crosstalk(B, v, R["f"], c.signal.baud, c.xtalk.tx_electrical_db,
                                        c.xtalk.optical_nn_offset_db)
        out["drive"] = v
        # 5 modulator: bandwidth acts on the drive, then the transfer curve
        v = bk.apply_freq(B, v, R["mod"])
        E = bk.modulate(B, v, c.modulator)
        # launch power control: set the average power per lane (laser + modulator loss lumped)
        # (constant per lane, from the long-run mean, like a laser power control loop; the
        #  mean of one crop still varies with its data, as in a real link)
        p_mod = B.mean(B.abs(E) ** 2) if self._p_ref is None else B.asarray(self._p_ref)[None, :, None]
        out["p_mod_mean"] = p_mod
        E = E * B.sqrt(B.asarray(bk.dbm_to_w(c.modulator.launch_dbm)) / p_mod)
        out["p_tx"] = B.abs(E) ** 2                              # noiseless launched power
        # 4 laser RIN (multiplies the optical power)
        rin = bk.rin_factor(B, gen, (b, L, T), c.laser.rin_db_hz if noise else None, fs)
        if rin is not None:
            E = E * B.sqrt(B.clip(rin, 0.0, None))
        if stop_at == "tx":
            return out
        # 6-7 mux (loss irrelevant: the attenuator sets ROP) + fibre: CD and group delay per lane
        E = B.ifft(B.fft(E) * R["fib"][None])
        # 8 demux: power per lane, incoherent leakage from neighbouring wavelengths
        P = B.abs(E) ** 2
        if xtalk and c.lanes.layout == "wdm":
            P = bk.mix_lanes(B, P, bk.neighbour_matrix(L, c.xtalk.optical_db, c.xtalk.optical_nn_offset_db))
        # attenuator: average power at the receiver input = rop_dbm (per item and lane)
        # long-run mean power per lane at the demux output: launch power plus leaked neighbours
        # (dispersion conserves energy)
        M = bk.neighbour_matrix(L, c.xtalk.optical_db, c.xtalk.optical_nn_offset_db) \
            if (xtalk and c.lanes.layout == "wdm") else np.zeros((L, L))
        p_mean = bk.dbm_to_w(c.modulator.launch_dbm) * (1.0 + M.sum(1))                     # [L]
        rop = rop_array(rop_dbm, b, L)
        if c.lanes.rop_offset_db is not None:                    # unequal lane powers (fixed per lane)
            rop = rop + np.asarray(c.lanes.rop_offset_db, dtype=np.float64)[None]
        rop_w = bk.dbm_to_w(rop) * 10 ** (-c.rx.demux_il_db / 10)                           # [b, L] at the PD
        P = P * B.asarray(rop_w / p_mean[None])[..., None]
        out["i_mean"] = c.rx.responsivity * rop_w
        out["p_rx"] = P
        # 9 photodiode
        I = c.rx.responsivity * P
        if noise and c.rx.shot_noise:
            I = I + bk.shot_noise(B, gen, I, fs)
        # 10 TIA: thermal noise (input-referred, white), coupling, filter, soft saturation (AC part)
        if noise and c.rx.tia_noise_pa_rthz is not None:
            I = I + bk.thermal_sigma(c.rx.tia_noise_pa_rthz, fs) * B.randn(gen, (b, L, T))
        Iac = I - B.asarray(out["i_mean"])[..., None]       # AC coupling (long time constant)
        if xtalk:
            Iac = bk.electrical_crosstalk(B, Iac, R["f"], c.signal.baud, c.xtalk.rx_electrical_db,
                                          c.xtalk.optical_nn_offset_db)
        Iac = bk.apply_freq(B, Iac, R["tia"])
        if c.rx.tia_sat_ma is not None:
            isat = c.rx.tia_sat_ma * 1e-3
            Iac = isat * B.tanh(Iac / isat)
        out["i_tia"] = Iac
        # 11 AGC (gain from the signal's own rms) + ADC front-end filter
        out["adc_in"] = bk.apply_freq(B, Iac, R["adc"])
        return out

    def _sample(self, y, gain, enob, gen, n0, N):
        """Pick 2 samples/symbol for symbols [n0, n0+N) at each lane's delay; quantize."""
        B, c = self.B, self.cfg
        sps, step = c.signal.sps, c.signal.sps // c.signal.out_sps
        T = y.shape[-1]
        lanes = []
        for k in range(y.shape[1]):
            idx = (self.delays[k] + n0 * sps + np.arange(N * c.signal.out_sps) * step) % T
            if B.name == "torch":
                idx = B.t.as_tensor(idx, device=B.device)
            lanes.append(y[:, k, idx])
        x = B.stack(lanes, 1) * gain
        x = bk.quantization_noise(B, x, enob, gen)
        return x

    def _reference_power(self, n_probe=32768):
        """Long-run mean optical power per lane at the modulator output (before launch scaling)."""
        c = self.cfg
        gen = np.random.default_rng(54321)
        # balanced probe: every level exactly n/4 times per lane, in random order
        sym = np.stack([gen.permutation(np.repeat(np.arange(4), n_probe // 4)) for _ in range(c.n_lanes)])[None]
        out = self._chain(bk.symbols_to_levels(sym), 0.0, self.B.rng(0), noise=False, xtalk=True, stop_at="tx")
        return self.B.to_numpy(out["p_mod_mean"]).reshape(-1)

    # -------------------------------------------------------------- timing
    def _find_delays(self, n_probe=4096):
        """Ideal clock recovery: per lane, the sample delay maximising the correlation between
        the noiseless, crosstalk-free ADC input and the lane's own symbol levels."""
        c = self.cfg
        gen = np.random.default_rng(12345)
        lv = bk.symbols_to_levels(gen.integers(0, 4, (1, c.n_lanes, n_probe)))
        out = self._chain(lv, 0.0, self.B.rng(0), noise=False, xtalk=False)
        y = self.B.to_numpy(out["adc_in"])[0]                       # [L, T]
        sps = c.signal.sps
        T = y.shape[-1]
        imp = np.zeros((c.n_lanes, T))
        imp[:, ::sps] = lv[0]
        corr = np.real(np.fft.ifft(np.fft.fft(y) * np.conj(np.fft.fft(imp))))   # corr[d] = sum y[d + n sps] a[n]
        maxlag = min(T // 2 - 1, (self.guard - 16) * sps)
        lags = np.concatenate([np.arange(0, maxlag), np.arange(-maxlag, 0)])       # circular lags
        cand = corr[:, lags % T]
        best = []
        for k in range(c.n_lanes):
            # positive peak; with flat tops (ideal blocks: every sample of a held symbol ties)
            # take the middle of the tied lags, so the choice does not depend on FFT rounding
            top = np.flatnonzero(cand[k] >= cand[k].max() - 1e-9 * abs(cand[k].max()))
            tied = np.sort(lags[top])
            best.append(tied[len(tied) // 2] if np.all(np.diff(tied) == 1) else lags[top[0]])
        return np.asarray(best, dtype=np.int64)

    # -------------------------------------------------------------- public API
    def simulate(self, n_symbols=4096, rop_dbm=0.0, seed=0, batch=1, symbols=None,
                 return_clean=False, noise=True, xtalk=True, as_numpy=True):
        """Simulate `batch` independent crops of `n_symbols` symbols per lane.
        rop_dbm: scalar, [batch] or [batch, lanes] average received power per lane (dBm).
        symbols: optional int array [batch, lanes, n_symbols + 2*self.guard] (0..3) to reuse data.
        return_clean: also return the noiseless output with the SAME gains (for tests).
        Returns numpy arrays (also with the torch backend), unless as_numpy=False: then "x" and
        "levels" stay backend arrays (GPU tensors for training)."""
        B, c = self.B, self.cfg
        g = self.guard
        Ntot = n_symbols + 2 * g
        if symbols is None:
            symbols = np.random.default_rng(seed).integers(0, 4, (batch, c.n_lanes, Ntot))
        symbols = np.asarray(symbols)
        batch = symbols.shape[0]
        lv = bk.symbols_to_levels(symbols)
        gen = B.rng([int(np.random.SeedSequence(seed).generate_state(1)[0]), 1])
        o = self._chain(lv, rop_dbm, gen, noise=noise, xtalk=xtalk)
        y = o["adc_in"]
        # AGC: full scale (1.0) = rms / agc_rms_fraction, measured on the signal itself
        rms = B.sqrt(B.mean(y ** 2))
        gain = c.rx.agc_rms_fraction / rms
        x = self._sample(y, gain, c.rx.adc_enob if noise else None, gen, g, n_symbols)
        to_sym = np.sqrt(5.0) / c.rx.agc_rms_fraction           # full-scale units -> symbol units
        if not as_numpy:
            return {"x": x * to_sym, "levels": B.asarray(lv[:, :, g:g + n_symbols]),
                    "rop_dbm": rop_array(rop_dbm, batch, c.n_lanes)}
        res = {
            "x": B.to_numpy(x * to_sym).astype(np.float32),
            "levels": lv[:, :, g:g + n_symbols].astype(np.float32),
            "symbols": symbols[:, :, g:g + n_symbols],
            "rop_dbm": rop_array(rop_dbm, batch, c.n_lanes),
        }
        if return_clean:
            oc = self._chain(lv, rop_dbm, B.rng(0), noise=False, xtalk=xtalk)
            xc = self._sample(oc["adc_in"], gain, None, gen, g, n_symbols)
            res["x_clean"] = B.to_numpy(xc * to_sym).astype(np.float32)
            res["p_tx"] = B.to_numpy(oc["p_tx"])
            res["p_rx"] = B.to_numpy(oc["p_rx"])
        return res

    def link_budget(self):
        """Launch power minus fibre and demux loss, for reporting the reachable ROP."""
        c = self.cfg
        loss = c.fibre.alpha_db_km * c.fibre.length_km
        return {"launch_dbm": c.modulator.launch_dbm, "fibre_loss_db": loss,
                "rop_max_dbm": c.modulator.launch_dbm - loss}

    def with_(self, **upd):
        """A new Link with nested overrides, e.g. link.with_(xtalk={'optical_db': -20})."""
        return Link(_merge(self.cfg, upd), self.B)
