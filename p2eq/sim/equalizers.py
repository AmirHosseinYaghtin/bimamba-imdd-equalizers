"""Industry reference equalizers for the data-centre links (numpy, least squares).

    FFE        T- or T/2-spaced feed-forward equalizer (IEEE 802.3dj reference receivers use a
               T-spaced FFE with 5 or 15 taps for TDECQ)
    FFEDFE     FFE + decision-feedback taps (trained on true past symbols, run on decisions)
    FFEMLSE    FFE shaped to a partial response s[n] + alpha_1 s[n-1] (+ alpha_2 s[n-2]), then a
               4- (16-) state Viterbi detector ("FFE + 1-tap / 2-tap MLSE", as in 200G/400G-per-lane demos)

All take the simulator's 2-samples/symbol input x2 [C_in, 2N] (even samples = symbol centres)
and the symbol levels, are fitted on a training segment and applied to a test segment.
`decide()` returns hard symbol levels; BER is counted with p2eq.dsp.bit_errors on them.
Multiplications per symbol follow the Phase 2 convention (one per tap; Viterbi branch
metrics counted as 4**(mem+1) squarings: 16 for 1-tap, 64 for 2-tap MLSE).
"""
import numpy as np

from ..dsp import LEVELS, hard_decision


def _windows(x2, n_idx, offsets, shifts=None):
    """x2 [C, 2N] -> [len(n_idx), C*len(offsets)] samples at 2n + offset (+ shifts[c] on input
    row c; zero outside)."""
    C = x2.shape[0]
    shifts = np.zeros(C, dtype=np.int64) if shifts is None else np.asarray(shifts, dtype=np.int64)
    pad = int(np.max(np.abs(offsets)) + np.max(np.abs(shifts))) + 1
    p = np.pad(x2, ((0, 0), (pad, pad)))
    idx = (2 * n_idx)[None, :, None] + offsets[None, None, :] + shifts[:, None, None] + pad   # [C, n, K]
    cols = p[np.arange(C)[:, None, None], idx]
    return np.transpose(cols, (1, 0, 2)).reshape(len(n_idx), -1)


def lane_shifts(delays, lane, rows, sps, out_sps=2):
    """Per input row, the ADC-sample shift that puts row r's window at the same ABSOLUTE time as
    the output lane's (lanes are sampled by their own clocks at different group delays; a MIMO
    crosstalk canceller works on deskewed lanes). Rounded to the T/2 grid."""
    step = sps // out_sps
    return [int(np.rint((delays[lane] - delays[r]) / step)) for r in rows]


def _lstsq(X, y, ridge=1e-6):
    X = np.concatenate([X, np.ones((len(X), 1))], 1)
    G = X.T @ X
    lam = ridge * np.trace(G) / len(G)
    return np.linalg.solve(G + lam * np.eye(len(G)), X.T @ y)


def _apply(X, w):
    return X @ w[:-1] + w[-1]


class FFE:
    def __init__(self, taps=15, spacing="T", precursor=None):
        """taps: number of taps; spacing 'T' (symbol-spaced, even samples) or 'T/2';
        precursor: taps before the main one (default: centred)."""
        self.taps, self.spacing = taps, spacing
        pre = taps // 2 if precursor is None else precursor
        step = 2 if spacing == "T" else 1
        self.offsets = (np.arange(taps) - pre) * step
        self.shifts = None             # per input row (MIMO): see lane_shifts; None = all zero
        self.w = None

    def features(self, x2, n_idx):
        return _windows(np.asarray(x2, np.float64), n_idx, self.offsets, self.shifts)

    def fit(self, x2, levels, n_idx, target=None):
        y = levels[n_idx] if target is None else target
        self.w = _lstsq(self.features(x2, n_idx), y)
        return self

    def predict(self, x2, n_idx):
        return _apply(self.features(x2, n_idx), self.w)

    def decide(self, x2, n_idx):
        return LEVELS[hard_decision(self.predict(x2, n_idx))]

    def mults_per_symbol(self, c_in=1):
        return self.taps * c_in


class FFEDFE:
    def __init__(self, taps=15, spacing="T", fb_taps=2):
        self.ffe, self.b = FFE(taps, spacing), fb_taps

    def _past(self, levels, n_idx):
        return np.stack([levels[n_idx - k] for k in range(1, self.b + 1)], 1)

    def fit(self, x2, levels, n_idx):
        n_idx = n_idx[n_idx >= self.b]
        X = np.concatenate([self.ffe.features(x2, n_idx), self._past(levels, n_idx)], 1)
        self.w = _lstsq(X, levels[n_idx])
        return self

    def decide(self, x2, n_idx):
        """Sequential: feedback uses the detector's own past decisions (error propagation)."""
        F = self.ffe.features(x2, n_idx)
        wf, wb, c = self.w[:F.shape[1]], self.w[F.shape[1]:-1], self.w[-1]
        lin = F @ wf + c
        past = np.zeros(self.b)
        out = np.empty(len(n_idx))
        for i in range(len(n_idx)):
            z = lin[i] + past @ wb
            d = LEVELS[np.argmin(np.abs(z - LEVELS))]
            out[i] = d
            past = np.roll(past, 1)
            past[0] = d
        return out

    def mults_per_symbol(self, c_in=1):
        return self.ffe.taps * c_in + self.b


def viterbi(z, alpha):
    """MLSE for z[n] = s[n] + sum_k alpha_k s[n-k] + white noise, s in LEVELS. State = base-4
    digits of the last len(alpha) symbols (most recent first); 4 predecessors per state."""
    z = np.asarray(z, np.float64)
    N, L, m = len(z), LEVELS, len(alpha)
    S, hi = 4 ** m, 4 ** (m - 1)
    states = np.arange(S)
    digits = np.stack([(states // 4 ** (m - 1 - k)) % 4 for k in range(m)], 1)   # [S, mem], col 0 = s[n-1]
    cur = states // hi                                     # newest symbol of state m
    prev = (states % hi)[:, None] * 4 + np.arange(4)[None]  # [S, 4] predecessor states
    # prediction for the transition prev -> m: s[n] = L[cur], past = digits of prev
    pred = L[cur][:, None] + (L[digits[prev]] * np.asarray(alpha)).sum(-1)          # [S, 4]
    metric = np.zeros(S)
    back = np.empty((N, S), dtype=np.int8)
    for n in range(N):
        tot = metric[prev] + (z[n] - pred) ** 2             # [S, 4]
        back[n] = np.argmin(tot, 1)
        metric = tot[states, back[n]]
        metric -= metric.min()
    s = np.empty(N, dtype=np.int64)
    st = int(np.argmin(metric))
    for n in range(N - 1, -1, -1):
        s[n] = cur[st]
        st = prev[st, back[n, st]]
    return L[s]


class FFEMLSE:
    def __init__(self, taps=15, spacing="T", mem=1, alphas=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)):
        """mem: memory of the partial-response target s[n] + a_1 s[n-1] + ... + a_mem s[n-mem]
        (4**mem Viterbi states). mem=1 picks a_1 from the `alphas` grid (as before); mem>=2 fits the
        FFE and the monic target jointly by least squares (MMSE partial-response design)."""
        self.ffe, self.alphas, self.mem = FFE(taps, spacing), alphas, mem
        self.alpha = None

    def fit(self, x2, levels, n_idx):
        """Choose the target by the smallest residual of the shaped FFE (noise-whitening target)."""
        m = self.mem
        n_idx = n_idx[n_idx >= m]
        X = self.ffe.features(x2, n_idx)
        past = np.stack([levels[n_idx - k] for k in range(1, m + 1)], 1)           # [n, mem]
        if m == 1:
            best = None
            for a in self.alphas:
                t = levels[n_idx] + a * past[:, 0]
                w = _lstsq(X, t)
                mse = np.mean((_apply(X, w) - t) ** 2)
                if best is None or mse < best[0]:
                    best = (mse, np.array([a]), w)
            self.sigma2, self.alpha, self.ffe.w = best
        else:
            # X w - past a ~= s  ->  one LS over [X, -past]; the FFE output then targets s + past a
            w = _lstsq(np.concatenate([X, -past], 1), levels[n_idx])
            F = X.shape[1]
            self.alpha = w[F:-1].copy()
            self.ffe.w = np.concatenate([w[:F], w[-1:]])
            t = levels[n_idx] + past @ self.alpha
            self.sigma2 = float(np.mean((_apply(X, self.ffe.w) - t) ** 2))
        return self

    def decide(self, x2, n_idx):
        return viterbi(self.ffe.predict(x2, n_idx), self.alpha)

    def mults_per_symbol(self, c_in=1):
        return self.ffe.taps * c_in + 4 ** (self.mem + 1)


class VolterraMLSE:
    """Volterra equalizer (the least-squares feature model of p2eq.models.linear: linear taps +
    2nd/3rd-order symbol-centre kernels) shaped to a monic partial-response target
    s[n] + alpha_1 s[n-1] (+ alpha_2 s[n-2]), then the same Viterbi detector as FFEMLSE.
    The standard strongest classical receiver of 200G/lane EML demos ("VNLE + MLSE")."""

    def __init__(self, spec, mem=1, ridge=1e-6):
        from ..models.linear import LSEqualizer
        self.ls, self.mem, self.ridge = LSEqualizer(0, spec, ridge), mem, ridge
        self.alpha = None

    def fit(self, x2, levels, n_idx, chunk=8192):
        """Joint LS over [Volterra features, -past symbols] -> FFE weights and alpha (MMSE-PR)."""
        m = self.mem
        n_idx = n_idx[n_idx >= m]
        G = b = None
        for s0 in range(0, len(n_idx), chunk):
            idx = n_idx[s0:s0 + chunk]
            X = np.concatenate([self.ls.features(x2, idx),
                                -np.stack([levels[idx - k] for k in range(1, m + 1)], 1)], 1)
            G = X.T @ X if G is None else G + X.T @ X
            b = X.T @ levels[idx] if b is None else b + X.T @ levels[idx]
        lam = self.ridge * np.trace(G) / len(G)
        w = np.linalg.solve(G + lam * np.eye(len(G)), b)
        self.ls.w, self.alpha = w[:-m], w[-m:].copy()
        return self

    def decide(self, x2, n_idx):
        return viterbi(self.ls.predict(x2, n_idx), self.alpha)

    def mults_per_symbol(self, c_in=1):
        return self.ls.mults_per_symbol() + 4 ** (self.mem + 1)


REFERENCE = {
    # name: (class, kwargs). Names starting with mimo3_ see the lane and its adjacent lanes,
    # mimoall_ every lane (same taps per input lane, each neighbour's window aligned to the same
    # absolute time: scripts/sim_baselines.py sets the shifts from the link's lane delays; before
    # 2026-11-08 the windows were not aligned); the rest see their own lane only.
    "ffe5": (FFE, {"taps": 5}),
    "ffe15": (FFE, {"taps": 15}),
    "ffe15_dfe2": (FFEDFE, {"taps": 15, "fb_taps": 2}),
    "ffe15_mlse1": (FFEMLSE, {"taps": 15}),
    "mimo3_ffe15": (FFE, {"taps": 15}),
    "mimo3_ffe15_mlse1": (FFEMLSE, {"taps": 15}),
    "mimoall_ffe15_mlse1": (FFEMLSE, {"taps": 15}),
    # longer memory (stress cases: 400G/lane, chirped EML): 2-tap MLSE (16 states), 31-tap FFE
    "ffe15_mlse2": (FFEMLSE, {"taps": 15, "mem": 2}),
    "ffe31_mlse1": (FFEMLSE, {"taps": 31}),
    "ffe31_mlse2": (FFEMLSE, {"taps": 31, "mem": 2}),
    "mimoall_ffe15_mlse2": (FFEMLSE, {"taps": 15, "mem": 2}),
    # Volterra (same features as the `volterra` LS baseline: 1026 linear taps, w2 = 5, w3 = 2) + MLSE
    "volterra_mlse1": (VolterraMLSE, {"spec": {"mem_self": 256, "w2": 5, "w3": 2}, "mem": 1}),
    "volterra_mlse2": (VolterraMLSE, {"spec": {"mem_self": 256, "w2": 5, "w3": 2}, "mem": 2}),
    # shorter Volterra (31 linear taps at T/2 ~ 15 symbols), the size used in most EML demos
    "volterra15_mlse1": (VolterraMLSE, {"spec": {"mem_self": 7, "w2": 5, "w3": 2}, "mem": 1}),
}


def reference_rows(name, lane, n_lanes):
    """Input lanes of a reference equalizer for output `lane`."""
    if name.startswith("mimo3_"):
        return [r for r in (lane - 1, lane, lane + 1) if 0 <= r < n_lanes]
    if name.startswith("mimoall_"):
        return list(range(n_lanes))
    return [lane]
