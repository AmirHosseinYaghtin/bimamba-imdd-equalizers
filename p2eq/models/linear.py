"""Least-squares baselines (numpy): FFE, MIMO-FFE, Volterra, cross-channel Volterra.

All are linear in their parameters, so one routine fits them: build feature rows chunk
by chunk, accumulate the normal equations X^T X and X^T y, solve with a small ridge.
Inputs are the same 2-samples/symbol matched-filter outputs the networks see.

Feature spec (dict, every key optional):
    mem_self   two-sided memory in symbols on the output channel's own input
               (linear taps at 2 sps: 4*mem + 2)
    mem_cross  same for the other input rows (0 = unused; MIMO-FFE uses > 0)
    cross_rows which other rows get mem_cross taps (default: all of them)
    w2         2nd-order self kernel s[n+i]*s[n+j], |i|,|j| <= w2, i <= j, on
               symbol-centre samples
    w3         3rd-order self kernel on |i| <= w3 (i <= j <= k)
    w2x        cross-channel 2nd order s_self[n+i]*s_nb[n+j], |i|,|j| <= w2x, for the
               input rows listed in `neighbours`
A constant column is always included.
"""
import itertools
import numpy as np


def _windows(seq, centres, offsets):
    """seq[centres[:, None] + offsets[None, :]] with zero padding outside the sequence."""
    pad = int(np.max(np.abs(offsets))) + 1
    p = np.pad(np.asarray(seq, dtype=np.float64), (pad, pad))
    return p[centres[:, None] + offsets[None, :] + pad]


class LSEqualizer:
    def __init__(self, self_row, spec, ridge=1e-6):
        self.k, self.spec, self.ridge = self_row, dict(spec), ridge
        self.w = None

    def features(self, rx2, n_idx):
        """rx2: [C_in, 2*n] matched output of one segment; n_idx: symbol indices
        (segment coordinates). Returns [len(n_idx), F] float64."""
        sp, k = self.spec, self.k
        n_idx = np.asarray(n_idx)
        cols = [np.ones((len(n_idx), 1))]
        ms = sp.get("mem_self", 0)
        if ms:
            cols.append(_windows(rx2[k], 2 * n_idx, np.arange(-2 * ms, 2 * ms + 2)))
        mc = sp.get("mem_cross", 0)
        if mc:
            cross = sp.get("cross_rows") or [c for c in range(rx2.shape[0]) if c != k]
            for c in cross:
                if c != k:
                    cols.append(_windows(rx2[c], 2 * n_idx, np.arange(-2 * mc, 2 * mc + 2)))

        def sym(c, w):
            return _windows(rx2[c], 2 * n_idx, 2 * np.arange(-w, w + 1))

        w2 = sp.get("w2", 0)
        if w2:
            s = sym(k, w2)
            ij = [(i, j) for i in range(s.shape[1]) for j in range(i, s.shape[1])]
            cols.append(np.stack([s[:, i] * s[:, j] for i, j in ij], 1))
        w3 = sp.get("w3", 0)
        if w3:
            s = sym(k, w3)
            ijk = itertools.combinations_with_replacement(range(s.shape[1]), 3)
            cols.append(np.stack([s[:, i] * s[:, j] * s[:, l] for i, j, l in ijk], 1))
        w2x = sp.get("w2x", 0)
        if w2x:
            s = sym(k, w2x)
            for nb in sp.get("neighbours", []):
                t = sym(nb, w2x)
                cols.append((s[:, :, None] * t[:, None, :]).reshape(len(n_idx), -1))
        return np.concatenate(cols, 1)

    def fit(self, rx2, y, n_idx, chunk=8192):
        """rx2: [C_in, 2*n] segment input; y: [n] true levels; n_idx: training symbols."""
        G = b = None
        for s in range(0, len(n_idx), chunk):
            idx = n_idx[s:s + chunk]
            X = self.features(rx2, idx)
            G = X.T @ X if G is None else G + X.T @ X
            b = X.T @ y[idx] if b is None else b + X.T @ y[idx]
        lam = self.ridge * np.trace(G) / len(G)
        self.w = np.linalg.solve(G + lam * np.eye(len(G)), b)
        return self

    def predict(self, rx2, n_idx, chunk=8192):
        return np.concatenate([self.features(rx2, n_idx[s:s + chunk]) @ self.w
                               for s in range(0, len(n_idx), chunk)])

    def mults_per_symbol(self):
        """Real multiplications per output symbol: one per weight (bias excluded) plus the
        products forming the nonlinear features (1 per 2nd-order term, 2 per 3rd-order)."""
        sp = self.spec
        w2, w3, w2x = sp.get("w2", 0), sp.get("w3", 0), sp.get("w2x", 0)
        n2 = (2 * w2 + 1) * (2 * w2 + 2) // 2 if w2 else 0
        n3 = len(list(itertools.combinations_with_replacement(range(2 * w3 + 1), 3))) if w3 else 0
        n2x = (2 * w2x + 1) ** 2 * len(sp.get("neighbours", [])) if w2x else 0
        return (len(self.w) - 1) + n2 + 2 * n3 + n2x


# name: (input rows: "self" = output channel only, "all" = all six), feature spec.
# "adjacent" in `neighbours` / `cross_rows` is resolved per output channel (ch-1, ch+1 where they exist).
BASELINES = {
    "ffe":          ("self", {"mem_self": 256}),
    "mimo_ffe":     ("all",  {"mem_self": 256, "mem_cross": 32}),
    "mimo_ffe_3":   ("all",  {"mem_self": 256, "mem_cross": 32, "cross_rows": "adjacent"}),
    "volterra":     ("self", {"mem_self": 256, "w2": 5, "w3": 2}),
    "volterra_xch": ("all",  {"mem_self": 256, "w2": 5, "w3": 2, "w2x": 3, "neighbours": "adjacent"}),
}
