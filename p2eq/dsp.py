"""Receiver DSP shared by every Phase 2 model and baseline.

Ported unchanged from the Phase 1 notebook (onsite-train/tcnn-githublinked.ipynb, cell 8):
RRC pulse, unit-norm matched filter, PEAK scaling, Gray table, and `add_awgn` with MATLAB
awgn(x, snr, 'measured') semantics. numpy only, so it runs without PyTorch.

Index convention (same as Phase 1 and the MATLAB generator): the 8-samples/symbol
waveform has 8*N + 64 rows; symbol n peaks at sample 64 + 8n of conv(x8, H_RX)
(32 samples of TX-filter delay already inside x8, plus 32 from H_RX).
"""
import numpy as np

SPS, BETA, SPAN = 8, 0.25, 8
DELAY = SPS * SPAN            # 64: index of symbol 0 in conv(x8, H_RX)
LEVELS = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float32)
GRAY = np.array([0, 1, 3, 2], dtype=np.int64)   # Gray label for levels -3, -1, +1, +3


def rrc(beta=BETA, sps=SPS, span=SPAN):
    """Root-raised-cosine pulse, matching MATLAB rcosdesign(beta, span, sps, 'sqrt')."""
    t = np.arange(-span * sps / 2, span * sps / 2 + 1) / sps
    h = np.empty_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[i] = (1 - beta + 4 * beta / np.pi) / np.sqrt(sps)
        elif abs(abs(ti) - 1 / (4 * beta)) < 1e-12:
            # removable singularity at |t| = 1/(4 beta): L'Hopital (Phase 1 note: the
            # closed form printed in most references has the wrong sign here)
            x = 1 / (4 * beta)
            num = (np.pi * (1 - beta) * np.cos(np.pi * x * (1 - beta))
                   + 4 * beta * np.cos(np.pi * x * (1 + beta))
                   - 4 * beta * np.pi * (1 + beta) * x * np.sin(np.pi * x * (1 + beta)))
            h[i] = num / (-2 * np.pi) / np.sqrt(sps)
        else:
            h[i] = ((np.sin(np.pi * ti * (1 - beta)) + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta)))
                    / (np.pi * ti * (1 - (4 * beta * ti) ** 2)) / np.sqrt(sps))
    return h


H_TX = rrc()
H_RX = H_TX / np.linalg.norm(H_TX)
PEAK = float(np.convolve(H_TX, H_RX)[DELAY])


def symbols_to_levels(idx):
    """pam_symbols.csv holds indices 0..3; the PAM level is 2*s - 3."""
    return (2.0 * np.asarray(idx, dtype=np.float32) - 3.0).astype(np.float32)


def add_awgn(x, snr_db, rng, power=None):
    """Phase 1 main-folder `add_awgn`: noise variance = power / 10^(snr/10).

    Phase 2 change: `power` is a fixed per-channel reference (mean square of the noiseless
    photocurrent over the training segment) instead of the power of the slice itself, so
    the receiver noise level does not follow the data inside one crop. x: [T] or [T, C];
    power: scalar or [C]. Noise is independent per channel (one photodiode each)."""
    x = np.asarray(x, dtype=np.float64)
    if power is None:
        power = np.mean(x ** 2, axis=0)
    sigma = np.sqrt(np.asarray(power, dtype=np.float64) / 10.0 ** (snr_db / 10.0))
    return x + rng.standard_normal(x.shape) * sigma


def matched_2sps(x8, first_idx, nsym):
    """Matched filter at 8 sps, keep 2 samples/symbol, divide by PEAK (symbol units).

    x8: [T] or [T, C]; first_idx: index inside conv(x8, H_RX) of the first wanted symbol's
    peak. Returns [2*nsym] or [C, 2*nsym] float32; even outputs are symbol centres."""
    x8 = np.asarray(x8, dtype=np.float64)
    if x8.ndim == 1:
        m = np.convolve(x8, H_RX)
        return (m[first_idx:first_idx + SPS * nsym:SPS // 2] / PEAK).astype(np.float32)
    out = np.empty((x8.shape[1], 2 * nsym), dtype=np.float32)
    for c in range(x8.shape[1]):
        m = np.convolve(x8[:, c], H_RX)
        out[c] = m[first_idx:first_idx + SPS * nsym:SPS // 2] / PEAK
    return out


def receive(rx8, n0, nsym, snr_db, rng, power, guard=8, rows=None):
    """Noiseless 8-sps photocurrent -> + AWGN -> matched filter -> 2 sps, symbols [n0, n0+nsym).

    rx8: [8*N + 64, C] for the whole record; rows: channels to return (default all), with
    `power` given for all C channels. `guard` symbols on each side keep the 65-tap
    matched filter away from the slice edges (the fibre is already inside rx8, so no
    dispersion guard is needed). Slices that run past the record are zero-padded.
    snr_db=None gives the noiseless input. Returns [C, 2*nsym] float32."""
    T = rx8.shape[0]
    rows = list(range(rx8.shape[1])) if rows is None else list(rows)
    lo, hi = SPS * (n0 - guard), SPS * (n0 + nsym + guard) + DELAY + 1
    x = np.zeros((hi - lo, len(rows)))
    a, b = max(lo, 0), min(hi, T)
    x[a - lo:b - lo] = rx8[a:b][:, rows]          # slice time first: no full-array copy
    if snr_db is not None:
        x = add_awgn(x, snr_db, rng, np.asarray(power)[rows] if np.ndim(power) else power)
    return matched_2sps(x, DELAY + SPS * guard, nsym)


def hard_decision(y):
    """Nearest PAM-4 level index (0..3) of a soft estimate."""
    y = np.asarray(y)
    return np.abs(y[..., None] - LEVELS).argmin(-1)


def bit_errors(y_hat, levels):
    """(Gray bit errors, bits) between soft estimates and true levels (same shape)."""
    h = hard_decision(y_hat)
    t = ((np.asarray(levels) + 3) / 2).astype(np.int64)
    x = GRAY[h] ^ GRAY[t]
    return int(((x >> 1) & 1).sum() + (x & 1).sum()), 2 * t.size


def gray_bits(levels):
    """[..., 2] bit labels (MSB, LSB) of PAM-4 levels under the Gray table."""
    g = GRAY[((np.asarray(levels) + 3) / 2).astype(np.int64)]
    return np.stack([(g >> 1) & 1, g & 1], -1)
