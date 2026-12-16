"""Metrics (numpy): Gray BER with error counts, NMSE, Gaussian-LLR GMI, required SNR."""
import numpy as np

from .dsp import LEVELS, bit_errors, gray_bits, GRAY

BIT_OF_LEVEL = np.stack([(GRAY >> 1) & 1, GRAY & 1], -1)       # [4 levels, 2 bits]
def logsumexp(a, axis):
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m, axis) + np.log(np.sum(np.exp(a - m), axis=axis))


FEC = {"HD-FEC 3.8e-3": 3.8e-3, "KP4 2.2e-4": 2.2e-4}


def ber_counts(y_hat, levels):
    e, b = bit_errors(y_hat, levels)
    return {"errors": e, "bits": b, "ber": e / b}


def nmse_db(y_hat, levels):
    return float(10 * np.log10(max(np.mean((y_hat - levels) ** 2), 1e-30) / np.mean(levels ** 2)))


def fit_gaussian(y_hat, levels):
    """Mean and variance of the soft output around each transmitted level."""
    mu = np.array([y_hat[levels == L].mean() for L in LEVELS])
    var = np.array([y_hat[levels == L].var() for L in LEVELS])
    return {"mu": mu.tolist(), "var": var.tolist()}


def gaussian_llr(y_hat, gauss):
    """Bit LLRs ln P(b=0)/P(b=1), equiprobable levels, Gaussian conditionals. -> [..., 2]"""
    mu, var = np.asarray(gauss["mu"]), np.asarray(gauss["var"])
    ll = -0.5 * (y_hat[..., None] - mu) ** 2 / var - 0.5 * np.log(2 * np.pi * var)   # [..., 4]
    out = []
    for i in range(2):
        z, o = BIT_OF_LEVEL[:, i] == 0, BIT_OF_LEVEL[:, i] == 1
        out.append(logsumexp(ll[..., z], -1) - logsumexp(ll[..., o], -1))
    return np.stack(out, -1)


def gmi_from_llr(llr, levels):
    """GMI [bits/symbol] = 2 - sum_i E[log2(1 + exp(-(1 - 2 b_i) LLR_i))]  (max 2 for PAM-4)."""
    b = gray_bits(levels)
    s = 1.0 - 2.0 * b
    return float(2.0 - np.sum(np.mean(np.logaddexp(0.0, -s * llr) / np.log(2.0), axis=tuple(range(llr.ndim - 1)))))


def required_snr(snrs, bers, threshold):
    """Lowest SNR at which BER falls below `threshold`, interpolated in log10(BER).
    None if never reached (or already below at the lowest SNR: returns that SNR as an upper bound)."""
    snrs, bers = np.asarray(snrs, float), np.maximum(np.asarray(bers, float), 1e-12)
    order = np.argsort(snrs)
    snrs, bers = snrs[order], bers[order]
    if bers[0] <= threshold:
        return float(snrs[0])
    for i in range(1, len(snrs)):
        if bers[i] <= threshold:
            l0, l1 = np.log10(bers[i - 1]), np.log10(bers[i])
            return float(snrs[i - 1] + (np.log10(threshold) - l0) / (l1 - l0) * (snrs[i] - snrs[i - 1]))
    return None
