"""Building blocks of the link simulator. Every function works on arrays of shape
[batch, lanes, time] and takes the array backend `B` as its first argument, so the same
code runs on numpy and on PyTorch.

Conventions: numpy FFT sign (X(f) = sum x(t) e^{-j 2 pi f t}); frequencies from
B.fftfreq; optical fields are complex envelopes in sqrt(W); currents in A.
All filters are applied by FFT on a periodic (circular) record, so the simulator drops
`guard` symbols at each end of every crop."""
import math

import numpy as np

C_LIGHT = 299_792_458.0
Q_E = 1.602176634e-19


# --------------------------------------------------------------------------- filters
def butterworth_response(B, f, f3db_hz, order):
    """Analog Butterworth low-pass H(j 2 pi f): magnitude AND phase (group delay), so pulse
    shapes and timing are realistic. |H(f3db)|^2 = 1/2 exactly."""
    if f3db_hz is None:
        return None
    s = 1j * f / f3db_hz                                   # normalised Laplace variable
    h = 1.0
    for k in range(1, order + 1):
        p = complex(np.exp(1j * np.pi * (2 * k + order - 1) / (2 * order)))   # left-half-plane poles
        h = h * (-p) / (s - p)
    return h


def apply_freq(B, x, H):
    """Filter the last axis of real or complex x with frequency response H (None = pass)."""
    if H is None:
        return x
    y = B.ifft(B.fft(x) * H)
    return y if _is_complex(B, x) else B.real(y)


def _is_complex(B, x):
    if B.name == "numpy":
        return np.iscomplexobj(x)
    return x.is_complex()


# --------------------------------------------------------------------------- symbols
GRAY = np.array([0, 1, 3, 2], dtype=np.int64)       # same table as Phase 1 (p2eq.dsp)


def symbols_to_levels(idx):
    return 2.0 * np.asarray(idx, dtype=np.float64) - 3.0


# --------------------------------------------------------------------------- transmitter
def tx_ffe(levels, taps):
    """Symbol-spaced FIR pre-emphasis on the levels (numpy, before upsampling). The main tap
    is the largest; the output is circular like the rest of the simulator."""
    if not taps:
        return levels
    taps = np.asarray(taps, dtype=np.float64)
    main = int(np.argmax(np.abs(taps)))
    out = np.zeros_like(levels)
    for k, t in enumerate(taps):
        out += t * np.roll(levels, k - main, axis=-1)
    return out


def zero_order_hold(B, x, sps):
    """[.., N] -> [.., N*sps]: each value held for one symbol (an ideal DAC at 1 sample/symbol)."""
    if B.name == "numpy":
        return np.repeat(x, sps, axis=-1)
    return x.repeat_interleave(sps, dim=-1)


def quantization_noise(B, x, enob, gen, full_scale=1.0):
    """Clip to +-full_scale and add the noise of an ENOB-bit quantizer (uniform, variance
    step^2/12). Modelled as additive noise so a fractional ENOB is meaningful."""
    x = B.clip(x, -full_scale, full_scale)
    if enob is None:
        return x
    step = 2.0 * full_scale / 2.0 ** enob
    return x + (B.rand(gen, tuple(x.shape)) - 0.5) * step


def modulate(B, u, mod):
    """Normalised drive u (about -1..+1) -> optical field envelope with unit peak transmission.
    mzm   : push-pull, chirp-free. phase x = (pi/4) * swing * u, power = (1 + sin 2x)/2.
    linear: power = (1 + m u)/2 with m = (ER-1)/(ER+1) (ideal; for validation).
    eml   : power = exp(ln(ER)/2 * (u - 1)), phase = chirp/2 * ln(power)."""
    if mod.kind == "mzm":
        x = (B.pi / 4.0) * mod.swing * u
        return B.sin(B.pi / 4.0 + x) + 0j          # field = sin(pi/4 + x); |.|^2 = (1 + sin 2x)/2
    if mod.kind == "linear":
        er = 10 ** (mod.er_db / 10)
        m = (er - 1) / (er + 1)
        return B.sqrt(B.clip(0.5 * (1.0 + m * u), 0.0, None)) + 0j
    if mod.kind == "eml":
        er = 10 ** (mod.er_db / 10)
        lnp = 0.5 * math.log(er) * (u - 1.0)
        return B.exp(0.5 * lnp + 1j * 0.5 * mod.chirp * lnp)
    raise ValueError(mod.kind)


def static_levels(mod):
    """Settled optical power of the four PAM-4 levels (u = -1, -1/3, 1/3, 1), relative units,
    from the modulator's static transfer curve. Gives ER (outer levels) and OMA / average."""
    from .backend import NumpyBackend
    u = np.array([-1.0, -1 / 3, 1 / 3, 1.0])
    p = np.abs(modulate(NumpyBackend(), u, mod)) ** 2
    return {"power": p, "er_db": float(10 * np.log10(p[3] / p[0])), "oma_over_avg": float((p[3] - p[0]) / p.mean())}


def predistorted_levels(mod):
    """Drive levels (in the -3..+3 level scale) whose STATIC optical powers are equally spaced
    between the outer levels: the inverse of the modulator curve at the two inner levels
    (bisection on the monotonic static curve). Returns array [4] for levels -3, -1, 1, 3."""
    from .backend import NumpyBackend
    nb = NumpyBackend()
    p = lambda u: float(np.abs(modulate(nb, np.array([u]), mod))[0] ** 2)
    lo, hi = p(-1.0), p(1.0)
    out = [-1.0]
    for k in (1, 2):
        target, a, b = lo + k / 3 * (hi - lo), -1.0, 1.0
        for _ in range(60):
            m = 0.5 * (a + b)
            a, b = (m, b) if p(m) < target else (a, m)
        out.append(0.5 * (a + b))
    out.append(1.0)
    return 3.0 * np.asarray(out)


def map_levels(levels, table):
    """Replace levels -3, -1, 1, 3 by table[0..3] (numpy)."""
    return np.asarray(table)[np.rint((np.asarray(levels) + 3.0) / 2.0).astype(np.int64)]


def mzm_extinction_db(swing):
    """Static ER of the push-pull MZM curve at full drive u = +-1 (validation check 4)."""
    s = math.sin(math.pi / 2 * swing)
    return 10 * math.log10((1 + s) / (1 - s))


# --------------------------------------------------------------------------- fibre
def dispersion_ps_nm_km(lam_nm, lambda0_nm, s0):
    """Standard SSMF O-band formula D = S0/4 * lambda * (1 - (lambda0/lambda)^4)."""
    return s0 / 4.0 * lam_nm * (1.0 - (lambda0_nm / lam_nm) ** 4)


def group_delay_ps(lam_nm, lambda0_nm, s0, length_km):
    """Group delay tau(lambda) = L * S0/8 * (lambda - lambda0^2/lambda)^2 (d tau / d lambda = L D)."""
    return length_km * s0 / 8.0 * (lam_nm - lambda0_nm ** 2 / lam_nm) ** 2


DISPERSION_SIGN_CONSISTENT = True      # see fibre_response; pon/pon_link.py checks this flag


def fibre_response(B, f, lam_nm, fib):
    """Per-lane linear fibre transfer: chromatic dispersion exp(j beta2/2 w^2 L) and, if
    enabled, the lane's group delay relative to the mean of all lanes. Returns [L, T]."""
    lam = np.asarray(lam_nm, dtype=np.float64)
    D = dispersion_ps_nm_km(lam, fib.lambda0_nm, fib.s0_ps_nm2_km) * 1e-6          # s/m^2
    beta2 = -D * (lam * 1e-9) ** 2 / (2 * np.pi * C_LIGHT)                             # s^2/m
    L = fib.length_km * 1e3
    tau = group_delay_ps(lam, fib.lambda0_nm, fib.s0_ps_nm2_km, fib.length_km) * 1e-12
    tau = tau - tau.mean() if fib.group_delay else np.zeros_like(tau)
    w = 2 * np.pi * f                                                                  # [T]
    # Dispersion phase -beta2/2 w^2 L: with the numpy FFT sign used here (X(f) = sum x e^{-j2pi f t},
    # fields e^{+j w t}) this is the sign consistent with the EML chirp phase +alpha/2 ln P in
    # modulate(), so a positive alpha with positive D gives the physical penalty. Before
    # 2026-11-12 the phase was +beta2/2 w^2 L, which made a configured chirp +a act as a physical
    # -a; chirp-free signals (real fields) are unaffected by the sign.
    rows = [B.exp(-1j * float(b2 / 2.0 * L) * w ** 2 - 1j * float(t) * w) for b2, t in zip(beta2, tau)]
    return B.stack(rows, 0)


def first_fading_null_hz(lam_nm, D_ps_nm_km, length_km):
    """First power-fading null of chirp-free IM/DD: f = sqrt(c / (2 |D| L lambda^2))."""
    D = abs(D_ps_nm_km) * 1e-6
    return math.sqrt(C_LIGHT / (2 * D * length_km * 1e3 * (lam_nm * 1e-9) ** 2))


# --------------------------------------------------------------------------- crosstalk
def neighbour_matrix(n_lanes, adjacent_db, nn_offset_db, power=True):
    """[L, L] coupling matrix with zeros on the diagonal: adjacent lanes at `adjacent_db`,
    next-nearest at adjacent_db - nn_offset_db, the rest zero. power=True gives a power ratio,
    otherwise an amplitude ratio."""
    M = np.zeros((n_lanes, n_lanes))
    if adjacent_db is None:
        return M
    to_lin = (lambda db: 10 ** (db / 10)) if power else (lambda db: 10 ** (db / 20))
    for k in range(n_lanes):
        for j in range(n_lanes):
            if abs(k - j) == 1:
                M[k, j] = to_lin(adjacent_db)
            elif abs(k - j) == 2:
                M[k, j] = to_lin(adjacent_db - nn_offset_db)
    return M


def mix_lanes(B, x, M):
    """x[:, k] += sum_j M[k, j] x[:, j] (lanes on axis 1). M zero -> x unchanged."""
    if not np.any(M):
        return x
    Mt = B.asarray(M)
    if B.name == "numpy":
        return x + np.einsum("kj,bjt->bkt", Mt, x)
    return x + B.t.einsum("kj,bjt->bkt", Mt.to(x.dtype), x)


def coupling_response(B, f, baud):
    """Capacitive/inductive coupling between adjacent electrical lines: a differentiator,
    normalised to |H| = 1 at the Nyquist frequency (scaled by the coupling level later)."""
    return 1j * f / (baud / 2.0)


def electrical_crosstalk(B, x, f, baud, level_db, nn_offset_db):
    """x [B, L, T] real: add each neighbour's signal through the high-pass coupling filter."""
    if level_db is None:
        return x
    M = neighbour_matrix(x.shape[1], level_db, nn_offset_db, power=False)
    coupled = apply_freq(B, x, coupling_response(B, f, baud))
    return x + (mix_lanes(B, coupled, M) - coupled)


# --------------------------------------------------------------------------- noise
def rin_factor(B, gen, shape, rin_db_hz, fs):
    """Multiplicative laser intensity noise 1 + n, white over the simulation band:
    var(n) = RIN * fs / 2 (single-sided RIN PSD)."""
    if rin_db_hz is None:
        return None
    sigma = math.sqrt(10 ** (rin_db_hz / 10) * fs / 2)
    return 1.0 + sigma * B.randn(gen, shape)


def thermal_sigma(noise_pa_rthz, fs):
    """Per-sample std of white input current noise with single-sided density i_n (A/rtHz)."""
    return noise_pa_rthz * 1e-12 * math.sqrt(fs / 2)


def shot_noise(B, gen, current, fs):
    """Signal-dependent shot noise: var = 2 q I (fs/2) per sample."""
    return B.sqrt(B.clip(Q_E * fs * current, 0.0, None)) * B.randn(gen, tuple(current.shape))


def dbm_to_w(dbm):
    return 1e-3 * 10 ** (np.asarray(dbm, dtype=np.float64) / 10)
