"""Packed data, splits, noise synthesis and model inputs (numpy only).

Pipeline for every crop or evaluation segment, per channel (Stage 3, section 1):
    noiseless 8-sps photocurrent (MATLAB file, fibre already applied)
    -> + AWGN (fixed per-channel power reference, independent per photodiode)
    -> Phase 1 RRC matched filter -> 2 samples/symbol / PEAK
Labels are the transmitted levels 2*s - 3 from pam_symbols.
"""
import json
from pathlib import Path

import numpy as np

from .dsp import receive, symbols_to_levels

GUARD = 1600          # symbols between train / val / test (> half receptive field, 767)
MF_GUARD = 8          # symbols of extra waveform around every slice, for the matched filter


def default_splits(n, kind="default"):
    """Time split, identical on all channels.

    default   : 200,000 symbols -> train [0,140000) val [141600,160000) test [161600,200000);
                other lengths use the same 70 / 10 / 20 % shape with the same guards.
    test_only : the whole record is test (independent-seed final test file)."""
    if kind == "test_only":
        return {"test": (0, n)}
    t1 = int(round(0.7 * n))
    v1 = int(round(0.8 * n))
    return {"train": (0, t1), "val": (t1 + GUARD, v1), "test": (v1 + GUARD, n)}


class Record:
    """One packed generator run: symbols + one noiseless waveform variant."""

    def __init__(self, packed_dir, variant="TX_CD_SPM_XPM", splits="default", power_span=None):
        d = Path(packed_dir)
        self.dir, self.variant = d, variant
        self.meta = json.loads((d / "meta.json").read_text())
        self.levels = symbols_to_levels(np.load(d / "pam_symbols.npy"))       # [N, C]
        self.x8 = np.load(d / f"{variant}.npy")                                # [8N+64, C] float32
        self.N, self.C = self.levels.shape
        self.splits = (default_splits(self.N, splits) if isinstance(splits, str)
                       else {k: tuple(v) for k, v in splits.items()})
        # fixed receiver noise reference: mean square of the noiseless photocurrent over
        # the training segment (whole record when there is none)
        a, b = power_span or self.splits.get("train", (0, self.N))
        seg = np.asarray(self.x8[64 + 8 * a: 64 + 8 * b], dtype=np.float64)
        self.power = np.mean(seg ** 2, axis=0)                                # [C]

    def set_power(self, power):
        """Use another record's noise reference (e.g. the training record's for a separate
        test file), so an SNR value means the same noise level everywhere."""
        self.power = np.asarray(power, dtype=np.float64)

    def segment(self, span, snr_db, seed, rows=None):
        """Noisy 2-sps matched-filter output for symbols [span) on the given channel rows.
        Returns [len(rows), 2 * (b - a)] float32. Deterministic in `seed`."""
        rows = list(range(self.C)) if rows is None else list(rows)
        rng = np.random.default_rng(seed)
        a, b = span
        return receive(self.x8, a, b - a, snr_db, rng, self.power, MF_GUARD, rows)


def io_rows(mode, out_ch, C=6, radius=1):
    """Input rows and output rows for one model application.

    single    : in [c]            out [c]
    joint     : in all C          out all C            (out_ch ignored)
    neighbors : in c-r .. c+r     out [c]   (-1 marks a missing neighbour at the band edge;
                                             its input is all zeros)"""
    if mode == "single":
        return [out_ch], [out_ch]
    if mode == "joint":
        return list(range(C)), list(range(C))
    if mode == "neighbors":
        return [r if 0 <= r < C else -1 for r in range(out_ch - radius, out_ch + radius + 1)], [out_ch]
    raise ValueError(mode)


def gather_rows(rx2_all, rows):
    """Pick input rows from a full [C, T] array; -1 rows become zeros."""
    out = np.zeros((len(rows), rx2_all.shape[1]), dtype=np.float32)
    for i, r in enumerate(rows):
        if r >= 0:
            out[i] = rx2_all[r]
    return out


class CropSampler:
    """Training / validation crops (numpy). Wrapped by a torch Dataset in train.py.

    Training: every item draws its SNR uniformly from `snr_range` (dB) and a fresh noise
    sample; the randomness is a function of (seed, epoch, item) so runs are reproducible.
    Validation: fixed SNR list and fixed noise; crops tile the span so that their centres
    (crop - 2*margin symbols each) cover it without overlap.
    """

    def __init__(self, rec, span, crop, stride, mode, radius=1, channels=None,
                 snr_range=None, snr_list=None, seed=0):
        self.rec, self.crop, self.mode, self.radius, self.seed = rec, crop, mode, radius, seed
        self.snr_range, self.snr_list = snr_range, snr_list
        chans = list(range(rec.C)) if channels is None else list(channels)
        starts = list(range(span[0], span[1] - crop + 1, stride))
        outs = [None] if mode == "joint" else chans
        snrs = [None] if snr_list is None else list(snr_list)
        self.items = [(s, c, q) for s in starts for c in outs for q in snrs]
        self.epoch = 0

    def __len__(self):
        return len(self.items)

    def get(self, i):
        n0, c, snr = self.items[i]
        if snr is None:                        # training item
            rng = np.random.default_rng([self.seed, self.epoch, i])
            snr = float(rng.uniform(*self.snr_range))
        else:                                  # fixed validation item
            rng = np.random.default_rng([self.seed, 10_000 + i])
        in_rows, out_rows = io_rows(self.mode, 0 if c is None else c, self.rec.C, self.radius)
        need = sorted({r for r in in_rows if r >= 0})
        x_need = receive(self.rec.x8, n0, self.crop, snr, rng, self.rec.power, MF_GUARD, need)
        lut = {r: k for k, r in enumerate(need)}
        x = np.zeros((len(in_rows), 2 * self.crop), dtype=np.float32)
        for k, r in enumerate(in_rows):
            if r >= 0:
                x[k] = x_need[lut[r]]
        y = self.rec.levels[n0:n0 + self.crop, out_rows].T.astype(np.float32)   # [Cout, crop]
        return x, y, snr
