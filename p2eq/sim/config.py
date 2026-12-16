"""All parameters of the data-centre link simulator, grouped by block.

Calibration (validation check 10, 2026-11-04): the five component bandwidths were scaled by
1.05 from the first guesses so that the transmitter penalty with the IEEE reference receiver
(15-tap FFE) is 2.45 dB, inside the 802.3dj limit of 2.8 dB for the 2 km inner-code PMDs.
Thermal noise is the measured 17 pA/rtHz, which leaves the receiver about 4 dB better than
the spec's worst-case sensitivity (a good, not a worst-case, receiver).

Defaults are the spec's "main" configuration: 800G-FR4 class, 4 lanes x 200G PAM-4
(113.4375 GBd) on the CWDM4 grid over 2 km SSMF. Values the spec marks *assumed* are
starting points to be tuned in calibration (validation check 10). A value of None for a
bandwidth means "no filter" (ideal block). Units are in the field names.

Configs are plain YAML (`sim:` block of a training config, or configs/sim/*.yaml):
nested keys match the dataclass fields, e.g. {modulator: {swing: 0.35}}.
"""
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import List, Optional

import yaml


@dataclass
class Lanes:
    wavelengths_nm: List[float] = field(default_factory=lambda: [1271.0, 1291.0, 1311.0, 1331.0])
    layout: str = "wdm"              # wdm (FR: one fibre, mux/demux) | parallel (DR: one fibre per lane)
    rop_offset_db: Optional[List[float]] = None  # per-lane offset added to every requested ROP (dB);
                                                 # e.g. [0, 8, 0, 8]: lanes 1 and 3 arrive 8 dB stronger
                                                 # (unequal-power aggressors, as in the IEEE receiver test)


@dataclass
class Signal:
    baud: float = 113.4375e9         # symbols/s (802.3dj 2 km PMDs, KP4 + inner Hamming code)
    sps: int = 4                     # simulation samples per symbol (validation check 7: 4 == 8)
    out_sps: int = 2                 # ADC samples per symbol handed to the equalizers
    guard: int = 64                  # extra symbols each side of a crop (circular FFTs wrap there)


@dataclass
class Transmitter:
    tx_ffe: Optional[List[float]] = None   # symbol-spaced pre-emphasis taps (main tap = largest); None = off
    level_predistort: bool = False         # Tx DSP picks the 4 drive levels so the STATIC optical levels are
                                           # equally spaced (undoes the modulator curve, as real 200G DSPs do
                                           # to meet the RLM spec); dynamic effects are left untouched
    dac_enob: Optional[float] = 5.5        # assumed; None = no quantization noise
    dac_bw_ghz: Optional[float] = 58.0     # calibrated (check 10); 2nd-order Butterworth
    dac_order: int = 2
    driver_bw_ghz: Optional[float] = 63.0  # calibrated (check 10)
    driver_order: int = 2


@dataclass
class Laser:
    rin_db_hz: Optional[float] = -145.0    # assumed (spec limit RIN x OMA <= -137 dB/Hz); None = off


@dataclass
class Modulator:
    kind: str = "mzm"                # mzm (push-pull, chirp-free sin^2 curve) | eml (exponential, chirp) | linear (ideal)
    swing: float = 0.3               # MZM: drive Vpp / Vpi (0.3 -> ER ~ 4.5 dB)
    er_db: float = 4.5               # linear: extinction ratio; eml: ER at full swing
    chirp: float = 0.0               # eml only: alpha factor
    bw_ghz: Optional[float] = 63.0   # calibrated (check 10; SiPh class); acts on the drive voltage
    order: int = 2
    launch_dbm: float = 2.0          # average launch power per lane (802.3dj 2 km: -2.1 .. +4 dBm)


@dataclass
class Fibre:
    length_km: float = 2.0
    alpha_db_km: float = 0.4         # assumed (spec max 0.5 dB/km cabled); only affects the link-budget report
    lambda0_nm: float = 1312.0       # zero-dispersion wavelength; corners 1300 / 1324
    s0_ps_nm2_km: float = 0.092      # dispersion slope at lambda0
    group_delay: bool = True         # lanes arrive with their true relative delay (matters for crosstalk)


@dataclass
class Crosstalk:
    optical_db: Optional[float] = None     # demux leakage of an ADJACENT lane (power ratio, dB); None = off
    optical_nn_offset_db: float = 10.0     # next-nearest lanes leak this much less
    tx_electrical_db: Optional[float] = None  # driver-array coupling, |H| at Nyquist (dB); None = off
    rx_electrical_db: Optional[float] = None  # TIA-array coupling, |H| at Nyquist (dB); None = off


@dataclass
class Receiver:
    demux_il_db: float = 1.5         # assumed; ROP is defined at the receiver input, before the demux
    responsivity: float = 0.8        # A/W, assumed
    tia_noise_pa_rthz: Optional[float] = 17.0   # input-referred thermal noise (Patel, JSSC 2022); None = off
    tia_bw_ghz: Optional[float] = 58.0  # calibrated (check 10)
    tia_order: int = 2
    tia_sat_ma: Optional[float] = 1.5   # assumed soft saturation of the AC photocurrent (tanh); None = off
    shot_noise: bool = True
    agc_rms_fraction: float = 0.5    # AGC: full scale = rms / fraction (0.5 -> full scale at 2 x rms)
    adc_bw_ghz: Optional[float] = 63.0  # calibrated (check 10)
    adc_order: int = 2
    adc_enob: Optional[float] = 5.5  # assumed; None = no quantization noise


@dataclass
class LinkConfig:
    lanes: Lanes = field(default_factory=Lanes)
    signal: Signal = field(default_factory=Signal)
    tx: Transmitter = field(default_factory=Transmitter)
    laser: Laser = field(default_factory=Laser)
    modulator: Modulator = field(default_factory=Modulator)
    fibre: Fibre = field(default_factory=Fibre)
    xtalk: Crosstalk = field(default_factory=Crosstalk)
    rx: Receiver = field(default_factory=Receiver)

    @property
    def n_lanes(self):
        return len(self.lanes.wavelengths_nm)

    @property
    def fs(self):
        return self.signal.baud * self.signal.sps

    def to_dict(self):
        return asdict(self)


def _merge(obj, upd):
    """Return a copy of dataclass `obj` with nested dict `upd` applied."""
    if not upd:
        return obj
    kw = {}
    names = {f.name for f in fields(obj)}
    for k, v in upd.items():
        if k not in names:
            raise KeyError(f"unknown simulator parameter '{k}' in {type(obj).__name__}")
        cur = getattr(obj, k)
        if isinstance(v, str) and (isinstance(cur, (int, float)) or cur is None):
            try:                     # PyYAML (YAML 1.1) reads '113.4375e9' as a string
                v = float(v)
            except ValueError:
                pass
        kw[k] = _merge(cur, v) if is_dataclass(cur) and isinstance(v, dict) else v
    return replace(obj, **kw)


def ideal(cfg=None):
    """Every block ideal: no filters, no noise, no quantization, linear modulator."""
    c = cfg or LinkConfig()
    return _merge(c, {
        "tx": {"dac_enob": None, "dac_bw_ghz": None, "driver_bw_ghz": None},
        "laser": {"rin_db_hz": None},
        "modulator": {"kind": "linear", "bw_ghz": None},
        "rx": {"tia_noise_pa_rthz": None, "tia_bw_ghz": None, "tia_sat_ma": None, "shot_noise": False,
               "adc_bw_ghz": None, "adc_enob": None},
    })


PRESET_DIR = Path(__file__).resolve().parents[2] / "configs" / "sim"


def load_link_config(spec=None, overrides=None):
    """spec: None (defaults), a preset name (configs/sim/<name>.yaml), a path, or a dict.
    A YAML file may say `base: <preset>` to start from another preset."""
    cfg = LinkConfig()
    if spec is None:
        d = {}
    elif isinstance(spec, dict):
        d = dict(spec)
    else:
        p = Path(spec)
        if not p.suffix:
            p = PRESET_DIR / f"{spec}.yaml"
        d = yaml.safe_load(p.read_text()) or {}
    if "preset" in d or "base" in d:
        cfg = load_link_config(d.pop("preset", None) or d.pop("base"))
        d.pop("base", None)
    return _merge(_merge(cfg, d), overrides)
