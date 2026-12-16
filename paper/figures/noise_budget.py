# Noise budget of the MZM link at the ADC output (quoted in Section VI-A).
# Each noise source is switched on alone; its power is the variance of (noisy - noiseless) ADC samples.
# python paper/figures/noise_budget.py   (run from phase2/)
import copy, sys
import numpy as np
sys.path.insert(0, ".")
from p2eq.sim.dataset import make_link

base = make_link({"preset": "fr4_200g"})
OFF = {"tx": {"dac_enob": None}, "laser": {"rin_db_hz": None},
       "rx": {"shot_noise": False, "tia_noise_pa_rthz": None, "adc_enob": None}}
SRC = {"DAC quantization": {"tx": {"dac_enob": 5.5}}, "laser RIN": {"laser": {"rin_db_hz": -145.0}},
       "shot noise": {"rx": {"shot_noise": True}}, "TIA thermal noise": {"rx": {"tia_noise_pa_rthz": 17.0}},
       "ADC quantization": {"rx": {"adc_enob": 5.5}}}

def merge(a, b):
    a = copy.deepcopy(a)
    for k, v in b.items():
        a.setdefault(k, {}).update(v)
    return a

for rop in (-7.6, -6.0):          # sensitivity of Volterra15+MLSE at 4.85e-3 / 2.4e-4
    var = {}
    for name, on in SRC.items():
        o = base.with_(**merge(OFF, on)).simulate(8192, rop, seed=3, batch=2, return_clean=True)
        var[name] = float(np.var(o["x"] - o["x_clean"]))
    tot = sum(var.values())
    print(f"ROP {rop} dBm:", ", ".join(f"{k} {100 * v / tot:.1f}%" for k, v in var.items()))
