#!/usr/bin/env bash
# Classical receivers of the paper on one scenario (CPU), same test segments as the networks.
#
#     bash scripts/paper_baselines.sh <scenario> [baseline ...]
#     bash scripts/paper_baselines.sh main
#     bash scripts/paper_baselines.sh xo12 ffe15_mlse1 mimo3_ffe15_mlse1 mimoall_ffe15_mlse1
#
# Scenarios as in scripts/paper_run.sh. Default baselines: FFE, FFE+DFE, FFE+MLSE, FFE31+MLSE2,
# Volterra and the Volterra+MLSE variants. Writes results/dcbaseline_<name>_<preset>_<time>/.
set -euo pipefail
set -f
ST=${1:?scenario}; shift
source "$(dirname "$0")/scenario.sh" "$ST"
BL=${*:-ffe15 ffe15_dfe2 ffe15_mlse1 ffe31_mlse2 volterra volterra15_mlse1 volterra_mlse1 volterra_mlse2}
python scripts/sim_baselines.py --baseline $BL --set $XS eval.symbols=71000 eval.noise_seeds=10
