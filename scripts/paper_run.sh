#!/usr/bin/env bash
# Train and test one network as in the paper's final runs.
#
#     bash scripts/paper_run.sh <config> <scenario> <seed> [extra overrides ...]
#     bash scripts/paper_run.sh configs/dc/bimamba_1_m.yaml main 0
#     bash scripts/paper_run.sh configs/dc/bimamba_1_m.yaml eml-a1 3
#
# Scenarios (paper section in brackets):
#   main    MZM transmitter, 113.4375 GBd                  (main link)
#   eml     chirp-free EML (alpha = 0)                     (EML transmitters)
#   eml-a1  chirped EML (alpha = +1)                       (EML transmitters)
#   400g    212.5 GBd, 400G per lane                       (400G configuration)
#   xo20 / xo12   optical crosstalk -20 / -12 dB            (joint processing of the four lanes)
#   xe25 / xe17   electrical crosstalk -25 / -17 dB         (joint processing of the four lanes)
# Final-run settings: 40k-step budget, schedule and early stopping on the validation MSE,
# 16 validation crops, test of 10 noise draws x 71,000 symbols per lane and received power.
# Variants used in the paper (extra overrides win over the defaults):
#   network + MLSE:   ... train.target=pr1 name=dc_<config>_<scenario>_pr1_final
#   longer training:  ... train.max_steps=80000 name=dc_<config>_<scenario>_final80k
# Run from the repository root. Writes results/dc_<config>_<scenario>_final_s<seed>_<hash>_<time>/.
set -euo pipefail
set -f                      # the overrides contain [...]: no filename globbing
CONFIG=${1:?config}; ST=${2:?scenario}; SEED=${3:?seed}; shift 3
source "$(dirname "$0")/scenario.sh" "$ST"
FIN="train.max_steps=40000 train.sched_metric=mse train.early_stop_metric=mse data.val_crops=16 eval.symbols=71000 eval.noise_seeds=10 name=dc_$(basename "$CONFIG" .yaml)_${ST}_final"
python scripts/train.py --config "$CONFIG" --seed "$SEED" --set $XS $FIN "$@"
