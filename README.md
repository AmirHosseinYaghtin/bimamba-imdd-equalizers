# Bidirectional selective state-space equalizers for 800G-FR4 IM/DD links

Code, results and trained models for the paper

> A. Yaghtin, S. M. Saraee, A. Gholipour and H. Malek, "Bidirectional selective state-space
> equalizers for 800G-FR4 IM/DD links" (submitted).

The repository contains a simulator of an 800G-FR4 intensity-modulation/direct-detection link
(4 CWDM lanes of 113.4375 GBd PAM-4 over 2 km of standard single-mode fibre), the neural
equalizers compared in the paper (BiMamba, TCNN and BiLSTM), the classical receivers (FFE,
FFE+DFE, FFE+MLSE, Volterra, Volterra+MLSE and their multi-lane versions), the training and test
protocol, the results of every run reported in the paper, and the scripts that turn those results
into the paper's figures, tables and numbers.

## Contents

| Path | What it is |
|---|---|
| `p2eq/sim/` | link simulator: transmitter (DAC, driver, MZM or EML), fibre, crosstalk, receiver (photodiode, TIA, ADC), noise sources; presets in `configs/sim/` |
| `p2eq/sim/equalizers.py` | classical receivers (FFE, FFE+DFE, FFE+MLSE, Volterra(+MLSE), MIMO versions) |
| `p2eq/models/` | BiMamba (`bimamba.py`), TCNN (`tcnn.py`), BiLSTM (`rnn.py`) |
| `p2eq/train_sim.py` | training and test on the simulator (BER and sensitivity versus received power) |
| `p2eq/complexity.py` | real multiplications per symbol |
| `configs/dc/` | network configurations (`<family>_1_{xs,s,m,l}` and `<family>_1` = xl; `bimamba_1_m_fwd` / `_lti`: ablation) |
| `scripts/` | training (`train.py`, `paper_run.sh`), classical receivers (`sim_baselines.py`, `paper_baselines.sh`), inference margin study (`eval_margin.py`), simulator checks (`sim_sanity.py`, `sim_calibrate.py`, `dc_sanity.py`), data export (`sim_export.py`) |
| `tests/` | simulator validation checks (`test_sim.py`), model checks (`test_models.py`) |
| `results/` | results of every data-centre run (the paper's runs are those named `*_final*`, plus the `dcbaseline_*` classical receivers): `config.json` (full configuration), `log.txt`, `results.json` (BER per lane and received power, sensitivities); `results/margin/`: margin study |
| `paper/` | `data_summary.json` (all results used in the paper, in one file) and the scripts in `paper/figures/` that produce the figures, tables and quoted numbers |

The trained models (`best.pt` of every final run, 62 MB) are attached to the GitHub release as
`bimamba-imdd-equalizers_models_v1.0.zip`. Unzip it in the repository root: it adds `best.pt` to
the matching folders in `results/`.

## Installation

Tested with Python 3.12 and PyTorch 2. Install PyTorch for your machine first (https://pytorch.org), then

```
pip install -r requirements.txt
```

BiMamba runs much faster with the fused selective-scan kernel of
[mamba-ssm](https://github.com/state-spaces/mamba) (Linux, NVIDIA GPU):

```
pip install mamba-ssm --no-build-isolation
```

Without it, BiMamba uses an exact pure-PyTorch scan (same parameters, same output), which is slow
and needs much more GPU memory; it is fine for the tests and small runs.
`scripts/build_mamba_wheel.sh` builds a mamba-ssm wheel for selected GPU architectures only, which
is much faster than the default build.

## Checks

```
python tests/test_sim.py        # simulator validation checks (numpy, about a minute)
python tests/test_models.py     # model checks; on a GPU with mamba-ssm: kernel == reference scan
python scripts/dc_sanity.py     # tiny end-to-end training and test runs
```

## Using the simulator

```python
from p2eq.sim import Link, load_link_config
link = Link(load_link_config("fr4_200g"))
out = link.simulate(4096, rop_dbm=-6, seed=1, batch=8)
# out["x"]: [8, 4, 8192] received samples (2 per symbol); out["levels"]: [8, 4, 4096] PAM-4 levels
```

Every parameter and its default is in `p2eq/sim/config.py`; the presets in `configs/sim/` are
`fr4_200g` (main link), `fr4_400g` (212.5 GBd) and `dr4_200g`.
`scripts/sim_export.py` writes simulated data sets to `.npy` files.

## Reproducing the results

All commands run from the repository root.

**One run exactly as in the paper.** Every run folder in `results/` holds its full configuration,
so it can be repeated with

```
python scripts/train.py --config results/<run>/config.json --seed <seed>
```

where `<seed>` is the `s<seed>` in the folder name. The new run is written to a new folder in
`results/`.

**New runs with the paper's settings:**

```
bash scripts/paper_run.sh configs/dc/bimamba_1_m.yaml main 0      # <config> <scenario> <seed>
bash scripts/paper_baselines.sh main                              # classical receivers
```

Scenarios: `main` (MZM), `eml` (chirp-free EML), `eml-a1` (chirped EML), `400g` (212.5 GBd),
and the crosstalk cases `xo20`, `xo12` (optical) and `xe25`, `xe17` (electrical). The paper's
networks were trained with seeds 0-4 (BiMamba-m, TCNN-l, BiLSTM-m), 0-2 (xl models and ablation)
or 0 (all others). A final run took up to about 3 h on one RTX 3080/4090-class GPU with mamba-ssm.

**Inference margin study** (windowed models, no retraining):

```
python scripts/eval_margin.py --run-dirs results/<run> ...
```

**Figures, tables and numbers of the paper:**

```
cd paper
python figures/build_summary.py .. data_summary.json   # rebuild data_summary.json from results/ (optional)
python figures/make_figures.py data_summary.json       # Figs. 1 and 2: fig_ber.pdf, fig_complexity.pdf
python figures/seed_stats.py data_summary.json         # seed statistics, ablation, t-tests
python figures/text_numbers.py                         # numbers quoted in the results
cd ..
python paper/figures/xt_pr_numbers.py                  # crosstalk and network + MLSE sections
python paper/figures/noise_budget.py                   # noise budget of the main link
```

`seed_stats.py` needs SciPy, the figure script Matplotlib.

## Licence

MIT; see `LICENSE`.

## Citation

If you use this code or the trained models in your research, please cite:

```bibtex
@article{yaghtin2026bimamba,
  title   = {Bidirectional selective state-space equalizers for 800G-FR4 IM/DD links},
  author  = {Yaghtin, Amirhosein and Saraee, S. Mahsa and Gholipour, Alireza and Malek, Hamed},
  note    = {Submitted to Scientific Reports},
  year    = {2026}
}
```