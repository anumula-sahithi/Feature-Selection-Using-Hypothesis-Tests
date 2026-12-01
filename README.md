# Feature Selection Using Hypothesis Tests: When Do False-Alarm Guarantees Hold?

**Authors:** Anumula Venkata Sai Sree Sahithi, Keerthi Seela, Vipin Akshay Sri Sai Madasu (IIIT Hyderabad)

This repository contains the code and results for our study of hypothesis tests for feature selection. For each feature of a linear model we test whether its coefficient is zero given the other features, and keep the feature only if the test rejects. We compare the classical tests (GLRT, Wald, Score, partial F), a robust test (HC3), permutation tests (column shuffle, Freedman–Lane) and the wild bootstrap. We ask which of them keep their false-alarm guarantee, under which conditions, and what happens when those conditions fail. The evidence comes from synthetic data (known truth), California Housing data (unknown truth), and California data with added columns whose effect is known to be zero.

## Repository layout

```
├── california/     California Housing analysis, Steps 1–14
│   ├── step_*.py         scripts
│   ├── *.csv, *.png      saved results
│   └── logs/             logs of the full runs
├── synthetic/      Synthetic experiments, Steps 1–18
│   ├── step_*.py         scripts (plus verify_permutation.py)
│   ├── *.csv, *.png      saved results
│   └── logs/             logs of the full runs
├── paper/          make_paper_figures.py (rebuilds the paper's figures from the saved results)
├── requirements.txt
└── README.md
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Data
The California analysis needs `train.csv` (37,137 rows; columns `id, MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude, MedHouseVal`). This is a Kaggle-hosted dataset derived from the original California Housing data. It is not included here; download it from Kaggle and place it in the `california/` folder. Check that it is the same file:

```bash
md5sum california/train.csv   # expected: 3ab897df5c8d4683d8a34eafcef1826e
```

The synthetic experiments generate their own data and need no download.

## Running

Run each script from its own folder (`cd california` or `cd synthetic`), in step order: some later steps read results saved by earlier ones. Each script saves its results next to it. Keep the folder layout as it is: California Steps 10, 12, 13 and 14 import code from `../synthetic/`.

Many of the later scripts accept a mode argument, for example:

```bash
cd california
python3 step_12_permutation_real.py check   # built-in correctness checks; should end with ALL CHECKS PASSED
python3 step_12_permutation_real.py smoke   # quick small run, saves nothing
python3 step_12_permutation_real.py         # full run, saves CSVs and figures
```

- `check` mode: California Steps 10–14; synthetic Steps 12c, 13–18.
- `smoke` mode: California Steps 10–12 and 14; synthetic Steps 12, 12b, 12c, 13–18.
- `synthetic/verify_permutation.py` runs its own checks (17).
- All other scripts run directly with `python3 <script>.py`. The usage notes at the top of each script give the details.

All random seeds are fixed, so the full runs reproduce the saved results. `python3 paper/make_paper_figures.py` rebuilds the paper's three figures from them.

## Where each result comes from

| Paper section | Scripts | Main results |
|---|---|---|
| Classical tests, sample size (V-A) | `synthetic/step1_generate.py` … `step_7_plot.py`, `step_11_permutation_glrt.py`, `step_14_convergence.py` | `synthetic/simulation_summary.csv`, `step14_calibration.csv` |
| Changing variance, Proposition 1 (V-B) | `synthetic/step_12_freeman_lane.py`, `step_12b_wild_bootstrap.py`, `step_12c_power.py`, `step_14_convergence.py` | `synthetic/step12_calibration.csv`, `step12b_calibration.csv`, `step14_calibration.csv` |
| Redundancy and suppressors (V-C) | `synthetic/step_13_redundancy.py`, `step_18_suppressor.py` | `synthetic/step13_*.csv`, `step18_*.csv` |
| Multiple testing and cost (V-D) | `synthetic/step_8_multiple.py`, `step_9_error.py`, `step_15_computational_efficiency.py`, `step_17_subset_testing.py` | `synthetic/multiple_testing_results.csv`, `step15_*.csv`, `step17_subset_testing.csv` |
| Naive selection vs tests (V-E) | `synthetic/step_16_naive_vs_tests.py` | `synthetic/step16_*.csv` |
| Permutation basics | `synthetic/step_10_two_sample.py`, `step_11_permutation_glrt.py`, `verify_permutation.py` | `synthetic/step10_*.csv`, `step11_*.csv` |
| California: one observation (V-F) | `california/step_5_classical_robust.py`, `step_6_hc3.py`, `step_8_influence.py`, `step_inspect.py`, `step_10_wild_bootstrap_real.py`, `step_11_save_diagnostics.py` | `california/step10_final_comparison.csv`, `step11_*.csv`, `influence_*.csv` |
| California: permutation vs asymptotic (V-G) | `california/step_12_permutation_real.py` | `california/step12r_*.csv`, `step12r_*.png` |
| California: cleaning rules, effect sizes (V-H) | `california/step_12_permutation_real.py`, `step_13_effect_size.py` | `california/step12r_sensitivity.csv`, `step13_effect_sizes.csv` |
| Semi-synthetic California (V-I) | `california/step_14_california_extensions.py` | `california/step14_*.csv`, `step14_*.png` |
