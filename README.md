# Budget-Aware Temperature Scaling for Calibrating Monte Carlo Dropout

Code and result tables for the paper *Budget-Aware Temperature Scaling for Calibrating Monte Carlo Dropout*.

The repository holds the Python scripts that train the networks, store their MC-dropout logits and compute every
number in the paper, and the CSV files those scripts wrote. The stored logits themselves (several GB) and the
per-seed intermediate summaries are not included; the scripts regenerate them.

## Layout

```
code/                 Python scripts
results/main/         result tables for the main experiments (small benchmarks, CIFAR-10/100 ResNets)
results/reviewer/     large ResNet-18 runs (mixup, 200 epochs) and CIFAR-100-C summaries
results/uncertainty/  uncertainty-quantification analysis (NLL, ECE, error detection, mutual information)
```

## Pipeline

1. **Train and store logits.** `mcd_collect.py` trains an MC-dropout network (digits, MNIST-1D, CIFAR-10/100;
   MLP or ResNet-18; optional label smoothing, mixup, held-out classes, SVHN as OOD, Gaussian test noise) and stores
   the raw logits of every MC pass on validation and test inputs in an `.npz` file. `mcd_corrupt.py` adds
   CIFAR-100-C passes for a saved network. Run `python code/mcd_collect.py -h` for all options.
2. **Calibrate and evaluate** the stored passes (all post hoc, on the same dropout masks):
   - `mcd_budget.py`: budget-aware temperature scaling against T = 1, the deterministic-network temperature and the pooled fit.
   - `mcd_placement.py`: temperature on each pass vs. on the average, each with a pooled or budget-aware fit.
   - `mcd_calibrators.py`: other post-hoc calibrators (netcal) at each pass budget.
   - `mcd_adaptive.py`: adaptive stopping vs. a fixed number of passes.
   - `mcd_analyze.py`: kurtosis, variance and the number of passes needed.
   - `mcd_intervals.py`: per-input quantities for bootstrap intervals and selective prediction.
   - `uncertainty_vs_passes.py`, `uncertainty_convergence_calibration.py`, `uncertainty_convergence_methods.py`:
     how predictive entropy, aleatoric entropy and mutual information change with the number of passes and with calibration.
   - `uq_analysis.py`: NLL, ECE, Brier, error-detection AUROC (entropy and mutual information), AURC and SVHN OOD AUROC
     for both placements on the large ResNet-18s, clean and under CIFAR-100-C; mutual information against T;
     small-budget entropy bias check.
3. **Aggregate into tables and figures:** `make_tables_figures.py`, `make_calibrator_tables.py`, `make_intervals.py`,
   `noise_analysis.py`, `fig_direction.py`, `fig_direction_v4.py`, `fig_selective.py`, `reviewer_analysis.py`,
   `make_v3_numbers.py` and `audit_v3.py` (checks numbers quoted in an earlier draft against the result files).

## Where the paper's results come from

| Paper content | Script | CSV |
|---|---|---|
| Budget-aware vs. pooled temperature | `mcd_budget.py` | `main/budget_temperature_all.csv`, `main/cifar_budget_all.csv`, `main/resnet_budget_all.csv`, `main/resnet2_budget_all.csv`, `main/budget_ablation_*.csv`, `main/budget_ood_holdout.csv` |
| Placement (per pass vs. on the average) | `mcd_placement.py` | `main/placement*_all.csv`, `main/placement*_wide.csv`, `main/placement_limits.csv`, `main/placement_passes.csv`, `main/resnet2_placement_*.csv` |
| Placement rule vs. direction of the fit (figure) | `fig_direction.py`, `fig_direction_v4.py` | `main/direction_*.csv`, `main/coefficients_*.csv`, `main/theory_curves.csv` |
| Bootstrap intervals | `mcd_intervals.py`, `make_intervals.py` | `main/headline_intervals*.csv`, `main/direction_intervals.csv` |
| Selective prediction | `make_intervals.py`, `fig_selective.py` | `main/selective_prediction*.csv` |
| Other calibrators | `mcd_calibrators.py`, `make_calibrator_tables.py` | `main/calibrators_*.csv` |
| Adaptive stopping | `mcd_adaptive.py` | `main/adaptive_stopping_*.csv`, `main/cifar_adaptive_all.csv`, `main/resnet_adaptive_all.csv` |
| Passes needed, kurtosis | `mcd_analyze.py`, `make_tables_figures.py` | `main/results_table.csv`, `main/passes_needed.csv`, `main/pilot_budget_temperature.csv` |
| Gaussian test noise | `noise_analysis.py` | `main/noise_*.csv`, `main/resnet2_noise_all.csv` |
| Uncertainty vs. number of passes | `uncertainty_*.py` | `main/uncertainty_*.csv` |
| Large ResNet-18s and CIFAR-100-C | `reviewer_analysis.py` | `reviewer/*.csv` |
| Placement and epistemic uncertainty; calibration and error detection under shift; entropy bias check | `uq_analysis.py` | `uncertainty/*.csv` |

In the CSVs, `pre` means the temperature is applied to each pass and `post` means it is applied to the average;
`pool` is the fit on the average of all validation passes and `n` (or `budget`) the budget-aware fit.

## Requirements

Python 3.10 or later with

```
numpy pandas scipy matplotlib torch torchvision scikit-learn mnist1d netcal==1.4.0
```

Training the ResNets needs a GPU (CUDA or Apple MPS); the analysis scripts run on a CPU. CIFAR-10/100, SVHN and
CIFAR-100-C are downloaded by the scripts from their official sources.

## Running

Each script documents its usage in its first lines. Paths can be set with environment variables:

- `RESULTS_DIR`: folder with the result CSVs (default `../results/main`).
- `SUMMARIES_ROOT`: folder holding the per-run summaries (for `reviewer_analysis.py`, default `.`).
- `LOGITS_ROOT`: folder holding the stored-logit folders (for `uq_analysis.py`, default `.`).

Example, on a small benchmark:

```
python code/mcd_collect.py --dataset digits --seed 0 --passes 2000 --val_passes 200 --out runs
python code/mcd_budget.py runs/digits_p0.3_s0.npz summaries
python code/mcd_placement.py runs/digits_p0.3_s0.npz summaries
```
