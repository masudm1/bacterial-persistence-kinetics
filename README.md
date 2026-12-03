# Bacterial persistence kinetics: code and reproducibility package

This repository accompanies the manuscript **When do bacterial kill curves identify persister
switching rates?**.

Authors: Md Masud Mondol, Shahrear Pabel, Md Shahidul Islam, and Jin Wang.

## Purpose

The study asks whether a method that predicts a bacterial time-kill curve well also recovers the kinetic rates of a two-compartment persistence model. The main comparison is between multistart nonlinear least squares (NLLS) and a physics-informed neural network (PINN). A neural network with the same architecture as the PINN is trained without the ordinary differential equation (ODE) residual and serves as a prediction comparator.

The repository contains the analysis code, recorded computational outputs, processed data, figure-generation scripts, and final figures.

## Repository contents

| Path | Contents |
|---|---|
| `analysis/` | Synthetic experiments, model fitting, validation, uncertainty analyses, identifiability diagnostics, and recorded outputs |
| `figure_code/` | Python scripts and processed tables used to generate the figures |
| `erlang_extension/` | Erlang-chain residence-time sensitivity analysis |
| `final_manuscript_figures/` | Final PNG figures |
| `generate_all_final_figures.py` | Main generator for the numbered figure files |
| `DATA_SOURCES.md` | Original data sources, expected filenames, and access links |
| `CITATION.cff` | Citation metadata for this repository |

## Quick start

Python 3.10 or newer is recommended. Run these commands from the repository root.

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python generate_all_final_figures.py --skip-erlang-refit
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python generate_all_final_figures.py --skip-erlang-refit
```

The generator draws the diagrams for Figures 0–2, generates the synthetic example for Figure 3, and redraws Figures 4–11 from the archived CSVs in `figure_code/figure_data/`. With `--skip-erlang-refit`, it uses the supplied Figure 12 PNG. It collects the numbered figures in `final_manuscript_figures/`. The [figure-to-script map](#figure-to-script-map) includes the separate ampicillin figure command.

To also refit the Erlang models and regenerate `fig12_nonexponential_recovery.png`, run:

```bash
python generate_all_final_figures.py
```

The Erlang refit is slower because it performs multistart nonlinear fitting and leave-one-time-point-out validation.

## Reproducibility scope

| Task | How to reproduce it |
|---|---|
| Redraw the manuscript figures using the archived inputs | Follow the [quick start](#quick-start) and run the [separate ampicillin figure command](#figure-to-script-map). |
| Inspect the code and recorded outputs for the reported analyses | See `analysis/`, `figure_code/`, and `erlang_extension/`. |
| Rerun the final synthetic confirmation and rate-ratio study | Follow [the synthetic confirmation workflow](analysis/README.md#4-pinn-calibration-and-frozen-synthetic-confirmation) and the rate-ratio command in [step 7](analysis/README.md#7-final-real-data-and-rate-ratio-analyses). These runs use simulated data and can take several hours or longer. |
| Rerun the empirical analyses from the original files | Download the three third-party datasets listed in [DATA_SOURCES.md](DATA_SOURCES.md), then follow the analysis workflow. |

The repository includes the processed tables. The original workbooks are available from their respective data sources. Exact neural-network results can vary with software versions and hardware.

## Figure-to-script map

The PNG files are in [`final_manuscript_figures/`](final_manuscript_figures/).

| Figure file | Content | Script |
|---|---|---|
| `ampicillin_identifiability.png` | Ampicillin survival curves and the sensitivity of fitted switching rates to the assumed initial persister fraction | `figure_code/generate_ampicillin_identifiability.py` |
| `fig0_workflow.png` | Study workflow | `figure_code/make_all_manuscript_figures.py` |
| `fig1_model.png` | Two-compartment model | `figure_code/make_all_manuscript_figures.py` |
| `fig2_architecture.png` | PINN architecture | `figure_code/generate_fig2_architecture.py` |
| `fig3_synthetic_data.png` | Synthetic observations | `figure_code/make_all_manuscript_figures.py` |
| `fig4_synthetic_benchmark.png` | Synthetic recovery and prediction | `figure_code/generate_updated_figures.py` |
| `fig5_ratio_sweep.png` | Rate-ratio sensitivity | `figure_code/generate_updated_figures.py` |
| `fig6_antibiotic_fits.png` | Antibiotic population fits | `figure_code/make_all_manuscript_figures.py` |
| `fig7_profile_likelihood.png` | Profile diagnostics | `figure_code/make_all_manuscript_figures.py` |
| `fig8_initial_fraction.png` | Initial-fraction sensitivity | `figure_code/make_all_manuscript_figures.py` |
| `fig9_single_cell_lags.png` | First-division lag distributions | `figure_code/make_all_manuscript_figures.py` |
| `fig10_crosslab_fits.png` | Additional experimental fits | `figure_code/make_all_manuscript_figures.py` |
| `fig11_real_heldout.png` | Experimental held-out errors | `figure_code/generate_updated_figures.py` |
| `fig12_nonexponential_recovery.png` | Erlang residence-time sensitivity | `erlang_extension/erlang_recovery_extension.py` |

The main generator builds Figures 0–11, redraws Figures 2, 4, 5, and 11 with their final layouts, and then handles Figure 12 according to the Erlang refit option.

After installing the dependencies, run the following commands from the repository root to regenerate the ampicillin figure and reproduce the additional sensitivity checks.

```bash
python figure_code/generate_ampicillin_identifiability.py
python analysis/revision_checks.py
```

The first command reads the archived figure inputs and writes [`ampicillin_identifiability.png`](final_manuscript_figures/ampicillin_identifiability.png). The second reads the recorded outputs under `analysis/` to reproduce the oxacillin profile checks, sparse recovery simulations, refits at the lowest switching-rate ratio, and zero-count sensitivity analyses.

Analysis reruns write new CSVs under `analysis/`. To plot those results, copy the regenerated files below from `analysis/` into `figure_code/figure_data/`, preserving their subdirectory names. This replaces the corresponding archived plotting inputs in your checkout.

| Subdirectory | CSVs used by the figure scripts |
|---|---|
| `outputs/` | `initial_fraction_sensitivity.csv`, `peyrusson_replicate_log_data.csv`, `profile_likelihood.csv`, `real_full_data_fits.csv`, `real_replicate_log_data.csv`, `single_cell_lags.csv` |
| `confirmation_phase2_final/` | `confirmation_trials.csv` |
| `nordholt_final_robust/` | `nordholt_cv_trials.csv`, `nordholt_full_fit_curves.csv`, `nordholt_replicate_data.csv` |
| `phase6_final/` | `phase6_full_fit_curves.csv`, `phase6_real_fit_records.csv` |
| `phase6_ratio_final/` | `phase6_ratio_trials.csv` |

Run the main generator and the separate ampicillin command after copying the inputs. To refit Figure 12 using the refreshed Umetani and single-cell tables, run the generator without `--skip-erlang-refit`.

## Full analysis workflow

The complete command sequence is documented in [analysis/README.md](analysis/README.md). The main analysis follows these rules.

1. Biological replicates are retained as separate observations.
2. Umetani and Nordholt counts are normalized to each replicate's own time-zero measurement. The Peyrusson workbook supplies log10 relative abundances, which the analysis converts to natural logs.
3. Training and held-out splits are made by time point.
4. Within each comparison, the fitted methods share the same training rows, held-out rows, and initial conditions.
5. PINN candidates are selected using the training objective alone.
6. Synthetic observations are generated from deterministic ODE totals with independent Gaussian measurement error on the population scale.
7. Nordholt zero counts are retained in the extraction records and omitted from the main logarithmic fits without imputation. The additional zero-count analysis examines sensitivity to assumed reporting limits.

The experimental held-out split summaries are descriptive because repeated splits reuse the same biological measurements.

## Citation

Repository citation metadata are available in [CITATION.cff](CITATION.cff).

## Licence

The software is released under the [MIT License](LICENSE). The original experimental datasets remain subject to the terms specified by their respective publishers and repositories.
