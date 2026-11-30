# Bacterial persistence kinetics: code and reproducibility package

This repository accompanies the manuscript **Recovering Bacterial Persistence Kinetics from Kill-Curve Data: Identifiability and a Matched Comparison of Physics-Informed and Classical Estimation**.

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

The generator recreates the numbered files `fig0_*` through `fig11_*` from the included processed tables and uses the supplied `fig12_nonexponential_recovery.png`. Output files are collected in `final_manuscript_figures/`. See the [figure-to-script map](#figure-to-script-map) for the separate ampicillin figure command and the associated sensitivity checks.

To also refit the Erlang models and regenerate `fig12_nonexponential_recovery.png`, run:

```bash
python generate_all_final_figures.py
```

The Erlang refit is slower because it performs multistart nonlinear fitting and leave-one-time-point-out validation.

## Reproducibility scope

| Task | How to reproduce it |
|---|---|
| Regenerate the figures from the included processed tables | Run the figure-generation commands in this README. |
| Inspect the code and recorded outputs for the reported analyses | See `analysis/`, `figure_code/`, and `erlang_extension/`. |
| Rerun the synthetic experiments | Follow [the analysis workflow](analysis/README.md). The neural-network runs can take several hours or longer. |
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

The main generator runs the scripts for the numbered files in order. Some figures are redrawn by a later script to apply the final panel layout.

After installing the dependencies, run the following commands from the repository root to regenerate the ampicillin figure and reproduce the additional sensitivity checks.

```bash
python figure_code/generate_ampicillin_identifiability.py
python analysis/revision_checks.py
```

The first command reads the archived processed tables and writes [`ampicillin_identifiability.png`](final_manuscript_figures/ampicillin_identifiability.png). The second reproduces the oxacillin profile checks, sparse recovery simulations, refits at the lowest switching-rate ratio, and zero-count sensitivity analyses. Both commands use the data and recorded outputs included in the repository.

## Full analysis workflow

The complete command sequence is documented in [analysis/README.md](analysis/README.md). The main analysis follows these rules.

1. Biological replicates are retained as separate observations.
2. Each replicate is normalized by its own time-zero measurement.
3. Training and held-out splits are made by time point.
4. NLLS, PINN, and the unconstrained neural network use the same training rows, held-out rows, and initial conditions.
5. PINN candidates are selected using the training objective alone.
6. Synthetic observations are generated from deterministic ODE totals with independent Gaussian measurement error on the population scale.
7. Zero counts are retained in the extraction records and omitted from the main logarithmic fits without imputation. The additional zero-count analysis examines sensitivity to assumed reporting limits.

The experimental held-out split summaries are descriptive because repeated splits reuse the same biological measurements.

## Citation

Repository citation metadata are available in [CITATION.cff](CITATION.cff).

## Licence

The software is released under the [MIT License](LICENSE). The original experimental datasets remain subject to the terms specified by their respective publishers and repositories.
