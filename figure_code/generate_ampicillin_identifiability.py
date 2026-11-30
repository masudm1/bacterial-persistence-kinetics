#!/usr/bin/env python3
"""Plot the revised ampicillin figure from the repository's archived CSVs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "figure_code" / "figure_data"
OUTPUT = ROOT / "final_manuscript_figures" / "ampicillin_identifiability.png"
DEFAULT = 0.001
ANCHOR = 6 / 377167.8211


def main():
    observations = pd.read_csv(DATA / "outputs" / "real_replicate_log_data.csv")
    observations = observations.loc[observations.condition == "ampicillin"]
    curves = pd.read_csv(DATA / "phase6_final" / "phase6_full_fit_curves.csv")
    curves = curves.loc[(curves.condition == "ampicillin") & (curves.method == "NLLS")]
    sensitivity = pd.read_csv(DATA / "outputs" / "initial_fraction_sensitivity.csv")
    rates = sensitivity.loc[
        (sensitivity.condition == "ampicillin") & (sensitivity.initial_fraction <= DEFAULT)
    ].sort_values("initial_fraction")
    if observations.empty or rates.empty:
        raise ValueError("The archived CSVs must contain the ampicillin observations and rate sweep.")
    for fraction in (ANCHOR, DEFAULT):
        if not np.isclose(rates.initial_fraction, fraction, rtol=1e-7, atol=0).any():
            raise ValueError(f"The ampicillin rate sweep is missing f={fraction}.")

    fig, (left, right) = plt.subplots(1, 2, figsize=(7.25, 2.7), layout="constrained")
    left.scatter(observations.time_h, observations.log_relative_abundance, s=9,
                 color="0.45", alpha=0.7, linewidths=0, label="Observations")
    for scenario, name, color, line in (
        ("assumed_0.1pct", "Default", "#194f9c", "-"),
        ("classification_anchor", "Classification anchor", "#ac3431", "--"),
    ):
        curve = curves.loc[curves.initial_condition_scenario == scenario].sort_values("time_h")
        if curve.empty:
            raise ValueError(f"Missing archived ampicillin NLLS curve for {scenario}.")
        left.plot(curve.time_h, curve.log_relative_abundance, color=color,
                  linestyle=line, linewidth=1.15, label=name)
    left.set(title="(a) Ampicillin survival", xlabel="Time (h)",
             ylabel=r"$\log[C(t)/C(0)]$")
    left.legend(loc="upper right", fontsize=7, frameon=False)

    right.loglog(rates.initial_fraction, rates.alpha, "o-", color="#194f9c",
                 markersize=3, markerfacecolor="white", linewidth=1,
                 label=r"$\alpha$")
    right.loglog(rates.initial_fraction, rates.beta, "^-", color="#ac3431",
                 markersize=3, linewidth=1, label=r"$\beta$")
    for fraction in (ANCHOR, DEFAULT):
        right.axvline(fraction, linestyle=":", color="0.4", linewidth=0.85)
    right.set(title="(b) Fitted switching rates", xlabel=r"Initial persister fraction $f$",
              ylabel=r"Rate (h$^{-1}$)", ylim=(4e-9, 4))
    right.legend(loc="lower left", fontsize=8, frameon=False)
    for axis in (left, right):
        axis.tick_params(labelsize=8)
        axis.title.set_fontsize(10)
        axis.xaxis.label.set_size(9)
        axis.yaxis.label.set_size(9)

    OUTPUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUTPUT, dpi=400)
    plt.close(fig)
    print(OUTPUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
