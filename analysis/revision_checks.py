"""Run from the root of bacterial-persistence-kinetics v1.0.0."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eig, expm
from scipy.optimize import brentq, differential_evolution, least_squares
from scipy.special import log_ndtr
from scipy.stats import chi2

ROOT = Path("analysis")
OX_TIMES = np.array([1., 3., 6., 24.])
STARTS = [[1., 1e-5, .01], [3., .001, .1], [8., .05, 1.], [20., 1., 10.]]
LOW = np.log([1e-3, 1e-8, 1e-8])
HIGH = np.log([30., 20., 20.])


def log_survival(t, d, a, b, f=.001):
    # Eigenvalues of the treatment matrix, ordered from fast to slow.
    gap = np.sqrt((d + a - b)**2 + 4*a*b)
    fast = -(d + a + b + gap)/2
    slow = d*b/fast
    weight = (-d*(1-f) - fast)/gap
    return slow*t + np.log(weight + (1-weight)*np.exp(-gap*t))


def whiten(y, shared):
    cov = np.eye(len(OX_TIMES))
    if shared:
        cov += np.ones_like(cov)
    chol = np.linalg.cholesky(cov)
    return np.linalg.solve(chol, y.T).T


def fit_ox(y, shared, fixed=None, guess=None):
    mask = np.ones(3, dtype=bool)
    base = np.zeros(3)
    if fixed is not None:
        j, base_value = fixed
        mask[j] = False
        base[j] = base_value

    def residual(x):
        z = base.copy()
        z[mask] = x
        raw = y - log_survival(OX_TIMES, *np.exp(z))
        return whiten(raw, shared).ravel()

    starts = np.log(STARTS)
    if guess is not None:
        starts = np.vstack([guess, starts])
    best = None
    for start in starts:
        fit = least_squares(residual, start[mask], bounds=(LOW[mask], HIGH[mask]),
                            ftol=1e-11, xtol=1e-11, gtol=1e-11)
        if best is None or fit.cost < best.cost:
            best = fit
    out = base.copy()
    out[mask] = best.x
    return out, 2*best.cost


def ox_profiles(y, shared):
    optimum, sse = fit_ox(y, shared)
    intervals = []
    for j in range(3):
        def distance(x):
            _, constrained = fit_ox(y, shared, fixed=(j, x), guess=optimum)
            return y.size*np.log(constrained/sse) - chi2.ppf(.95, 1)
        # Find the first outward crossing from this optimum on either side.
        limits = []
        for end in [LOW[j], HIGH[j]]:
            previous = optimum[j]
            for next_x in np.linspace(previous, end, 35)[1:]:
                if distance(next_x) >= 0:
                    bounds = sorted([previous, next_x])
                    limits.append(np.exp(brentq(distance, *bounds)))
                    break
                previous = next_x
            else:
                limits.append(np.nan)
        intervals.append(limits)
    print("fit and profile ranges", np.exp(optimum), np.array(intervals).round(6))


def oxacillin():
    frame = pd.read_csv(ROOT/"outputs/peyrusson_replicate_log_data.csv")
    wide = frame.pivot(index="replicate", columns="time_h", values="log_relative_abundance")
    y = wide[OX_TIMES].to_numpy()
    for shared in [False, True]:
        ox_profiles(y, shared)
    for index in range(len(y)):
        print("omitting replicate", wide.index[index])
        ox_profiles(np.delete(y, index, axis=0), True)
    truth = np.array([2.181, .0414, .213])
    expected = np.r_[0., log_survival(OX_TIMES, *truth)]
    rng = np.random.default_rng(20261129)
    errors = []
    for _ in range(100):
        raw = expected + rng.normal(0., .1, size=(3, 5))
        estimates, _ = fit_ox(raw[:, 1:] - raw[:, :1], True)
        errors.append(100*np.abs(np.exp(estimates)/truth - 1))
    print("sparse recovery, quartiles", np.percentile(errors, [25, 50, 75], axis=0))


def synthetic_total(times, a, b):
    initial = np.array([100000., 100.])
    totals = np.empty_like(times)
    for left, right, net in [(0., 2., 1.), (2., 7., -1.5), (7., 12., 1.)]:
        matrix = np.array([[net-a, b], [a, -b]])
        selected = (times >= left) & (times <= right)
        vals, vecs = eig(matrix)
        weights = vecs.sum(axis=0)*np.linalg.solve(vecs, initial)
        totals[selected] = (np.exp(np.outer(times[selected] - left, vals)) @ weights).real
        initial = expm(matrix*(right-left)) @ initial
    return totals


def replay():
    path = ROOT/"phase6_ratio_final/phase6_ratio_trials.csv"
    table = pd.read_csv(path)
    table = table[np.isclose(table.beta_alpha_ratio, .1)]
    pins = table[table.method == "PINN"].sort_values("seed")
    times = np.linspace(0., 12., 100)
    truth = synthetic_total(times, .1, .01)
    for row in pins.itertuples():
        other = table[(table.seed == row.seed) & (table.method == "NLLS")].iloc[0]
        rng = np.random.default_rng(row.seed)
        data = np.log(np.maximum(truth + rng.normal(0., .1*truth), 1.))
        train = np.isclose(times[:, None], np.fromstring(row.train_times_h, sep=";")).any(axis=1)
        def residual(pair):
            return np.log(synthetic_total(times[train], *pair)) - data[train]
        pair = [row.alpha, row.beta]
        refit = least_squares(residual, pair, bounds=([0., 0.], [10., 10.]))
        error = np.abs(refit.x/np.array([other.alpha, other.beta]) - 1)
        print("replay", row.seed, residual(pair) @ residual(pair), 2*refit.cost,
              refit.x, "max relative deviation", error.max())
    cols = ["network_to_fitted_ode_rmse_log", "pre_RP_rmse_h-1", "treatment_RP_rmse_h-1",
            "post_RP_rmse_h-1"]
    print("medians from the archived networks", pins[cols].median())
    jac = -np.expm1(-(pins.beta.to_numpy() - 1e-10))
    print("softplus derivative at the fitted beta values", jac.min(), jac.max())


def biocides():
    frame = pd.read_csv(ROOT/"nordholt_final_robust/nordholt_replicate_data.csv")
    bounds = np.log([[1e-3, 1000.], [1e-8, 1000.], [1e-8, 1000.], [.01, 20.]])
    for name in ["nordholt_h2o2", "nordholt_ddac"]:
        group = frame[frame.condition == name]
        print(name, "positive and zero rows", (group.raw_cells_ml > 0).sum(),
              (group.raw_cells_ml == 0).sum())
        if name == "nordholt_h2o2":
            print("1-min ratios", group.loc[group.time_min == 1, "relative_abundance"].to_numpy())
        g = group[group.time_h > 0]
        pos = g.raw_cells_ml.to_numpy() > 0
        t = g.time_h.to_numpy()
        y = g.log_relative_abundance.to_numpy()[pos]
        baseline = g.baseline_cells_ml.to_numpy()[~pos]
        for limit in [30., 300.]:
            def nll(z):
                d, a, b, sd = np.exp(z)
                mean = log_survival(t, d, a, b)
                resid = (y - mean[pos])/sd
                log_density = -.5*resid**2 - np.log(sd*np.sqrt(2*np.pi))
                zlimit = (np.log(limit/baseline) - mean[~pos])/sd
                return -log_density.sum() - log_ndtr(zlimit).sum()
            fits = [differential_evolution(nll, bounds, seed=seed, popsize=12,
                                           maxiter=400, tol=1e-9, polish=True)
                    for seed in [21, 43]]
            best = min(fits, key=lambda fit: fit.fun)
            print(name, "threshold", limit, "rates and SD", np.exp(best.x),
                  "negative log likelihoods", [r.fun for r in fits])


if __name__ == "__main__":
    import sys
    for name in sys.argv[1:] or ["replay", "biocides", "oxacillin"]:
        {"oxacillin": oxacillin, "replay": replay, "biocides": biocides}[name]()
