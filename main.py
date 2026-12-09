"""
MultimodeVOCreep — identification of a multimode variable-order fractional
creep model by the Cross-Entropy method.

Author: José Geraldo Telles Ribeiro (UERJ) — adaptation of the Cross-Entropy method to this
application. Python translation of the author's MATLAB code
(Case03_VO_refine_main_08.m).
Based on a MATLAB Cross-Entropy code by Julio Cesar Basilio.

HOW TO USE: edit the "SETTINGS" block below and run
    python main.py
(or open this file in IDLE and press F5).
"""
from fnmatch import fnmatch
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import vo_model as model
from cross_entropy import minimise
from objective import FitData, objective

# =====================================================================
#  SETTINGS  (this is the only part you need to edit)
# =====================================================================

# --- Tests to fit -----------------------------------------------------
# Test ids from data/catalog.csv. Wildcards are allowed:
#   ["PP01"]            one test
#   ["PP01", "PVC03"]   a list of tests
#   ["PP*"]             all PP tests
#   ["*"]               every test in the catalog
TESTS = ["PP01"]

# --- Model ------------------------------------------------------------
N_PAIRS = 3                # number of pairs (beta_f_i, gamma_i): 1, 2, 3 or 4
VISCOUS = "tau"            # identify E together with "tau" or "eta" (eta = tau*E)
DELTA = 0.7                # sigmoid delta (fixed, not optimised)

# --- Search ranges (physical units) ----------------------------------
# E_RANGE = "auto": from the first data point, E0 = stress/strain(t0),
# the range is (E0/E_AUTO_FACTOR, E0*E_AUTO_FACTOR). Or give a tuple in MPa.
E_RANGE = "auto"           # e.g. (0.5e3, 2e3) as in the MATLAB code for PP
E_AUTO_FACTOR = 3.0
BETA_F_RANGE = (0.0, 0.06)           # for every beta_f_i
TAU_RANGE = (1e-8, 1e-3)             # days      (used if VISCOUS = "tau")
ETA_RANGE = "auto"                   # MPa·day   (used if VISCOUS = "eta");
                                     # "auto" = E range x TAU_RANGE

# gamma ranges (days), one per pair, for each number of pairs.
# If N_PAIRS is not listed here, GAMMA_TOTAL_RANGE is split into equal
# parts (log scale) with a small overlap.
GAMMA_RANGES = {
    2: [(5.0e-8, 1.1e-4), (0.9e-4, 8.1e+2)],
    3:[(5.0e-8, 1.1e-4), (0.9e-4, 8.1e-2), (7.9e-2, 5.1)],
    4: [(5.0e-8, 1.1e-4), (0.9e-4, 8.1e-2), (7.9e-2, 5.1), (4.9, 1e+3)],
}
GAMMA_TOTAL_RANGE = (5.0e-8, 5.1)
GAMMA_OVERLAP = 0.05       # fraction of the width of each part

# --- Fixed parameters (optional) -------------------------------------
# Parameter name -> value, IN THE UNITS OF THE PARAMETER VECTOR
# (log10 or 100*beta_f). Names: log10_E, 100beta_f_1, ..., log10_gamma_1, ...,
# log10_tau / log10_eta.   Example: FIXED = {"log10_tau": np.log10(1e-5)}
FIXED = {}

# --- Objective function ----------------------------------------------
def WEIGHT1(t):            # weight of F1, function of time (days)
    return t ** (-0.5)

def WEIGHT2(t):            # weight of F2, function of time (days)
    return t ** (+0.5)     # MATLAB: 1./t.^(-1/2)

GAIN_F1 = 15.0             # F = GAIN_F1*F1 + GAIN_F2*F2
GAIN_F2 = 5.0

# --- Cross-Entropy ----------------------------------------------------
NCE = 500                  # samples per iteration
ALPHA = 0.15               # fixed smoothing (0 < alpha <= 1; 1 = no smoothing)
SMOOTHING = "fixed"        # "fixed" (as in MATLAB) or "dynamic"
BETA_DYN = 0.9             # only for "dynamic" (0.8 to 0.99)
Q = 9                      # only for "dynamic" (integer, 5 to 10)
RHO = 0.05                 # elite fraction
MAXITER = 220              # maximum number of iterations
SEED = 30081984            # random seed (same seed = same result)

# Initial guess (refinement, like 'muu' in MATLAB): None = global search,
# or a dict {name: value} with ALL free parameters.
INITIAL_GUESS = None
SIGMA_GUESS = 0.01

SHOW_PLOTS = True          # False: only save the figures (always False for several tests)

# =====================================================================
#  NO NEED TO EDIT BELOW THIS LINE
# =====================================================================

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def load_catalog():
    return pd.read_csv(DATA_DIR / "catalog.csv", dtype={"id": str})


def select_tests(catalog):
    ids = [i for i in catalog["id"] if any(fnmatch(i, pattern) for pattern in TESTS)]
    if not ids:
        raise ValueError(f"No test in data/catalog.csv matches TESTS = {TESTS}")
    return ids


def load_test(catalog, test_id):
    row = catalog[catalog["id"] == test_id].iloc[0]
    curve = pd.read_csv(DATA_DIR / row["file"])
    return curve["time_d"].to_numpy(), curve["strain_pct"].to_numpy(), float(row["stress_MPa"])


def gamma_bounds(n_pairs):
    if n_pairs in GAMMA_RANGES:
        ranges = GAMMA_RANGES[n_pairs]
        if len(ranges) != n_pairs:
            raise ValueError(f"GAMMA_RANGES[{n_pairs}] must have {n_pairs} ranges")
        return [(np.log10(a), np.log10(b)) for a, b in ranges]
    lo, hi = np.log10(GAMMA_TOTAL_RANGE)
    width = (hi - lo) / n_pairs
    margin = GAMMA_OVERLAP * width
    return [(max(lo, lo + k * width - margin), min(hi, lo + (k + 1) * width + margin))
            for k in range(n_pairs)]


def bounds(t, strain, stress):
    """Bounds of all parameters (vector units), in model order."""
    if E_RANGE == "auto":
        E0 = stress / (0.01 * strain[0])
        e_range = (E0 / E_AUTO_FACTOR, E0 * E_AUTO_FACTOR)
    else:
        e_range = E_RANGE
    if VISCOUS == "tau":
        v_range = TAU_RANGE
    elif ETA_RANGE == "auto":
        v_range = (e_range[0] * TAU_RANGE[0], e_range[1] * TAU_RANGE[1])
    else:
        v_range = ETA_RANGE

    limits = [tuple(np.log10(e_range))]
    limits += [(100 * BETA_F_RANGE[0], 100 * BETA_F_RANGE[1])] * N_PAIRS
    limits += gamma_bounds(N_PAIRS)
    limits += [tuple(np.log10(v_range))]
    return np.array(limits)


def fit_test(catalog, test_id, verbose):
    t, strain, stress = load_test(catalog, test_id)
    data = FitData(t, strain, stress, WEIGHT1, WEIGHT2)

    names = model.parameter_names(N_PAIRS, VISCOUS)
    for name in FIXED:
        if name not in names:
            raise ValueError(f"Fixed parameter '{name}' does not exist. Valid names: {names}")
    free = [j for j, n in enumerate(names) if n not in FIXED]
    free_names = [names[j] for j in free]
    limits = bounds(t, strain, stress)

    def full_vector(z_free):
        z = np.empty(len(names))
        z[free] = z_free
        for name, value in FIXED.items():
            z[names.index(name)] = value
        return z

    def F_of(z_free):
        p = model.unpack(full_vector(z_free), N_PAIRS, VISCOUS)
        ln_J, _ = model.log_compliance(t, p, DELTA)
        return objective(ln_J, data, GAIN_F1, GAIN_F2)[0]

    guess = None if INITIAL_GUESS is None else [INITIAL_GUESS[n] for n in free_names]

    print(f"\n=== {test_id}: {len(t)} points, stress = {stress} MPa, "
          f"{len(free)} free parameters" + (f", fixed: {FIXED}" if FIXED else ""))
    res = minimise(F_of, limits[free, 0], limits[free, 1],
                   NCE=NCE, rho=RHO, alpha=ALPHA, smoothing=SMOOTHING,
                   beta=BETA_DYN, q=Q, maxiter=MAXITER,
                   initial_guess=guess, sigma_guess=SIGMA_GUESS, seed=SEED,
                   names=free_names, print_every=10 if verbose else 0)

    # Result: final CE mean (as in the MATLAB code)
    z = full_vector(res["mu"])
    p = model.unpack(z, N_PAIRS, VISCOUS)
    ln_J, beta = model.log_compliance(t, p, DELTA)
    F, F1, F2 = objective(ln_J, data, GAIN_F1, GAIN_F2)
    strain_fit = 100.0 * stress * np.exp(ln_J)
    misfit = 100 * np.sqrt(np.sum((strain_fit - strain) ** 2) / np.sum(strain ** 2))
    terms = model.beta_terms(t, p["beta_f"], p["gamma"], DELTA)

    # Parameters close to a bound (within 1 % of the range width)
    width = limits[:, 1] - limits[:, 0]
    at_bound = [names[j] for j in free
                if min(z[j] - limits[j, 0], limits[j, 1] - z[j]) < 0.01 * width[j]]

    print(f"F = {F:.4f} (F1 = {F1:.4f}, F2 = {F2:.4f}), misfit = {misfit:.4f} %, "
          f"{res['iterations']} iterations, {res['time_s']:.1f} s")
    print(f"E = {p['E']:.6g} MPa, tau = {p['tau']:.6g} d, eta = {p['eta']:.6g} MPa·d")
    for k in range(N_PAIRS):
        print(f"beta_f_{k+1} = {p['beta_f'][k]:.6g}, gamma_{k+1} = {p['gamma'][k]:.6g} d")
    if at_bound:
        print(f"WARNING: parameters at the edge of the search range: {', '.join(at_bound)}")

    # --- save results
    RESULTS_DIR.mkdir(exist_ok=True)
    prefix = RESULTS_DIR / f"{test_id}_K{N_PAIRS}"

    summary = {"id": test_id, "stress_MPa": stress, "n_pairs": N_PAIRS,
               "E_MPa": p["E"], "tau_d": p["tau"], "eta_MPa_d": p["eta"]}
    for k in range(N_PAIRS):
        summary[f"beta_f_{k+1}"] = p["beta_f"][k]
        summary[f"gamma_{k+1}_d"] = p["gamma"][k]
    summary.update({"beta_final": beta[-1], "delta": DELTA, "F": F, "F1": F1, "F2": F2,
                    "misfit_pct": misfit, "best_sample_F": res["best_F"],
                    "iterations": res["iterations"], "at_bound": " ".join(at_bound)})
    pd.Series(summary).rename_axis("parameter").to_frame("value").to_csv(
        f"{prefix}_parameters.csv", float_format="%.10g")

    curves = pd.DataFrame({"time_d": t, "strain_exp_pct": strain,
                           "strain_fit_pct": strain_fit, "beta": beta})
    for k in range(N_PAIRS):
        curves[f"beta_{k+1}"] = terms[k]
    curves.to_csv(f"{prefix}_curves.csv", index=False, float_format="%.10g")

    # --- figures (time in seconds, as in the MATLAB code)
    ts = 24 * 60 * 60 * t

    fig, ax = plt.subplots()
    ax.semilogx(ts, strain, ":r", lw=2.5, label="experimental")
    ax.semilogx(ts, strain_fit, "-b", lw=2.5, label="fitted")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Creep strain (%)")
    ax.set_title(f"{test_id} ({stress:g} MPa) — K = {N_PAIRS}, misfit = {misfit:.3f} %")
    ax.legend()
    fig.savefig(f"{prefix}_strain.png", dpi=150, bbox_inches="tight")

    fig, ax = plt.subplots()
    for k in range(N_PAIRS):
        ax.semilogx(ts, terms[k], lw=2.5, label=rf"$\beta_{k+1}$")
    ax.semilogx(ts, beta, "k", lw=2.5, label=r"$\beta$")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(r"$\beta$")
    ax.set_title(f"{test_id} — variable order")
    ax.legend()
    fig.savefig(f"{prefix}_beta.png", dpi=150, bbox_inches="tight")

    fig, ax = plt.subplots()
    ax.semilogy(res["history"]["elite_level"], label="elite level")
    ax.semilogy(res["history"]["best_of_iteration"], label="best of iteration")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("F")
    ax.set_title(f"{test_id} — Cross-Entropy convergence")
    ax.legend()
    fig.savefig(f"{prefix}_convergence.png", dpi=150, bbox_inches="tight")

    return summary


def main():
    catalog = load_catalog()
    ids = select_tests(catalog)
    single = len(ids) == 1

    summaries = [fit_test(catalog, test_id, verbose=single) for test_id in ids]

    if not single:
        table = pd.DataFrame(summaries)
        path = RESULTS_DIR / f"summary_K{N_PAIRS}.csv"
        table.to_csv(path, index=False, float_format="%.6g")
        print(f"\nSummary of {len(ids)} tests saved to {path}")
        plt.close("all")
    print(f"Results saved to {RESULTS_DIR}")

    if single and SHOW_PLOTS:
        plt.show()


if __name__ == "__main__":
    main()
