"""
Cross-Entropy (CE) method to MINIMISE a function.

Adapted by J. G. Telles Ribeiro from a MATLAB Cross-Entropy code by
Julio Cesar Basilio.

This file knows nothing about creep: it takes any function f(x), where x is
a parameter vector, and the lower/upper bounds of x.

At each iteration:
  1. draw NCE samples from a normal distribution truncated to the bounds,
     with mean mu and standard deviation sigma (one pair per parameter);
  2. evaluate f at every sample;
  3. keep the best ones (elite = fraction rho of the samples with lowest f);
  4. the new mean and standard deviation are those of the elite, smoothed
     with the previous values (parameter alpha).

Relation to the original MATLAB code: there S = -F was maximised; here F
is minimised directly. The result is the same.
"""
import time

import numpy as np
from scipy.stats import truncnorm


def minimise(func, lower, upper, *, NCE=500, rho=0.05, alpha=0.15,
             smoothing="fixed", beta=0.9, q=9, maxiter=220, tol=1e-30,
             initial_guess=None, sigma_guess=0.01, seed=30081984,
             names=None, print_every=10):
    """Minimise func(x) with lower <= x <= upper.

    smoothing     : "fixed"   -> sigma = alpha*sigma_elite + (1-alpha)*sigma_previous
                    "dynamic" -> beta_t = beta*(1 - (1 - 1/i)^q)
                                 sigma = beta_t*sigma_elite + (1-beta_t)*sigma_previous
                    (the mean mu always uses fixed smoothing with alpha)
    initial_guess : None   -> global search from a random starting point
                    vector -> refinement around the guess (like 'muu' in the
                              MATLAB code), with reference deviation sigma_guess
    print_every   : print progress every n iterations (0 = silent)
    """
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    nvar = len(lower)
    n_elite = int(np.ceil(rho * NCE))
    rng = np.random.default_rng(seed)

    # First sampling distribution: practically uniform over the box
    mu = lower + (upper - lower) * rng.random(nvar)
    sigma = 5.0 * (upper - lower)

    # "Previous" values used in the smoothing
    if initial_guess is None:
        mu_prev, sigma_prev = mu.copy(), sigma.copy()
    else:
        mu_prev = np.asarray(initial_guess, dtype=float)
        sigma_prev = np.full(nvar, float(sigma_guess))
        if np.any(mu_prev < lower) or np.any(mu_prev > upper):
            raise ValueError("The initial guess is outside the bounds.")

    history = {"elite_level": [], "best_of_iteration": [], "mu": [], "sigma": []}
    best_F, best_x = np.inf, None
    start = time.time()

    if print_every:
        header = " ".join(f"{n:>14s}" for n in (names or [f"x{j+1}" for j in range(nvar)]))
        print(f"{'iter':>5s} {'F_level':>10s} {header}")

    i = 0
    while np.max(sigma) > tol and i < maxiter:
        i += 1

        # 1. samples from the truncated normal (standardised bounds a, b)
        sig = np.maximum(sigma, 1e-300)
        a = (lower - mu) / sig
        b = (upper - mu) / sig
        X = mu + truncnorm.rvs(a, b, size=(NCE, nvar), random_state=rng) * sig
        X = np.clip(X, lower, upper)

        # 2. evaluation
        F = np.array([func(x) for x in X])
        F[~np.isfinite(F)] = np.inf          # NaN counts as the worst value

        # 3. elite = the n_elite samples with lowest F
        order = np.argsort(F, kind="stable")
        elite = X[order[:n_elite]]
        level = F[order[n_elite - 1]]        # worst of the elite (= S_max in MATLAB)

        if F[order[0]] < best_F:
            best_F, best_x = F[order[0]], X[order[0]].copy()

        # 4. update with smoothing
        mu_elite = elite.mean(axis=0)
        sigma_elite = elite.std(axis=0, ddof=1)    # ddof=1: same as MATLAB's std

        mu = alpha * mu_elite + (1 - alpha) * mu_prev
        if smoothing == "fixed":
            sigma = alpha * sigma_elite + (1 - alpha) * sigma_prev
        elif smoothing == "dynamic":
            beta_t = beta * (1 - (1 - 1 / i) ** q)
            sigma = beta_t * sigma_elite + (1 - beta_t) * sigma_prev
        else:
            raise ValueError('smoothing must be "fixed" or "dynamic"')

        mu_prev, sigma_prev = mu.copy(), sigma.copy()

        history["elite_level"].append(level)
        history["best_of_iteration"].append(F[order[0]])
        history["mu"].append(mu.copy())
        history["sigma"].append(sigma.copy())

        if print_every and (i % print_every == 0 or i == 1):
            print(f"{i:5d} {level:10.4f} " + " ".join(f"{v:14.5g}" for v in mu))

    return {
        "mu": mu,                     # CE result (final mean)
        "F_mu": func(mu),
        "best_x": best_x,             # best sample evaluated during the whole search
        "best_F": best_F,
        "iterations": i,
        "time_s": time.time() - start,
        "history": {k: np.array(v) for k, v in history.items()},
    }
