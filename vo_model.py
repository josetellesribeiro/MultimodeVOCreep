"""
Multimode variable-order (VO) fractional creep model.

    J(t) = (t/tau)^beta(t) / ( Gamma(beta(t) + 1) * E )          [1/MPa]
    strain(t) [%] = 100 * stress * J(t)

    beta(t) = sum_i  beta_f,i * s_i(t) / (s_i(t) + 1)          i = 1..K
    s_i(t)  = exp( delta * ( ln t - ln gamma_i - ln 23.1 ) )

    eta = tau * E   (so only one of tau or eta is identified together with E)

Parameter vector (same order as the original MATLAB code), for K pairs:
    [ log10_E,
      100beta_f_1, ..., 100beta_f_K,
      log10_gamma_1, ..., log10_gamma_K,
      log10_tau  (or log10_eta) ]
    -> number of parameters = 2K + 2

Units: t, tau and gamma in days; E in MPa; eta in MPa·day; stress in MPa.
"""
import numpy as np
from scipy.special import expit, gammaln

SIGMOID_CONSTANT = 23.1   # constant of the original code: log(23.1)


def parameter_names(n_pairs, viscous="tau"):
    """Name of each entry of the parameter vector, in order."""
    if viscous not in ("tau", "eta"):
        raise ValueError('viscous must be "tau" or "eta"')
    names = ["log10_E"]
    names += [f"100beta_f_{i}" for i in range(1, n_pairs + 1)]
    names += [f"log10_gamma_{i}" for i in range(1, n_pairs + 1)]
    names += [f"log10_{viscous}"]
    return names


def unpack(z, n_pairs, viscous="tau"):
    """Convert the parameter vector z into physical quantities.

    The pairs (beta_f_i, gamma_i) are sorted by increasing gamma, as in the
    MATLAB code, so that two pairs cannot swap places.
    """
    z = np.asarray(z, dtype=float)
    K = n_pairs
    E = 10.0 ** z[0]
    beta_f = z[1:1 + K] / 100.0
    gamma = 10.0 ** z[1 + K:1 + 2 * K]

    order = np.argsort(gamma, kind="stable")
    beta_f, gamma = beta_f[order], gamma[order]

    if viscous == "tau":
        tau = 10.0 ** z[-1]
        eta = tau * E
    else:
        eta = 10.0 ** z[-1]
        tau = eta / E

    return {"E": E, "tau": tau, "eta": eta, "beta_f": beta_f, "gamma": gamma}


def beta_terms(t, beta_f, gamma, delta):
    """K x N array with each sigmoid beta_i(t).

    s/(s+1) is computed with expit (logistic function): same value, but
    without numerical overflow for large s.
    """
    x = delta * (np.log(t)[None, :] - np.log(gamma)[:, None] - np.log(SIGMOID_CONSTANT))
    return beta_f[:, None] * expit(x)


def log_compliance(t, p, delta):
    """ln J(t) and beta(t) for the physical parameters p (output of unpack)."""
    beta = beta_terms(t, p["beta_f"], p["gamma"], delta).sum(axis=0)
    ln_J = beta * (np.log(t) - np.log(p["tau"])) - gammaln(beta + 1.0) - np.log(p["E"])
    return ln_J, beta


def strain_pct(t, p, delta, stress):
    """Model creep strain in %."""
    ln_J, _ = log_compliance(t, p, delta)
    return 100.0 * stress * np.exp(ln_J)
