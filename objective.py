"""
Misfit between the experimental creep curve and the model.

    F = gain_F1 * F1 + gain_F2 * F2

F1: error in log10 of the compliance J(t), weighted by weight1(t)
F2: error in the log-log slope d(log10 J)/d(log10 t), weighted by weight2(t)
    (only where the experimental slope is positive)

This part does not depend on the model: it works for any model that
provides ln J(t).
"""
import numpy as np


class FitData:
    """Experimental quantities that do not change during the optimisation."""

    def __init__(self, t, strain_pct, stress, weight1, weight2):
        self.t = np.asarray(t, dtype=float)
        self.J = 0.01 * np.asarray(strain_pct, dtype=float) / stress   # compliance [1/MPa]
        self.log10_J = np.log10(self.J)

        # F1
        self.w1 = weight1(self.t)
        self.den_F1 = np.sum(self.w1 * self.log10_J ** 2)

        # F2 (log-log slope; weight2 evaluated at t[1:], as in the MATLAB code)
        self.inv_dlog10_t = 1.0 / np.diff(np.log10(self.t))
        slope = np.diff(self.log10_J) * self.inv_dlog10_t
        self.mask = slope > 0
        self.log10_slope = np.log10(slope[self.mask])
        self.w2 = weight2(self.t[1:])[self.mask]
        self.den_F2 = np.sum(self.w2 * self.log10_slope ** 2)


def objective(ln_J_model, data, gain_F1=15.0, gain_F2=5.0):
    """Return (F, F1, F2). If anything is NaN/inf, F = inf (worst value)."""
    log10_Jm = ln_J_model / np.log(10.0)

    F1 = 1000.0 * np.sqrt(np.sum(data.w1 * (data.log10_J - log10_Jm) ** 2) / data.den_F1)

    slope_m = np.diff(log10_Jm) * data.inv_dlog10_t
    slope_m = np.fmax(slope_m[data.mask], 1e-12)      # fmax ignores NaN, like MATLAB's max
    F2 = 1000.0 * np.sqrt(np.sum(data.w2 * (data.log10_slope - np.log10(slope_m)) ** 2)
                          / data.den_F2)

    F = gain_F1 * F1 + gain_F2 * F2
    if not np.isfinite(F):
        F = np.inf
    return F, F1, F2
