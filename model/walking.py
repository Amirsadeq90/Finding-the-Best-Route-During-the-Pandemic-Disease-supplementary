"""
walking.py -- encounter-based close-proximity model for pedestrian segments
(Section "Walking Segments" of the manuscript, Eqs. walking_*).

Dose profiles V_a,pre(r) and V_l(r) are the digitised curves of Fig. 10 of
Cortellessa et al. (2021), interpolated with PCHIP.

Numerics
--------
The one-minute dose profiles are integrated along the passing trajectory
r(t) = sqrt(b^2 + (kappa v t)^2).  Substituting s = kappa v t gives
    D_V(b) = 1/(60 kappa v) * 2 * int_0^{sc} V_eq(sqrt(b^2+s^2)) ds,
    sc = sqrt(d_c^2 - b^2),
which is evaluated with Gauss-Legendre quadrature (96 nodes in both b and s);
the log-normal viral-load expectation uses 40-node Gauss-Hermite quadrature.
This reproduces the manuscript's mean encounter risks
(6.26e-4, 6.47e-4, 8.30e-4 for eta = 0, 0.001, 0.01) to 4 significant digits.
"""
import os
import numpy as np
import pandas as pd
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import PchipInterpolator

from config import DATA_DIR

_a = pd.read_csv(os.path.join(DATA_DIR, "V_a_pre.csv"), header=None).to_numpy(float)
_l = pd.read_csv(os.path.join(DATA_DIR, "V_l.csv"), header=None).to_numpy(float)
_a = _a[np.argsort(_a[:, 0])]
_l = _l[np.argsort(_l[:, 0])]

F_PRE = PchipInterpolator(_a[:, 0], _a[:, 1])
F_LARGE = PchipInterpolator(_l[:, 0], _l[:, 1])
R_PRE_MAX = float(_a[:, 0].max())          # 1.748 m
R_L_MAX = float(_l[:, 0].max())            # 0.550 m (large droplets set to 0 beyond)

_XG, _WG = leggauss(96)
_XH, _WH = hermgauss(40)


def v_eq(r, eta):
    """Equivalent one-minute dose volume (uL) at distance r (m)."""
    r = np.asarray(r, float)
    large = np.where(r <= R_L_MAX, F_LARGE(np.minimum(r, R_L_MAX)), 0.0)
    return F_PRE(r) + eta * large


def conditional_encounter_risk(b, eta, d_c, kv, hid63, mu_cv, sigma_cv, speak=1.0):
    """R_enc(b, eta): expected infection probability of a pass with lateral
    separation b (array), given that the other pedestrian is infectious."""
    b = np.atleast_1d(np.asarray(b, float))
    sc = np.sqrt(np.maximum(d_c ** 2 - b ** 2, 0.0))
    s = 0.5 * sc[:, None] * (_XG[None, :] + 1.0)
    ws = 0.5 * sc[:, None] * _WG[None, :]
    r = np.sqrt(b[:, None] ** 2 + s ** 2)
    dose_uL = speak * 2.0 * (v_eq(r, eta) * ws).sum(axis=1) / (60.0 * kv)
    cv = 10.0 ** (mu_cv + np.sqrt(2.0) * sigma_cv * _XH)            # copies/mL
    p = -np.expm1(-cv[None, :] * dose_uL[:, None] / (1000.0 * hid63))
    return (p * _WH[None, :]).sum(axis=1) / np.sqrt(np.pi)


def mean_encounter_risk(eta=0.001, d_c=1.5, b_min=0.0, kappa=1.12, v=1.4,
                        hid63=700.0, mu_cv=5.6, sigma_cv=1.2, speak=1.0):
    """Average conditional infection probability per encounter,
    \\bar P_enc(eta; b_min), b ~ U[b_min, d_c]."""
    if d_c > R_PRE_MAX + 1e-9:
        raise ValueError(f"d_c={d_c} exceeds the digitised range ({R_PRE_MAX:.3f} m)")
    if not (0.0 <= b_min < d_c):
        raise ValueError("need 0 <= b_min < d_c")
    half = 0.5 * (d_c - b_min)
    b = half * (_XG + 1.0) + b_min
    R = conditional_encounter_risk(b, eta, d_c, kappa * v, hid63, mu_cv, sigma_cv, speak)
    return float((R * _WG).sum() * half / (d_c - b_min))


def expected_encounters(L, dens, d_c=1.5, kappa=1.12):
    """Lambda_enc = 2 d_c kappa rho_a L (strip of width 2 d_c)."""
    return 2.0 * d_c * kappa * dens * L


def walking_risk(L, rho, dens, **kw):
    """P_ped(L, rho_a): infection probability of a walking segment of L metres."""
    d_c = kw.get("d_c", 1.5)
    kappa = kw.get("kappa", 1.12)
    pbar = mean_encounter_risk(**kw)
    lam = expected_encounters(L, dens, d_c, kappa)
    return float(-np.expm1(-lam * rho * pbar)), pbar, lam
