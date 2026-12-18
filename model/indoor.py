"""
indoor.py -- enclosed-vehicle segment risk (well-mixed AIRC mass balance,
Eqs. quanta_balance ... segment_risk) and its structural alternatives.

Quantities (units)
    rho   prevalence (-)                        V   cabin volume (m3)
    aer   air exchange rate (1/h)               ir  inhalation rate (m3/h)
    er    quanta emission rate (quanta/h)       T   exposure duration (h)
    tau   mean co-presence time (h)             M   co-travellers (-)
"""
import math
import numpy as np
from scipy.linalg import expm
from scipy.special import comb

from config import K_DEP, LAMBDA_V
import walking as W


# ----------------------------------------------------------------------
# Effective hazard per infectious occupant (I = 1)
# ----------------------------------------------------------------------
def ivrr(aer):
    return aer + K_DEP + LAMBDA_V


def h_eff(T, ir, er, V, aer):
    """h(T) = IR*ER/(V*IVRR) * [1 - (1-exp(-IVRR T))/(IVRR T)]   (1/h)"""
    x = ivrr(aer)
    y = x * T
    g = y / 2.0 - y * y / 6.0 if y < 1e-4 else 1.0 - (-math.expm1(-y)) / y
    return ir * er / (V * x) * g


def h_steady(ir, er, V, aer):
    """Steady-state limit of h(T) for T -> infinity (upper envelope)."""
    return ir * er / (V * ivrr(aer))


def h_two_zone(T, ir, er, V, aer, f_near, r_n=1.0, s_air=0.05):
    """Effective hazard per infectious occupant in a two-zone (near-field /
    far-field) model.  The near field is a sphere of radius r_n around the
    infector (capped at V/2); inter-zone flow beta = 0.5 * FSA * s_air.
    The susceptible spends the fraction f_near of the time in the near field
    of that infector.  beta -> infinity recovers the well-mixed result."""
    V_n = min(4.0 / 3.0 * math.pi * r_n ** 3, 0.5 * V)
    r_eff = (3.0 * V_n / (4.0 * math.pi)) ** (1.0 / 3.0)
    beta = 0.5 * 4.0 * math.pi * r_eff ** 2 * s_air * 3600.0      # m3/h
    V_f = V - V_n
    x = ivrr(aer)
    # augmented state [C_N, C_F, D_N, D_F, 1]; D = time-integrated concentration
    A = np.zeros((5, 5))
    A[0, 0] = -(beta / V_n + x); A[0, 1] = beta / V_n; A[0, 4] = er / V_n
    A[1, 0] = beta / V_f;        A[1, 1] = -(beta / V_f + x)
    A[2, 0] = 1.0
    A[3, 1] = 1.0
    st = expm(A * T)[:, 4]
    dose_conc = f_near * st[2] + (1.0 - f_near) * st[3]           # quanta h / m3
    return ir * dose_conc / T


# ----------------------------------------------------------------------
# Segment risk forms
# ----------------------------------------------------------------------
def risk_cohort(rho, M, T, tau, h_T, h_tau=None):
    """Baseline (manuscript Eq. segment_risk):
    P = 1 - [1 - rho (1 - exp(-h tau))]^K,  K = M T / tau  (real-valued K)."""
    if M <= 0:
        return 0.0
    h = h_T if h_tau is None else h_tau
    q = rho * (-math.expm1(-h * tau))
    K = M * T / tau
    return -math.expm1(K * math.log1p(-q))


def risk_cohort_poisson(rho, M, T, tau, h_T):
    """Mean-count version of the cohort formula: 1 - exp(-rho K (1-e^{-h tau}))."""
    if M <= 0:
        return 0.0
    K = M * T / tau
    return -math.expm1(-rho * K * (-math.expm1(-h_T * tau)))


def risk_persistent_exact(rho, M, T, h_T):
    """Proposition 1 (persistent co-travellers, tau = T):
    P = 1 - (1 - rho + rho e^{-hT})^M."""
    if M <= 0:
        return 0.0
    return -math.expm1(M * math.log1p(-rho * (-math.expm1(-h_T * T))))


def risk_persistent_mean(rho, M, T, h_T):
    """Mean-count approximation 1 - exp(-M rho h T) (Remark: upper bound)."""
    if M <= 0:
        return 0.0
    return -math.expm1(-M * rho * h_T * T)


def binom_pmf(n, p):
    k = np.arange(n + 1)
    return comb(n, k) * p ** k * (1 - p) ** (n - k)


# ----------------------------------------------------------------------
# Close-proximity (jet) exposure of near neighbours (structural alternative S3b)
# ----------------------------------------------------------------------
def risk_close_proximity(rho, n_near, T, tau, r_c, f_speak, eta, hid63, mu_cv, sigma_cv):
    """Additional risk from infectious neighbours within r_c metres, using the
    Cortellessa et al. dose profile at distance r_c for the fraction f_speak of
    the co-presence time tau.  n_near neighbours are present at any instant and
    are replaced after tau, i.e. K_near = n_near T / tau distinct neighbours."""
    if n_near <= 0:
        return 0.0
    minutes = f_speak * tau * 60.0
    cv = 10.0 ** (mu_cv + np.sqrt(2.0) * sigma_cv * W._XH)
    dose_uL = float(W.v_eq(r_c, eta)) * minutes
    p = float((-np.expm1(-cv * dose_uL / (1000.0 * hid63)) * W._WH).sum() / np.sqrt(np.pi))
    K = n_near * T / tau
    return -math.expm1(K * math.log1p(-rho * p))
