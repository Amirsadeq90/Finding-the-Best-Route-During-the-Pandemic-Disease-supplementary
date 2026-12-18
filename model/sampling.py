"""
sampling.py -- catalogue of uncertain inputs, their marginal distributions,
and the three dependence schemes used in the Monte-Carlo analysis.

Marginals are documented in the table written by run_all.py
(output/tables/uncertainty_inputs.csv) and in the Methods text.

Dependence schemes (the marginals are IDENTICAL in all three)
  A "common"       -- the same quantile is used for all transport modes of a
                      parameter type (comonotone, i.e. a single multiplicative
                      factor moves every mode together).  This reproduces the
                      structure of the earlier, synchronous perturbation and
                      is kept only as a diagnostic: part of the rank stability
                      it shows is a structural consequence of the design.
  B "independent"  -- every input is sampled independently (mode-specific
                      inputs vary independently across modes).
  C "copula"       -- Gaussian copula: inputs of the same type in different
                      modes are positively correlated (r = 0.5); different
                      types are independent.

Prevalence rho is a single population-level quantity and is shared by all
modes and routes in every scheme.
"""
from dataclasses import dataclass
import numpy as np
from scipy import stats

import config as C
import route_model as R


# ---------------------------------------------------------------------- marginals
class Dist:
    """Thin wrapper: ppf(u) for a distribution plus a printable description."""
    def __init__(self, kind, lo, hi, mode=None, base=None, sigma=None, probs=None, values=None):
        self.kind, self.lo, self.hi, self.mode = kind, lo, hi, mode
        self.base, self.sigma, self.values = base, sigma, values
        if kind == "uniform":
            self._d = stats.uniform(lo, hi - lo)
        elif kind == "loguniform":
            self._d = stats.loguniform(lo, hi)
        elif kind == "triangular":
            self._d = stats.triang((mode - lo) / (hi - lo), loc=lo, scale=hi - lo)
        elif kind == "trunclognormal":       # ln(x/base) ~ N(0, sigma^2) truncated to [lo, hi]
            a, b = np.log(lo / base) / sigma, np.log(hi / base) / sigma
            self._d = stats.truncnorm(a, b)
        elif kind == "truncnormal":          # N(mode, sigma^2) truncated to [lo, hi]
            self._d = stats.truncnorm((lo - mode) / sigma, (hi - mode) / sigma, loc=mode, scale=sigma)
        elif kind == "categorical":
            self._d = None
        else:
            raise ValueError(kind)

    def ppf(self, u):
        u = np.clip(np.asarray(u, float), 1e-12, 1 - 1e-12)
        if self.kind == "trunclognormal":
            return self.base * np.exp(self.sigma * self._d.ppf(u))
        if self.kind == "categorical":
            vals = np.asarray(self.values)
            return vals[np.minimum((u * len(vals)).astype(int), len(vals) - 1)]
        return self._d.ppf(u)

    def describe(self):
        k = self.kind
        if k == "uniform":        return f"Uniform({self.lo:g}, {self.hi:g})"
        if k == "loguniform":     return f"Log-uniform({self.lo:.4g}, {self.hi:.4g})"
        if k == "triangular":     return f"Triangular(min={self.lo:g}, mode={self.mode:g}, max={self.hi:g})"
        if k == "trunclognormal": return f"Log-normal(median={self.base:g}, sigma_ln={self.sigma:g}) truncated to [{self.lo:.4g}, {self.hi:.4g}]"
        if k == "truncnormal":    return f"Normal({self.mode:g}, {self.sigma:g}^2) truncated to [{self.lo:g}, {self.hi:g}]"
        return "Equiprobable {" + ", ".join(f"{v:g}" for v in self.values) + "}"


@dataclass
class Factor:
    key: str          # key in the parameter dict
    type: str         # parameter type (name without @mode)
    mode: str         # transport mode or "all"
    group: str        # group used for grouped Sobol indices
    dist: Dist
    label: str
    unit: str = ""
    source: str = ""


def build_factors():
    b = R.baseline_params()
    F = []
    add = lambda *a, **k: F.append(Factor(*a, **k))
    add("rho", "rho", "all", "Prevalence", Dist("loguniform", 0.5 * C.RHO_BASE, 5 * C.RHO_BASE),
        "Prevalence rho", "-", "reported active cases x [0.5, 5] (under-ascertainment)")
    # occupancy
    for m in C.TRANSIT:
        add(f"phi@{m}", "phi", m, "Occupancy", Dist("triangular", 0.25, 1.0, mode=C.PHI_BASE),
            f"Occupancy fraction ({m})", "-", "assumption (peak-hour load factor)")
    add("p_occ", "p_occ", "car", "Occupancy", Dist("uniform", 0.0, 1.0),
        "Taxi: P(other seat taken)", "-", "assumption")
    # ventilation
    for m in C.TRANSIT:
        base = C.ENV[m]["aer"]
        add(f"aer@{m}", "aer", m, "Ventilation", Dist("trunclognormal", 0.5 * base, 2 * base, base=base, sigma=0.3),
            f"Air exchange rate ({m})", "1/h", "Woodward 2021 / Shinohara 2022; +-factor 2")
    add("aer@car", "aer", "car", "Ventilation", Dist("loguniform", 0.5, 15.0),
        "Air exchange rate (car)", "1/h", "recirculation (0.816) to fresh-air mode; bounds assumed")
    # emission / infectiousness
    for m in C.ENCLOSED:
        add(f"er@{m}", "er", m, "Vehicle emission rate", Dist("loguniform", C.ER_Q / 3, 10 * C.ER_Q),
            f"Quanta emission rate ({m})", "quanta/h", "resting 0.37 up to speaking-level (x10); assumed")
    add("mu_cv", "mu_cv", "walk", "Viral load & dose-response (walking)", Dist("truncnormal", 5.0, 6.2, mode=5.6, sigma=0.3),
        "log10 viral load mean (walking)", "log10 copies/mL", "Cortellessa 2021 +-0.6")
    add("hid63", "hid63", "walk", "Viral load & dose-response (walking)", Dist("loguniform", 700 / 3, 2100),
        "HID63", "RNA copies", "Cortellessa 2021 x[1/3, 3]")
    # inhalation
    for m in C.TRANSIT:
        add(f"ir@{m}", "ir", m, "Inhalation", Dist("uniform", 0.5, 1.0),
            f"Inhalation rate ({m})", "m3/h", "light activity 0.5-1.0")
    add("ir@car", "ir", "car", "Inhalation", Dist("uniform", 0.24, 0.78),
        "Inhalation rate (car)", "m3/h", "sedentary 0.30; up to light 0.78")
    # time / turnover
    for m in C.TRANSIT:
        add(f"tau@{m}", "tau", m, "Turnover & timing", Dist("triangular", 5, 30, mode=15.0),
            f"Co-presence time tau ({m})", "min", "assumption")
        add(f"stop@{m}", "stop", m, "Turnover & timing", Dist("uniform", 2.0, 4.0),
            f"Inter-station time ({m})", "min", "assumption (3 min nominal)")
    add("transfer_min", "transfer_min", "all", "Turnover & timing", Dist("triangular", 2, 10, mode=5.0),
        "Transfer duration", "min", "assumption")
    # pedestrian encounter model
    add("v", "v", "walk", "Pedestrian encounter model", Dist("triangular", 1.0, 1.6, mode=1.4), "Walking speed", "m/s", "Mello 2020 +-")
    add("kappa", "kappa", "walk", "Pedestrian encounter model", Dist("uniform", 0.9, 1.4), "Encounter multiplier", "-", "assumed around 1.12")
    add("d_c", "d_c", "walk", "Pedestrian encounter model", Dist("uniform", 1.0, 1.74), "Interaction distance", "m", "limited by digitised range (1.748 m)")
    add("b_min", "b_min", "walk", "Pedestrian encounter model", Dist("uniform", 0.0, 0.6), "Minimum passing distance", "m", "assumption")
    add("eta", "eta", "walk", "Pedestrian encounter model", Dist("categorical", 0, 0, values=C.ETA_SCENARIOS),
        "Large-droplet weight eta", "-", "Cortellessa 2021 scenarios")
    add("dens", "dens", "walk", "Pedestrian encounter model", Dist("loguniform", 0.18, 0.45),
        "Pedestrian density", "ped/m2", "HCM LOS thresholds")
    add("speak", "speak", "walk", "Pedestrian encounter model", Dist("uniform", 0.1, 1.0),
        "Speaking fraction of infectious pedestrian", "-", "1 = continuous speaking (manuscript upper bound)")
    return F


FACTORS = build_factors()
KEYS = [f.key for f in FACTORS]
TYPES = {}
for f in FACTORS:
    TYPES.setdefault(f.type, []).append(f.key)
GROUPS = {}
for f in FACTORS:
    GROUPS.setdefault(f.group, []).append(f.key)

# types for which several transport modes carry an input (dependence structure matters)
MULTI_MODE_TYPES = [t for t, ks in TYPES.items() if len(ks) > 1 and t != "rho"]


# ---------------------------------------------------------------------- draws
def unit_draws(n, scheme, rng, corr=0.5):
    """n x d matrix of uniform quantiles with the requested dependence."""
    d = len(FACTORS)
    idx = {f.key: j for j, f in enumerate(FACTORS)}
    if scheme == "independent":
        return rng.uniform(size=(n, d))
    if scheme == "common":
        U = rng.uniform(size=(n, d))
        for t in MULTI_MODE_TYPES:
            cols = [idx[k] for k in TYPES[t]]
            U[:, cols] = U[:, [cols[0]]]
        return U
    if scheme == "copula":
        Z = rng.standard_normal(size=(n, d))
        for t in MULTI_MODE_TYPES:
            cols = [idx[k] for k in TYPES[t]]
            z0 = rng.standard_normal(size=(n, 1))
            Z[:, cols] = np.sqrt(corr) * z0 + np.sqrt(1 - corr) * Z[:, cols]
        return stats.norm.cdf(Z)
    raise ValueError(scheme)


def to_values(U):
    """Map quantile matrix to parameter values (n x d)."""
    return np.column_stack([f.dist.ppf(U[:, j]) for j, f in enumerate(FACTORS)])


def params_from_row(row, base=None):
    p = dict(R.baseline_params() if base is None else base)
    for k, v in zip(KEYS, row):
        p[k] = float(v)
    return p


def evaluate_row(row, **opts):
    """Risk of the 11 routes (fractions) for one parameter vector."""
    p = params_from_row(row)
    return np.array([R.route_risk(C.ROUTES[r], p, **opts) for r in C.ROUTE_ORDER])


def evaluate_matrix(V, **opts):
    return np.vstack([evaluate_row(r, **opts) for r in V])


def uncertainty_table():
    rows = []
    b = R.baseline_params()
    for f in FACTORS:
        rows.append(dict(Parameter=f.label, Key=f.key, Group=f.group, Unit=f.unit,
                         Baseline=b[f.key], Distribution=f.dist.describe(), Source=f.source))
    return rows
