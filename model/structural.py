"""
structural.py -- structural (model-form) sensitivity and ablation analyses.

Parametric uncertainty (numbers) is handled by oat.py / monte_carlo.py /
sobol.py.  Here a *modelling assumption* is replaced by a defensible alternative
and the whole case study is recomputed:

  S1  risk formulation inside a vehicle (exact vs mean-count vs cohort, plug-in mean M)
  S2  passenger turnover (tau_nom = 5 / 15 / 30 min, no turnover)
  S3  well-mixed cabin vs two-zone (near-field/far-field) model;
      S3b close-proximity jet exposure of near neighbours (assumption-heavy)
  S4  hazard evaluated at the whole-segment duration T, at the co-presence time tau, or at steady state
  S5  independence between segments: Frechet bounds, Gaussian copula; prevalence heterogeneity
  S6  additive instead of multiplicative composition
  S7  consistency of emission assumptions between the walking and the vehicle modules

Ablation A1-A6 simplify one component of the full model at a time.
"""
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

import config as C
import route_model as R

CAR_ONLY = ("R6", "R11")
NON_CAR = [k for k in C.ROUTE_ORDER if not any(s[0] == "car" for s in C.ROUTES[k])]


def _scaled(p, key_prefix, factor):
    q = dict(p)
    for k in q:
        if k.startswith(key_prefix):
            q[k] = q[k] * factor
    return q


def _set(p, prefix, value, modes=C.TRANSIT):
    q = dict(p)
    for m in modes:
        q[f"{prefix}@{m}"] = value
    return q


def variants():
    b = R.baseline_params()
    V = []
    add = lambda vid, grp, desc, p=None, **o: V.append((vid, grp, desc, b if p is None else p, o))
    # S1
    add("S1a", "S1", "Cohort model, exact (baseline)")
    add("S1b", "S1", "Cohort model, mean-count (Poisson) form", form="cohort_poisson")
    add("S1c", "S1", "Persistent co-travellers (tau=T), exact binomial", form="persistent_exact")
    add("S1d", "S1", "Persistent co-travellers (tau=T), mean-count 1-exp(-M rho hT)", form="persistent_mean")
    add("S1e", "S1", "Cohort model with plug-in mean number of car co-travellers", plugin_M=True)
    # S2
    for tn in (5, 30):
        add(f"S2-{tn}", "S2", f"Co-presence time tau_nom = {tn} min", _set(b, "tau", float(tn)))
    add("S2-T", "S2", "No turnover (tau = T)", no_turnover=True)
    # S3
    add("S3a", "S3", "Two-zone model (r_n=1 m, air speed 0.05 m/s)", zone="two_zone")
    add("S3b", "S3", "Two-zone model, weak inter-zone mixing (0.01 m/s)", dict(b, s_air=0.01), zone="two_zone")
    add("S3c", "S3", "Two-zone model, large near field (r_n=1.5 m, 0.01 m/s)", dict(b, s_air=0.01, r_n=1.5), zone="two_zone")
    add("S3d", "S3", "Close-proximity jet exposure of neighbours (10% speaking)", closeprox=True)
    add("S3e", "S3", "Close-proximity jet exposure (30% speaking)", dict(b, cp_fspeak=0.30), closeprox=True)
    # S4
    add("S4a", "S4", "Hazard evaluated at co-presence time h(tau)", h_mode="tau")
    add("S4b", "S4", "Steady-state hazard (upper envelope)", h_mode="steady")
    # S5
    add("S5a", "S5", "Fully comonotone segment infections (lower bound, max p_i)", compose="frechet_lo")
    add("S5b", "S5", "Mutually exclusive segment infections (upper bound, sum p_i)", compose="frechet_hi")
    for rc in (0.25, 0.50, 0.75):
        add(f"S5c-{rc}", "S5", f"Gaussian copula between segments, r = {rc}", compose="copula", copula_rc=rc)
    for g in (0.5, 2.0, 5.0):
        add(f"S5d-{g}", "S5", f"Prevalence in vehicles = {g} x prevalence among pedestrians", dict(b, rho_mult_enclosed=g))
    # S6
    add("S6", "S6", "Additive composition of segment risks", compose="add")
    # S7
    add("S7a", "S7", "Pedestrian infector speaks 30% of the encounter", dict(b, speak=0.3))
    add("S7b", "S7", "Pedestrian infector speaks 10% of the encounter", dict(b, speak=0.1))
    add("S7c", "S7", "Vehicle emission at speaking level (ER_q x10)", _scaled(b, "er@", 10.0))
    add("S7d", "S7", "Vehicle emission x10 plus close-proximity jets (30%)", dict(_scaled(b, "er@", 10.0), cp_fspeak=0.3), closeprox=True)
    return V


def ablations():
    b = R.baseline_params()
    mean_aer_all = float(np.mean([b[f"aer@{m}"] for m in C.TRANSIT] + [b["aer@car"]]))
    return [
        ("A0", "Full model", b, {}),
        ("A1", "Nominal capacity instead of actual occupancy (phi = 1)", b, dict(phi_nominal=True)),
        ("A2", "Mean-count approximation instead of exact formulation", b, dict(form="persistent_mean")),
        ("A3", "No passenger turnover (tau = T)", b, dict(no_turnover=True)),
        ("A4", "Same air exchange rate in all vehicles", b, dict(same_aer=True)),
        ("A5", "Pedestrian exposure removed", b, dict(walking_off=True)),
        ("A6", "Additive route-risk aggregation", b, dict(compose="add")),
    ]


def _metrics(base, r):
    ids = C.ROUTE_ORDER
    x = np.array([base[k] for k in ids]); y = np.array([r[k] for k in ids])
    tau = kendalltau(x, y)[0]
    rho = spearmanr(x, y)[0]
    best_b = min(base, key=base.get); best_v = min(r, key=r.get)
    top3_b = set(sorted(base, key=base.get)[:3]); top3_v = set(sorted(r, key=r.get)[:3])
    car_best = min(r[k] for k in CAR_ONLY)
    nc_best = min(r[k] for k in NON_CAR)
    ratio = nc_best / car_best if car_best > 0 else np.inf
    xn = np.array([base[k] for k in NON_CAR]); yn = np.array([r[k] for k in NON_CAR])
    best_nc_b = min(NON_CAR, key=lambda k: base[k]); best_nc_v = min(NON_CAR, key=lambda k: r[k])
    rel = np.array([(r[k] - base[k]) / base[k] * 100 if base[k] > 0 else np.nan for k in ids])
    return dict(Best_route=best_v, Best_changed=(best_v != best_b), Kendall_tau=tau, Spearman=rho,
                Top3_preserved=(top3_b == top3_v),
                Best_noncar=best_nc_v, Kendall_noncar=kendalltau(xn, yn)[0],
                BestNonCar_over_BestCarOnly=ratio,
                Max_abs_rel_change_pct=np.nanmax(np.abs(rel)),
                Median_rel_change_pct=np.nanmedian(rel))


def run_table(items):
    base = R.all_routes()
    rows, risks = [], {}
    for vid, grp, desc, p, o in items:
        r = R.all_routes(p, **o)
        risks[vid] = r
        rows.append(dict(ID=vid, Group=grp, Description=desc, **_metrics(base, r)))
    met = pd.DataFrame(rows)
    rk = pd.DataFrame({vid: {k: 100 * v for k, v in r.items()} for vid, r in risks.items()}).T[C.ROUTE_ORDER]
    rk.index.name = "ID"
    return met, rk.reset_index()


def structural_analysis():
    return run_table(variants())


def ablation_analysis():
    items = [(a, "ablation", d, p, o) for a, d, p, o in ablations()]
    return run_table(items)


def car_saturation_bound(p=None):
    """Upper bound of the risk of a car-only trip when EVERY infectious co-traveller
    infects the traveller with certainty (emission rate -> infinity):
    E[1-(1-rho)^M] -- no emission, ventilation or distance assumption can exceed it."""
    p = R.baseline_params() if p is None else p
    rows = []
    for sc in C.CAR_SCENARIOS:
        q = dict(p); q["car_scenario"] = sc
        lst = R.car_cotravellers(q)
        rows.append(dict(Scenario=sc, Saturation_bound_pct=100 * sum(w * (1 - (1 - r) ** M) for M, w, r in lst)))
    return pd.DataFrame(rows)


def emission_sweep(multipliers=(1, 3, 10, 30, 100, 1000)):
    """Route risks (%) as the vehicle quanta emission rate is multiplied."""
    b = R.baseline_params()
    rows = []
    for m in multipliers:
        r = R.all_routes(_scaled(b, "er@", float(m)))
        rows.append(dict(ER_multiplier=m, **{k: 100 * r[k] for k in C.ROUTE_ORDER},
                         Best=min(r, key=r.get)))
    return pd.DataFrame(rows)
