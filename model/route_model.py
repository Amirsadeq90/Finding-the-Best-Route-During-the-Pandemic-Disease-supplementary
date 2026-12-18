"""
route_model.py -- segment- and route-level infection probabilities for the
Tehran case study.  Every structural variant used in the robustness analyses
is exposed through the `opts` dictionary (see DEFAULT_OPTS), so the baseline
model, the ablations and the structural alternatives share one code path.
"""
import math
import numpy as np
from scipy.special import ndtri, log_ndtr
from numpy.polynomial.hermite import hermgauss

import config as C
import indoor as I
import walking as W

# ----------------------------------------------------------------------
# Baseline parameter set (flat dict; mode-specific keys use "name@mode")
# ----------------------------------------------------------------------
def baseline_params():
    p = dict(rho=C.RHO_BASE, transfer_min=C.TRANSFER_MIN,
             p_occ=C.P_OCC_BASE, f_hh=C.F_HH_BASE, k_hh=C.K_HH_BASE,
             car_scenario=C.CAR_BASE)
    p.update(C.WALK)
    p['speak'] = 0.1   # fraction of an encounter with the infector speaking (1 = manuscript)
    for m in C.TRANSIT:
        p[f"phi@{m}"] = C.PHI_BASE
        p[f"aer@{m}"] = C.ENV[m]["aer"]
        p[f"ir@{m}"] = C.ENV[m]["ir"]
        p[f"er@{m}"] = C.ER_Q
        p[f"tau@{m}"] = C.TAU_NOM_MIN
        p[f"stop@{m}"] = C.STOP_MIN
    p["aer@car"] = C.ENV["car"]["aer"]
    p["ir@car"] = C.ENV["car"]["ir"]
    p["er@car"] = C.ER_Q*10
    # parameters of the supplementary structural alternatives (S3, S3b, S5)
    p.update(r_n=1.0, s_air=0.05, cp_rc_transit=1.0, cp_rc_car=0.7, cp_fspeak=0.10,
             rho_mult_enclosed=1.0)
    return p


DEFAULT_OPTS = dict(
    form="cohort",          # cohort | cohort_poisson | persistent_exact | persistent_mean
    h_mode="T",             # T (baseline) | tau | steady
    zone=None,              # None | "two_zone"
    closeprox=True,        # add close-proximity jet exposure of neighbours
    compose="mult",         # mult | add | frechet_lo | frechet_hi | copula
    copula_rc=0.5,
    plugin_M=False,         # use the mean number of co-travellers instead of its distribution
    phi_nominal=False,      # A1: nominal capacity instead of actual occupancy
    no_turnover=False,      # A3: tau = T (no boarding/alighting)
    same_aer=False,         # A4: one AER for all enclosed modes
    walking_off=False,      # A5: no pedestrian exposure
    walking_pbar=None,      # override mean encounter risk (not used by default)
)

_PBAR_CACHE = {}


def pbar(p):
    key = (round(p["eta"], 9), round(p["d_c"], 9), round(p["b_min"], 9), round(p["kappa"], 9),
           round(p["v"], 9), round(p["hid63"], 6), round(p["mu_cv"], 9), round(p["sigma_cv"], 9), round(p["speak"], 9))
    if key not in _PBAR_CACHE:
        if len(_PBAR_CACHE) > 20000:
            _PBAR_CACHE.clear()
        _PBAR_CACHE[key] = W.mean_encounter_risk(
            eta=p["eta"], d_c=p["d_c"], b_min=p["b_min"], kappa=p["kappa"], v=p["v"],
            hid63=p["hid63"], mu_cv=p["mu_cv"], sigma_cv=p["sigma_cv"], speak=p["speak"])
    return _PBAR_CACHE[key]


# ----------------------------------------------------------------------
# Co-travellers in a car (scenarios C1-C4): list of (M, probability, rho_of_cotraveller)
# ----------------------------------------------------------------------
def car_cotravellers(p):
    sc = p["car_scenario"]
    rho = p["rho"] * p["rho_mult_enclosed"]
    if sc == "C1":
        return [(0, 1.0, rho)]
    if sc == "C2":
        return [(int(p["k_hh"]), 1.0, min(1.0, p["f_hh"] * rho))]
    if sc == "C3":
        pmf = I.binom_pmf(3, p["p_occ"])
        return [(1 + k, float(pmf[k]), rho) for k in range(4)]
    if sc == "C4":
        return [(3, 1.0, rho)]
    raise ValueError(sc)


# ----------------------------------------------------------------------
# Segment risk
# ----------------------------------------------------------------------
def _enclosed_risk(mode, T, p, o, M_list):
    """Risk of an enclosed segment of duration T (h).  M_list: [(M, weight, rho)]."""
    env = C.ENV[mode]
    aer = p[f"aer@{mode}"]
    if o["same_aer"]:
        aer = float(np.mean([p[f"aer@{m}"] for m in C.TRANSIT] + [p["aer@car"]]))
    ir, er, V = p[f"ir@{mode}"], p[f"er@{mode}"], env["V"]
    if mode == "car":
        tau = T
    else:
        tau = T if o["no_turnover"] else min(p[f"tau@{mode}"] / 60.0, T)

    def hz(duration):
        if o["zone"] == "two_zone":
            Vn = min(4.0 / 3.0 * math.pi * p["r_n"] ** 3, 0.5 * V)
            f_near = 1.0 if mode == "car" else min(1.0, Vn / V)
            return I.h_two_zone(duration, ir, er, V, aer, f_near, p["r_n"], p["s_air"])
        if o["h_mode"] == "steady":
            return I.h_steady(ir, er, V, aer)
        return I.h_eff(duration, ir, er, V, aer)

    h_T = hz(T)
    h_tau = hz(tau) if o["h_mode"] == "tau" else None
    if o["plugin_M"] and len(M_list) > 1:
        Mbar = sum(m * w for m, w, _ in M_list)
        M_list = [(Mbar, 1.0, M_list[0][2])]

    total = 0.0
    for M, w, rho in M_list:
        f = o["form"]
        if f == "cohort":
            P = I.risk_cohort(rho, M, T, tau, h_T, h_tau)
        elif f == "cohort_poisson":
            P = I.risk_cohort_poisson(rho, M, T, tau, h_T)
        elif f == "persistent_exact":
            P = I.risk_persistent_exact(rho, M, T, h_T)
        elif f == "persistent_mean":
            P = I.risk_persistent_mean(rho, M, T, h_T)
        else:
            raise ValueError(f)
        if o["closeprox"] and M > 0:
            if mode == "car":
                n_near, r_c = M, p["cp_rc_car"]
            else:
                dens_v = M / (env["L"] * env["W"])
                n_near, r_c = min(M, dens_v * math.pi * p["cp_rc_transit"] ** 2), p["cp_rc_transit"]
            Pcp = I.risk_close_proximity(rho, n_near, T, tau, r_c, p["cp_fspeak"], p["eta"],
                                         p["hid63"], p["mu_cv"], p["sigma_cv"])
            P = 1.0 - (1.0 - P) * (1.0 - Pcp)
        total += w * P
    return total


def _walk_risk(L, p, o):
    if o["walking_off"]:
        return 0.0
    lam = W.expected_encounters(L, p["dens"], p["d_c"], p["kappa"])
    return -math.expm1(-lam * p["rho"] * pbar(p))


def segment_list(route, p, o):
    """Evaluate every segment: returns list of dicts (kind, mode, risk, duration_h, ...)."""
    out = []
    for seg in route:
        kind = seg[0]
        if kind == "walk":
            L = float(seg[1])
            out.append(dict(kind="walk", mode="walk", L=L, T=L / p["v"] / 3600.0,
                            risk=_walk_risk(L, p, o)))
        elif kind == "walkmin":
            L = seg[1] * 60.0 * p["v"]
            out.append(dict(kind="walk", mode="walk", L=L, T=seg[1] / 60.0,
                            risk=_walk_risk(L, p, o)))
        elif kind == "transfer":
            L = p["transfer_min"] * 60.0 * p["v"]
            out.append(dict(kind="transfer", mode="transfer", L=L, T=p["transfer_min"] / 60.0,
                            risk=_walk_risk(L, p, o)))
        elif kind == "transit":
            mode, n = seg[1], seg[2]
            T = n * p[f"stop@{mode}"] / 60.0
            phi = 1.0 if o["phi_nominal"] else p[f"phi@{mode}"]
            M = max(phi * C.ENV[mode]["cap"] - 1.0, 0.0)
            rho = p["rho"] * p["rho_mult_enclosed"]
            out.append(dict(kind="transit", mode=mode, T=T, M=M,
                            risk=_enclosed_risk(mode, T, p, o, [(M, 1.0, rho)])))
        elif kind == "car":
            T = seg[1] / 60.0
            out.append(dict(kind="car", mode="car", T=T,
                            risk=_enclosed_risk("car", T, p, o, car_cotravellers(p))))
        else:
            raise ValueError(seg)
    return out


# ----------------------------------------------------------------------
# Composition of segment risks into a route risk
# ----------------------------------------------------------------------
_ZG = np.linspace(-8.5, 8.5, 4001)               # fine grid for the common factor Z ~ N(0,1)
_ZW = np.exp(-0.5 * _ZG ** 2) / math.sqrt(2 * math.pi) * (_ZG[1] - _ZG[0])
_ZW = _ZW / _ZW.sum()


def compose(ps, how="mult", rc=0.5):
    ps = [x for x in ps if x > 0.0]
    if not ps:
        return 0.0
    if how == "mult":
        return -math.expm1(sum(math.log1p(-x) for x in ps))
    if how == "add":
        return min(1.0, sum(ps))
    if how == "frechet_lo":          # comonotone infection events: union = max
        return max(ps)
    if how == "frechet_hi":          # mutually exclusive events: union = sum (capped)
        return min(1.0, sum(ps))
    if how == "copula":              # one-factor Gaussian copula, marginals fixed
        z = -ndtri(np.array(ps))     # z_i = Phi^{-1}(1 - p_i)
        a = math.sqrt(rc)
        u = (z[None, :] - a * _ZG[:, None]) / math.sqrt(1.0 - rc)
        S = log_ndtr(u).sum(axis=1)
        return float(-(_ZW * np.expm1(S)).sum())
    raise ValueError(how)


def route_risk(route, p=None, **opts):
    p = baseline_params() if p is None else p
    o = dict(DEFAULT_OPTS); o.update(opts)
    segs = segment_list(route, p, o)
    return compose([s["risk"] for s in segs], o["compose"], o["copula_rc"])


def all_routes(p=None, routes=None, **opts):
    p = baseline_params() if p is None else p
    routes = C.ROUTES if routes is None else routes
    return {k: route_risk(v, p, **opts) for k, v in routes.items()}


def all_routes_detail(p=None, **opts):
    p = baseline_params() if p is None else p
    o = dict(DEFAULT_OPTS); o.update(opts)
    res = {}
    for k, v in C.ROUTES.items():
        segs = segment_list(v, p, o)
        res[k] = dict(segments=segs, risk=compose([s["risk"] for s in segs], o["compose"], o["copula_rc"]))
    return res


if __name__ == "__main__":
    r = all_routes()
    for k in C.ROUTE_ORDER:
        print(f"{k:4s} {100*r[k]:9.4f} %")
