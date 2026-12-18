"""
case_study.py -- Tehran case study (baseline results, occupancy / car scenarios,
transfer, approximation checks, walking limits, time-risk Pareto analysis).
Every function returns pandas DataFrames; run_all.py writes them to CSV.
"""
import math
import numpy as np
import pandas as pd

import config as C
import indoor as I
import walking as W
import route_model as R


def base_params_with(**kw):
    p = R.baseline_params()
    p.update(kw)
    return p


def walking_metres(route, p):
    return sum(s["L"] for s in R.segment_list(route, p, dict(R.DEFAULT_OPTS)) if s["kind"] == "walk")


# ---------------------------------------------------------------- 1. baseline
def baseline_table(p=None, **opts):
    p = R.baseline_params() if p is None else p
    det = R.all_routes_detail(p, **opts)
    rows = []
    for k in C.ROUTE_ORDER:
        segs = det[k]["segments"]
        meta = C.ROUTE_META[k]
        walk_m = sum(s["L"] for s in segs if s["kind"] == "walk")
        r = dict(Route=k, Source=meta["source"], Modes=meta["label"], Distance_km=meta["km"],
                 Duration_min=meta["minutes"], Walking_m=round(walk_m),
                 Risk_pct=100 * det[k]["risk"])
        for kind, name in [("walk", "Walk"), ("transfer", "Transfer"), ("transit", "Transit"), ("car", "Car")]:
            r[f"{name}_pct"] = 100 * sum(s["risk"] for s in segs if s["kind"] == kind)
        rows.append(r)
    df = pd.DataFrame(rows)
    df["Rank"] = df["Risk_pct"].rank(method="min").astype(int)
    df["Walk_share_pct"] = np.where(df.Risk_pct > 0, 100 * (df.Walk_pct + df.Transfer_pct) / (df.Walk_pct + df.Transfer_pct + df.Transit_pct + df.Car_pct), np.nan)
    return df


def segment_detail(p=None):
    p = R.baseline_params() if p is None else p
    det = R.all_routes_detail(p)
    rows = []
    for k in C.ROUTE_ORDER:
        for i, s in enumerate(det[k]["segments"], 1):
            rows.append(dict(Route=k, Segment=i, Kind=s["kind"], Mode=s["mode"],
                             Duration_min=60 * s["T"], Walk_length_m=s.get("L", np.nan),
                             CoTravellers_M=s.get("M", np.nan), Risk_pct=100 * s["risk"]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 2. mode summary
def mode_summary(p=None, exposure_min=10.0, walk_m=1000.0):
    """Why do modes differ?  Reference exposure: 10 min enclosed, 1 km walking."""
    p = R.baseline_params() if p is None else p
    T = exposure_min / 60.0
    rows = []
    for m in C.ENCLOSED:
        env = C.ENV[m]
        h = I.h_eff(T, p[f"ir@{m}"], p[f"er@{m}"], env["V"], p[f"aer@{m}"])
        if m == "car":
            Mlist = R.car_cotravellers(p)
            M = sum(a * w for a, w, _ in Mlist)
            P = R._enclosed_risk("car", T, p, dict(R.DEFAULT_OPTS), Mlist)
            tau = T
        else:
            M = max(p[f"phi@{m}"] * env["cap"] - 1, 0)
            tau = min(p[f"tau@{m}"] / 60.0, T)
            P = R._enclosed_risk(m, T, p, dict(R.DEFAULT_OPTS), [(M, 1.0, p["rho"])])
        rows.append(dict(Environment=m, Volume_m3=env["V"], AER_per_h=p[f"aer@{m}"],
                         Volume_per_person_m3=env["V"] / max(M + 1, 1),
                         Expected_cotravellers_M=M, Expected_infectious_rho_M=p["rho"] * M,
                         h_per_infector_per_h=h, hT_per_infector=h * T,
                         Risk_per_10min_pct=100 * P))
    lam = W.expected_encounters(walk_m, p["dens"], p["d_c"], p["kappa"])
    rows.append(dict(Environment="walk (per 1 km)", Volume_m3=np.nan, AER_per_h=np.nan,
                     Volume_per_person_m3=np.nan, Expected_cotravellers_M=lam,
                     Expected_infectious_rho_M=p["rho"] * lam, h_per_infector_per_h=np.nan,
                     hT_per_infector=R.pbar(p),
                     Risk_per_10min_pct=100 * R._walk_risk(walk_m, p, dict(R.DEFAULT_OPTS))))
    df = pd.DataFrame(rows)
    df = df.rename(columns={"Risk_per_10min_pct": "Risk_pct (10 min enclosed | 1 km walk)"})
    return df


# ---------------------------------------------------------------- 3. scenarios
def occupancy_scenarios():
    rows = []
    for phi in C.PHI_SCENARIOS:
        p = R.baseline_params()
        for m in C.TRANSIT:
            p[f"phi@{m}"] = phi
        r = R.all_routes(p)
        rows.append(dict(Scenario=f"phi={phi:.2f}", **{k: 100 * r[k] for k in C.ROUTE_ORDER}))
    return pd.DataFrame(rows)


def car_scenarios(ref_routes=("R6", "R9", "R11")):
    rows = []
    for sc, desc in [("C1", "Solo private car (no co-traveller)"),
                     ("C2", "Private car + 1 household member (rho_hh = rho)"),
                     ("C3", "Taxi / ride-hailing: driver + Bin(3, 1/3) passengers [baseline]"),
                     ("C4", "Fully occupied car, 3 co-travellers")]:
        p = R.baseline_params(); p["car_scenario"] = sc
        r = R.all_routes(p)
        rows.append(dict(Scenario=sc, Description=desc, **{k: 100 * r[k] for k in ref_routes}))
    # additional sensitivity of C2 to household clustering and size
    for k_hh, f in [(1, 3), (1, 5), (3, 1), (3, 5)]:
        p = R.baseline_params(); p.update(car_scenario="C2", k_hh=k_hh, f_hh=f)
        r = R.all_routes(p)
        rows.append(dict(Scenario=f"C2 (k={k_hh}, f_hh={f})",
                         Description=f"Household: {k_hh} co-traveller(s), prevalence x{f}",
                         **{k: 100 * r[k] for k in ref_routes}))
    # ride-hailing occupancy
    for po in (0.0, 0.5, 1.0):
        p = R.baseline_params(); p.update(car_scenario="C3", p_occ=po)
        r = R.all_routes(p)
        rows.append(dict(Scenario=f"C3 (p_occ={po:g})", Description="Taxi, seat-occupancy probability",
                         **{k: 100 * r[k] for k in ref_routes}))
    return pd.DataFrame(rows)


def transfer_detail():
    p = R.baseline_params()
    rows = []
    for dens in C.DENS_SCENARIOS:
        q = dict(p); q["dens"] = dens
        L = q["transfer_min"] * 60 * q["v"]
        lam = W.expected_encounters(L, dens, q["d_c"], q["kappa"])
        P = R._walk_risk(L, q, dict(R.DEFAULT_OPTS))
        rows.append(dict(Density_ped_m2=dens, Transfer_min=q["transfer_min"], Path_length_m=L,
                         Expected_encounters=lam, Mean_encounter_risk=R.pbar(q), Transfer_risk_pct=100 * P))
    return pd.DataFrame(rows)


def walking_scenarios():
    rows = []
    for dens in C.DENS_SCENARIOS:
        for eta in C.ETA_SCENARIOS:
            p = R.baseline_params(); p.update(dens=dens, eta=eta)
            r = R.all_routes(p)
            rows.append(dict(Density=dens, eta=eta, Pbar_enc=R.pbar(p), **{k: 100 * r[k] for k in C.ROUTE_ORDER}))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 4. approximations
def approximation_check():
    """Editor #4 / Reviewer 2 #2: exact (binomial) risk versus the risk at the mean
    infectious count, for every enclosed segment of the case study and a grid."""
    rows = []
    p = R.baseline_params()
    for phi in (0.25, 0.6, 1.0):
        for m, n in [("subway", 3), ("subway", 6), ("brt", 9), ("bus", 18)]:
            env = C.ENV[m]
            T = n * p[f"stop@{m}"] / 60
            M = phi * env["cap"] - 1
            h = I.h_eff(T, p[f"ir@{m}"], p[f"er@{m}"], env["V"], p[f"aer@{m}"])
            ex = I.risk_persistent_exact(p["rho"], M, T, h)
            mc = I.risk_persistent_mean(p["rho"], M, T, h)
            rows.append(dict(Case=f"{m}, {n} stops, phi={phi}", M=M, rho_M=p["rho"] * M, hT=h * T,
                             Exact_pct=100 * ex, MeanCount_pct=100 * mc, Rel_error_pct=100 * (mc - ex) / ex))
    # taxi: expectation over the occupancy distribution vs plug-in
    for po in (1 / 3, 0.5, 1.0):
        q = R.baseline_params(); q.update(car_scenario="C3", p_occ=po)
        T = 28 / 60
        h = I.h_eff(T, q["ir@car"], q["er@car"], C.ENV["car"]["V"], q["aer@car"])
        lst = R.car_cotravellers(q)
        EP = sum(w * I.risk_persistent_exact(r, M, T, h) for M, w, r in lst)
        Mbar = sum(M * w for M, w, r in lst)
        Pbar_in = I.risk_persistent_exact(q["rho"], Mbar, T, h)
        Pmean = I.risk_persistent_mean(q["rho"], Mbar, T, h)
        rows.append(dict(Case=f"taxi 28 min, p_occ={po:.2f}", M=Mbar, rho_M=q["rho"] * Mbar, hT=h * T,
                         Exact_pct=100 * EP, MeanCount_pct=100 * Pmean,
                         Rel_error_pct=100 * (Pmean - EP) / EP,
                         PlugIn_exactform_pct=100 * Pbar_in))
    return pd.DataFrame(rows)


def approximation_grid():
    """Relative error of 1-exp(-M rho h T) w.r.t. the exact binomial form."""
    rows = []
    for rho in (0.005, 0.01, 0.05, 0.1, 0.2):
        for M in (3, 10, 50, 200):
            for hT in np.logspace(-4, 1.0, 26):
                ex = I.risk_persistent_exact(rho, M, 1.0, hT)
                mc = I.risk_persistent_mean(rho, M, 1.0, hT)
                rows.append(dict(rho=rho, M=M, hT=hT, rho_M=rho * M, Exact=ex, MeanCount=mc, RelErr=(mc - ex) / ex))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 5. walking limit and Pareto
def walking_limit_table(p=None, caps=(500, 1000, 1500, 2000, 2500, 3000, 1e9)):
    p = R.baseline_params() if p is None else p
    risk = R.all_routes(p)
    walk = {k: walking_metres(C.ROUTES[k], p) for k in C.ROUTE_ORDER}
    rows = []
    for cap in caps:
        ok = [k for k in C.ROUTE_ORDER if walk[k] <= cap]
        ok_nc = [k for k in ok if not any(s[0] == "car" for s in C.ROUTES[k])]
        row = dict(Max_walk_m=("none" if cap > 1e8 else int(cap)), Feasible_routes=",".join(ok))
        for lab, pool in (("all modes", ok), ("without car", ok_nc)):
            if pool:
                b = min(pool, key=lambda k: risk[k])
                row[f"Safest ({lab})"] = b
                row[f"Risk_pct ({lab})"] = 100 * risk[b]
            else:
                row[f"Safest ({lab})"] = "-"
                row[f"Risk_pct ({lab})"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(dict(Route=C.ROUTE_ORDER, Walking_m=[round(walk[k]) for k in C.ROUTE_ORDER]))


def pareto(p=None, **opts):
    """Non-dominated routes in (duration, risk); duration from the navigation platforms."""
    p = R.baseline_params() if p is None else p
    risk = R.all_routes(p, **opts)
    df = pd.DataFrame(dict(Route=C.ROUTE_ORDER,
                           Duration_min=[C.ROUTE_META[k]["minutes"] for k in C.ROUTE_ORDER],
                           Risk_pct=[100 * risk[k] for k in C.ROUTE_ORDER],
                           UsesCar=[any(s[0] == "car" for s in C.ROUTES[k]) for k in C.ROUTE_ORDER]))

    def front(d):
        out = []
        for i, r in d.iterrows():
            dom = ((d.Duration_min <= r.Duration_min) & (d.Risk_pct <= r.Risk_pct) &
                   ((d.Duration_min < r.Duration_min) | (d.Risk_pct < r.Risk_pct))).any()
            out.append(not dom)
        return out
    df["Pareto_all"] = front(df)
    nc = df[~df.UsesCar]
    df["Pareto_without_car"] = False
    df.loc[nc.index, "Pareto_without_car"] = front(nc)
    return df
