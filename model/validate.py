"""
validate.py -- independent consistency checks of the implementation.
Every check prints PASS/FAIL; run_all.py aborts if any check fails.
"""
import math
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp, quad

import config as C
import indoor as I
import walking as W
import route_model as R

PUBLISHED_PBAR = {0.0: 6.26e-4, 0.001: 6.47e-4, 0.01: 8.30e-4}


def checks():
    out = []
    ok = lambda name, cond, detail="": out.append(dict(Check=name, Passed=bool(cond), Detail=detail))

    # 1. encounter model reproduces the manuscript's mean encounter risks
    for eta, ref in PUBLISHED_PBAR.items():
        v = W.mean_encounter_risk(eta=eta)
        ok(f"P_enc(eta={eta}) = {ref:.2e}", abs(v - ref) / ref < 0.005, f"computed {v:.4e}")

    # 2. brute-force trapezoid (notebook method) agrees with the quadrature
    kv = 1.4 * 1.12
    # (direct comparison of the doses)
    bb = 0.4; sc = math.sqrt(1.5 ** 2 - bb ** 2); t = np.linspace(-sc / kv, sc / kv, 20001)
    d_trap = np.trapezoid(W.v_eq(np.sqrt(bb ** 2 + (kv * t) ** 2), 0.001), t) / 60.0
    xg, wg = np.polynomial.legendre.leggauss(96)
    s = 0.5 * sc * (xg + 1); d_gl = 2 * (W.v_eq(np.sqrt(bb ** 2 + s ** 2), 0.001) * 0.5 * sc * wg).sum() / (60 * kv)
    ok("Dose integral: Gauss-Legendre vs fine trapezoid", abs(d_trap - d_gl) / d_trap < 1e-4, f"{d_gl:.6e} vs {d_trap:.6e}")

    # 3. h(T) equals the closed-form AIRC mass balance solved numerically
    env = C.ENV["subway"]; T = 0.15; x = I.ivrr(env["aer"])
    sol = solve_ivp(lambda t, y: [C.ER_Q / env["V"] - x * y[0], env["ir"] * y[0]], [0, T], [0, 0], rtol=1e-11, atol=1e-14)
    h_num = sol.y[1, -1] / T
    ok("h(T): closed form vs ODE of the mass balance", abs(h_num - I.h_eff(T, env["ir"], C.ER_Q, env["V"], env["aer"])) / h_num < 1e-6)

    # 4. exact binomial identity and Jensen inequality
    rho, M, T, h = 0.05, 12, 0.3, 0.7
    direct = 1 - sum(math.comb(M, n) * rho ** n * (1 - rho) ** (M - n) * math.exp(-n * h * T) for n in range(M + 1))
    ok("Proposition 1 binomial sum == closed form", abs(direct - I.risk_persistent_exact(rho, M, T, h)) < 1e-12)
    ok("Jensen: mean-count >= exact", I.risk_persistent_mean(rho, M, T, h) >= I.risk_persistent_exact(rho, M, T, h))
    ok("Cohort with tau = T reduces to exact", abs(I.risk_cohort(rho, M, T, T, h) - I.risk_persistent_exact(rho, M, T, h)) < 1e-12)
    ok("Cohort -> mean-count for small h tau", abs(I.risk_cohort(0.01, 100, 0.2, 0.1, 1e-4) / I.risk_cohort_poisson(0.01, 100, 0.2, 0.1, 1e-4) - 1) < 1e-4)

    # 5. two-zone model reduces to the well-mixed model for infinitely fast inter-zone mixing
    env = C.ENV["bus"]
    h_wm = I.h_eff(0.2, env["ir"], C.ER_Q, env["V"], env["aer"])
    h_tz = I.h_two_zone(0.2, env["ir"], C.ER_Q, env["V"], env["aer"], 0.3, s_air=1e7)
    ok("Two-zone -> well-mixed (beta -> infinity)", abs(h_wm - h_tz) / h_wm < 1e-5)

    # 6. composition rules
    ps = [0.01, 0.02, 0.005]
    ok("Multiplicative composition", abs(R.compose(ps) - (1 - 0.99 * 0.98 * 0.995)) < 1e-12)
    ok("Copula r->0 equals independence", abs(R.compose(ps, "copula", 1e-9) - R.compose(ps)) < 1e-9)
    ok("Copula r->1 equals max (comonotone)", abs(R.compose(ps, "copula", 0.995) - max(ps)) < 2e-4)
    ok("Frechet bounds bracket independence", R.compose(ps, "frechet_lo") <= R.compose(ps) <= R.compose(ps, "frechet_hi"))

    # 7. LIPP reduction: minimising P == minimising sum of -ln(1-p) over the candidate routes
    r = R.all_routes()
    w = {k: sum(-math.log1p(-s["risk"]) for s in R.segment_list(C.ROUTES[k], R.baseline_params(), dict(R.DEFAULT_OPTS)))
         for k in C.ROUTE_ORDER}
    ok("Shortest-path weights order = risk order", sorted(r, key=r.get) == sorted(w, key=w.get))

    # 8. scenario consistency
    p = R.baseline_params(); p["car_scenario"] = "C1"
    ok("Solo car has zero risk", R.route_risk(C.ROUTES["R6"], p) == 0.0)
    return pd.DataFrame(out)


if __name__ == "__main__":
    df = checks(); print(df.to_string(index=False)); print("ALL PASSED" if df.Passed.all() else "FAILURES")
