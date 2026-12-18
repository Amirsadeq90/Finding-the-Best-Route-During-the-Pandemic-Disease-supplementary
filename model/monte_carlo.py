"""
monte_carlo.py -- global uncertainty analysis with three dependence schemes
(common / independent / copula; see sampling.py), plus PRCC.

Reported for every scheme: risk quantiles per route, the probability that each
route is the safest, rank distributions, Kendall tau with the baseline order
(all routes and the non-car subset), probability that the three safest routes
are preserved, and pairwise probabilities for decision-relevant route pairs.
"""
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata, norm

import config as C
import route_model as R
import sampling as S
from structural import NON_CAR, CAR_ONLY

N_DRAWS = 5000
SEED = 20241218
SCHEMES = ("common", "independent", "copula")

# pairs (a, b) listed so that a is safer than b in the baseline;  P_pct = P(risk_a < risk_b)
PAIRS = [("R11", "R6"), ("R11", "R8"), ("R8", "R9"), ("R8", "R2"), ("R2", "R5"), ("R5", "R4"),
         ("R4", "R3"), ("R3", "R10"), ("R10", "R1")]


def run_scheme(scheme, n=N_DRAWS, seed=SEED, corr=0.5):
    rng = np.random.default_rng(seed)
    U = S.unit_draws(n, scheme, rng, corr)
    V = S.to_values(U)
    Y = S.evaluate_matrix(V)                      # n x 11, fractions
    return V, Y


def rank_matrix(Y):
    return np.apply_along_axis(lambda r: rankdata(r, method="average"), 1, Y)


def summarize(Y, scheme):
    ids = C.ROUTE_ORDER
    base = np.array([R.all_routes()[k] for k in ids])
    nc_idx = [ids.index(k) for k in NON_CAR]
    n = Y.shape[0]
    Rk = rank_matrix(Y)
    best = Y.argmin(axis=1)
    rows = []
    for j, k in enumerate(ids):
        rows.append(dict(Scheme=scheme, Route=k, Baseline_pct=100 * base[j],
                         Median_pct=100 * np.median(Y[:, j]),
                         P05_pct=100 * np.percentile(Y[:, j], 5),
                         P95_pct=100 * np.percentile(Y[:, j], 95),
                         P_safest_pct=100 * np.mean(best == j),
                         P_safest_se_pct=100 * np.sqrt(np.mean(best == j) * (1 - np.mean(best == j)) / n),
                         Mean_rank=Rk[:, j].mean(),
                         Rank_P05=np.percentile(Rk[:, j], 5), Rank_P95=np.percentile(Rk[:, j], 95)))
    summ = pd.DataFrame(rows)

    kt_all = np.array([kendalltau(base, y)[0] for y in Y])
    kt_nc = np.array([kendalltau(base[nc_idx], y[nc_idx])[0] for y in Y])
    top3_b = set(np.argsort(base)[:3])
    top3 = np.array([set(np.argsort(y)[:3]) == top3_b for y in Y])
    nc_best_b = nc_idx[int(np.argmin(base[nc_idx]))]
    nc_best = np.array([nc_idx[int(np.argmin(y[nc_idx]))] for y in Y])
    car_safest = np.mean([ids[b] in CAR_ONLY for b in best])
    # excess risk when following the baseline recommendation (non-car subset)
    regret = np.array([y[nc_best_b] / y[nc_idx].min() for y in Y])
    metrics = dict(Scheme=scheme,
                   Kendall_all_mean=kt_all.mean(), Kendall_all_P05=np.percentile(kt_all, 5),
                   Kendall_noncar_mean=kt_nc.mean(), Kendall_noncar_P05=np.percentile(kt_nc, 5),
                   P_top3_preserved_pct=100 * top3.mean(),
                   P_car_only_safest_pct=100 * car_safest,
                   P_baseline_best_noncar_still_best_pct=100 * np.mean(nc_best == nc_best_b),
                   Median_risk_ratio_baselineBestNonCar_vs_drawBest=np.median(regret),
                   P95_risk_ratio_baselineBestNonCar_vs_drawBest=np.percentile(regret, 95))
    pw = []
    for a, b_ in PAIRS:
        ja, jb = ids.index(a), ids.index(b_)
        pw.append(dict(Scheme=scheme, Pair=f"{a} < {b_}",
                       Baseline_holds=bool(base[ja] < base[jb]),
                       P_pct=100 * np.mean(Y[:, ja] < Y[:, jb])))
    rank_dist = pd.DataFrame({k: [100 * np.mean(Rk[:, j] == r) for r in range(1, 12)]
                              for j, k in enumerate(ids)}, index=range(1, 12))
    rank_dist.index.name = "Rank"
    return summ, metrics, pd.DataFrame(pw), rank_dist.reset_index()


def prcc(V, Y, outputs=("R2", "R8", "R10", "R1")):
    """Partial rank correlation coefficients of each input with log10 risk."""
    d = V.shape[1]
    Xr = np.apply_along_axis(rankdata, 0, V)
    rows = []
    for out in outputs:
        j = C.ROUTE_ORDER.index(out)
        yr = rankdata(Y[:, j])
        for i, f in enumerate(S.FACTORS):
            others = np.delete(Xr, i, axis=1)
            A = np.column_stack([np.ones(len(yr)), others])
            rx = Xr[:, i] - A @ np.linalg.lstsq(A, Xr[:, i], rcond=None)[0]
            ry = yr - A @ np.linalg.lstsq(A, yr, rcond=None)[0]
            rows.append(dict(Route=out, Key=f.key, Input=f.label, Group=f.group,
                             PRCC=float(np.corrcoef(rx, ry)[0, 1])))
    return pd.DataFrame(rows)


def run_all(n=N_DRAWS, seed=SEED):
    out = dict(summary=[], metrics=[], pairs=[], rank=[], draws={})
    for sc in SCHEMES:
        V, Y = run_scheme(sc, n, seed)
        s, m, p, rd = summarize(Y, sc)
        out["summary"].append(s); out["metrics"].append(m); out["pairs"].append(p)
        rd.insert(0, "Scheme", sc); out["rank"].append(rd)
        out["draws"][sc] = (V, Y)
    out["summary"] = pd.concat(out["summary"], ignore_index=True)
    out["metrics"] = pd.DataFrame(out["metrics"])
    out["pairs"] = pd.concat(out["pairs"], ignore_index=True)
    out["rank"] = pd.concat(out["rank"], ignore_index=True)
    V, Y = out["draws"]["independent"]
    out["prcc"] = prcc(V, Y)
    # convergence / seed repeatability of the key statistic
    conv = []
    for sd in (1, 2, 3, 4, 5):
        _, Yk = run_scheme("independent", 2000, sd)
        best_nc = [NON_CAR[int(np.argmin([y[C.ROUTE_ORDER.index(k)] for k in NON_CAR]))] for y in Yk]
        conv.append(dict(Seed=sd, N=2000,
                         P_R8_best_noncar_pct=100 * np.mean(np.array(best_nc) == "R8"),
                         Kendall_noncar_mean=np.mean([kendalltau([R.all_routes()[k] for k in NON_CAR],
                                                                 [y[C.ROUTE_ORDER.index(k)] for k in NON_CAR])[0] for y in Yk])))
    out["convergence"] = pd.DataFrame(conv)
    return out


if __name__ == "__main__":
    import time
    t = time.time()
    res = run_all()
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(res["metrics"].round(3).T)
    print(res["summary"][res["summary"].Scheme == "independent"].round(4))
    print(res["pairs"].round(1))
    print(res["convergence"].round(2))
    print(time.time() - t)
