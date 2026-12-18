"""
sobol.py -- variance-based global sensitivity with GROUPED inputs.

Inputs are sampled independently (scheme "independent") and divided into the
groups defined in sampling.py (prevalence, occupancy, ventilation, emission &
infectiousness, inhalation, turnover & timing, pedestrian encounter model).
For each route the output is log10(risk).  Estimators:
    first-order (closed) index  S_g  = mean[ f(B) (f(AB_g) - f(A)) ] / Var     (Saltelli 2010)
    total-effect index          ST_g = mean[ (f(A) - f(AB_g))^2 ] / (2 Var)    (Jansen 1999)
where AB_g equals A with the columns of group g taken from B.
95% confidence intervals: bootstrap (200 resamples).
"""
import numpy as np
import pandas as pd

import config as C
import sampling as S

N_BASE = 8192
SEED = 7


def run_sobol(n=N_BASE, seed=SEED, n_boot=200):
    rng = np.random.default_rng(seed)
    d = len(S.FACTORS)
    UA = rng.uniform(size=(n, d)); UB = rng.uniform(size=(n, d))
    VA, VB = S.to_values(UA), S.to_values(UB)
    fA = np.log10(S.evaluate_matrix(VA)); fB = np.log10(S.evaluate_matrix(VB))
    idx = {f.key: j for j, f in enumerate(S.FACTORS)}
    fAB = {}
    for g, keys in S.GROUPS.items():
        VAB = VA.copy()
        cols = [idx[k] for k in keys]
        VAB[:, cols] = VB[:, cols]
        fAB[g] = np.log10(S.evaluate_matrix(VAB))

    def indices(ia):
        a, b = fA[ia], fB[ia]
        var = np.var(np.concatenate([a, b]), axis=0)
        s1 = {g: np.mean(b * (fAB[g][ia] - a), axis=0) / var for g in fAB}
        st = {g: 0.5 * np.mean((a - fAB[g][ia]) ** 2, axis=0) / var for g in fAB}
        return s1, st

    full = np.arange(n)
    s1, st = indices(full)
    boots = []
    for _ in range(n_boot):
        s1b, stb = indices(rng.integers(0, n, n))
        boots.append((s1b, stb))
    rows = []
    for g in S.GROUPS:
        for j, r in enumerate(C.ROUTE_ORDER):
            b1 = np.array([b[0][g][j] for b in boots]); bt = np.array([b[1][g][j] for b in boots])
            rows.append(dict(Group=g, Route=r, S1=s1[g][j], S1_lo=np.percentile(b1, 2.5), S1_hi=np.percentile(b1, 97.5),
                             ST=st[g][j], ST_lo=np.percentile(bt, 2.5), ST_hi=np.percentile(bt, 97.5)))
    df = pd.DataFrame(rows)
    var_out = pd.DataFrame(dict(Route=C.ROUTE_ORDER, Var_log10_risk=np.var(np.concatenate([fA, fB]), axis=0),
                                Sum_S1=[sum(s1[g][j] for g in S.GROUPS) for j in range(len(C.ROUTE_ORDER))]))
    return df, var_out


if __name__ == "__main__":
    import time
    t = time.time()
    df, v = run_sobol(2048, n_boot=50)
    print(df[df.Route.isin(["R2", "R8", "R10", "R11"])].round(3).to_string())
    print(v.round(3)); print(time.time() - t)
