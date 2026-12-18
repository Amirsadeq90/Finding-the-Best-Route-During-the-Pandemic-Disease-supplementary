"""
oat.py -- one-at-a-time (OAT) parametric sensitivity.

Each uncertain input is moved to the 5th and 95th percentile of its marginal
distribution (the same distributions as in the Monte-Carlo analysis, see
sampling.py), all other inputs staying at baseline.  Two variants:
  * single input      (e.g. only the subway air-exchange rate)
  * parameter type    (e.g. the air-exchange rate of ALL vehicles together)
Effects are reported as log10 ratios (risk_perturbed / risk_baseline) so that
routes whose risks differ by orders of magnitude are comparable, together with
the effect on the ranking.
"""
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

import config as C
import route_model as R
import sampling as S
from structural import NON_CAR, CAR_ONLY


def _bounds(f):
    d = f.dist
    if d.kind == "categorical":
        return float(d.values[0]), float(d.values[-1])
    return float(d.ppf(0.05)), float(d.ppf(0.95))


def _risk_vec(p):
    r = R.all_routes(p)
    return np.array([r[k] for k in C.ROUTE_ORDER])


def run_oat():
    base_p = R.baseline_params()
    base = _risk_vec(base_p)
    ids = np.array(C.ROUTE_ORDER)
    nc = [i for i, k in enumerate(C.ROUTE_ORDER) if k in NON_CAR]

    def summarize(label, keys, bounds, level, group):
        out = []
        for side, idx in (("low", 0), ("high", 1)):
            p = dict(base_p)
            for k, bd in zip(keys, bounds):
                p[k] = bd[idx]
            v = _risk_vec(p)
            with np.errstate(divide="ignore", invalid="ignore"):
                dlog = np.log10(v / base)
            out.append(dict(Level=level, Group=group, Input=label, Side=side,
                            Value=",".join(f"{bd[idx]:.4g}" for bd in bounds),
                            Best_route=ids[np.argmin(v)],
                            Best_noncar=ids[nc][np.argmin(v[nc])],
                            Kendall_all=kendalltau(base, v)[0],
                            Kendall_noncar=kendalltau(base[nc], v[nc])[0],
                            Mean_dlog10_noncar=np.mean(dlog[nc]),
                            Mean_abs_dlog10_noncar=np.mean(np.abs(dlog[nc])),
                            Max_abs_dlog10_all=np.nanmax(np.abs(dlog)),
                            **{k: x for k, x in zip(C.ROUTE_ORDER, dlog)}))
        return out

    rows = []
    for f in S.FACTORS:
        rows += summarize(f.label, [f.key], [_bounds(f)], "single input", f.group)
    for t, keys in S.TYPES.items():
        fs = [next(f for f in S.FACTORS if f.key == k) for k in keys]
        label = fs[0].label if len(fs) == 1 else fs[0].label.split(" (")[0] + " (all modes)"
        rows += summarize(label, keys, [_bounds(f) for f in fs], "parameter type", fs[0].group)
    df = pd.DataFrame(rows)
    # tornado-style summary for parameter types
    t = df[df.Level == "parameter type"].copy()
    piv = t.pivot_table(index=["Input", "Group"], columns="Side",
                        values="Mean_dlog10_noncar").reset_index()
    piv["Swing"] = (piv["high"] - piv["low"]).abs()
    piv = piv.sort_values("Swing", ascending=False)
    kmin = t.groupby("Input").agg(Min_Kendall_noncar=("Kendall_noncar", "min"),
                                  Best_noncar_changes=("Best_noncar", lambda s: (s != "R8").any()),
                                  Best_all_changes=("Best_route", lambda s: (s != "R11").any())).reset_index()
    piv = piv.merge(kmin, on="Input")
    return df, piv
