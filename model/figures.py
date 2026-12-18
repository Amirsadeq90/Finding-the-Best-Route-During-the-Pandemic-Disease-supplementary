"""
figures.py -- publication figures (English labels, >= 9 pt text, 300 dpi PNG + vector PDF).
Reads the CSV tables written by run_all.py, so figures can be regenerated without re-running the analyses.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm

import config as C

TAB = os.path.join(C.OUT_DIR, "tables")
FIG = os.path.join(C.OUT_DIR, "figures")

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10.5, "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5, "legend.fontsize": 9.5, "figure.dpi": 120, "savefig.dpi": 300,
    "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans",
})
COL = dict(walk="#4c72b0", transfer="#dd8452", transit="#55a868", car="#c44e52")
TYPE_COL = {"Walk only": "#8172b3", "Transit": "#55a868", "Car only": "#c44e52", "Hybrid": "#dd8452"}


def _t(name):
    return pd.read_csv(os.path.join(TAB, name))


def _save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".png"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def route_type(r):
    lab = C.ROUTE_META[r]["label"]
    if lab == "Walk only": return "Walk only"
    if lab == "Car only": return "Car only"
    if "Car" in lab: return "Hybrid"
    return "Transit"


def fig_route_risk():
    d = _t("route_baseline.csv").sort_values("Risk_pct").reset_index(drop=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw=dict(width_ratios=[1.15, 1]))
    y = np.arange(len(d))
    cols = [TYPE_COL[route_type(r)] for r in d.Route]
    ax[0].barh(y, d.Risk_pct, color=cols)
    ax[0].set_xscale("log"); ax[0].set_yticks(y); ax[0].set_yticklabels(d.Route); ax[0].invert_yaxis()
    ax[0].set_xlabel("Infection probability of the route (%) [log scale]")
    ax[0].set_title("(a) Baseline route risk")
    for yi, v in zip(y, d.Risk_pct):
        ax[0].text(v * 1.12, yi, f"{v:.3f}", va="center", fontsize=9)
    ax[0].set_xlim(1e-3, d.Risk_pct.max() * 4)
    from matplotlib.patches import Patch
    ax[0].legend(handles=[Patch(color=c, label=l) for l, c in TYPE_COL.items()], loc="upper right", frameon=False)
    comp = d[["Walk_pct", "Transfer_pct", "Transit_pct", "Car_pct"]].values
    share = 100 * comp / comp.sum(axis=1, keepdims=True)
    left = np.zeros(len(d))
    for j, (k, c) in enumerate(zip(["Walking", "Transfer corridor", "Transit vehicle", "Car cabin"],
                                   [COL["walk"], COL["transfer"], COL["transit"], COL["car"]])):
        ax[1].barh(y, share[:, j], left=left, color=c, label=k); left += share[:, j]
    ax[1].set_yticks(y); ax[1].set_yticklabels(d.Route); ax[1].invert_yaxis()
    ax[1].set_xlabel("Share of the route's total risk (%)"); ax[1].set_xlim(0, 100)
    ax[1].set_title("(b) Contribution of each exposure type")
    ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
    fig.tight_layout()
    _save(fig, "fig1_route_risk")


def fig_scenarios():
    occ = _t("occupancy_scenarios.csv"); car = _t("car_scenarios.csv")
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.3))
    phis = [0.25, 0.5, 0.75, 1.0]
    for r in ["R2", "R3", "R4", "R5", "R8", "R10"]:
        ax[0].plot(phis, occ[r], marker="o", label=r)
    ax[0].set_xlabel("Occupancy fraction of nominal capacity, $\\varphi$"); ax[0].set_ylabel("Route infection probability (%)")
    ax[0].set_title("(a) Occupancy of public transport"); ax[0].legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax[0].set_xticks(phis)
    main = car[car.Scenario.isin(["C1", "C2", "C3", "C4"])]
    x = np.arange(len(main)); w = 0.38
    ax[1].bar(x - w / 2, main.R6.clip(lower=1e-5), w, label="R6 (car only)", color="#c44e52")
    ax[1].bar(x + w / 2, main.R11.clip(lower=1e-5), w, label="R11 (car only)", color="#e08f91")
    ax[1].set_yscale("log"); ax[1].set_xticks(x); ax[1].set_xticklabels(main.Scenario)
    ax[1].set_ylabel("Infection probability (%) [log scale]"); ax[1].set_title("(b) Car co-traveller scenarios")
    for xi, v in zip(x, main.R6):
        if v == 0: ax[1].text(xi - w / 2, 2e-5, "0", ha="center", fontsize=9)
    sat = _t("car_saturation_bound.csv")
    ax[1].plot(x, sat.Saturation_bound_pct.clip(lower=1e-5), "k_", markersize=26, mew=2, label="Upper bound (certain transmission)")
    ax[1].legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)
    ax[1].set_ylim(1e-5, 5)
    em = _t("emission_sweep.csv")
    for r, c in [("R11", "#c44e52"), ("R9", "#dd8452"), ("R8", "#55a868"), ("R2", "#4c72b0"), ("R10", "#8172b3")]:
        ax[2].plot(em.ER_multiplier, em[r], marker="o", label=r, color=c)
    ax[2].set_xscale("log"); ax[2].set_yscale("log")
    ax[2].set_xlabel("Multiplier of vehicle quanta emission rate"); ax[2].set_ylabel("Infection probability (%)")
    ax[2].set_title("(c) Vehicle emission-rate sweep"); ax[2].legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.2), columnspacing=0.8, handlelength=1.2)
    fig.tight_layout(); _save(fig, "fig2_scenarios")


def fig_approximation():
    g = _t("approximation_grid.csv"); a = _t("approximation_check.csv")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for (rho, M), d in g.groupby(["rho", "M"]):
        if (rho, M) in [(0.01, 10), (0.01, 200), (0.05, 50), (0.2, 50), (0.2, 200)]:
            ax[0].plot(d.hT, 100 * d.RelErr, label=f"$\\rho$={rho:g}, M={M}")
    ax[0].axvspan(1e-5, 7e-4, color="grey", alpha=0.2); ax[0].text(1.2e-5, 60, "case-study\nrange", fontsize=9)
    ax[0].set_xscale("log"); ax[0].set_yscale("symlog", linthresh=0.01)
    ax[0].set_xlabel("Per-co-traveller dose $hT$"); ax[0].set_ylabel("Overestimation by mean-count formula (%)")
    ax[0].set_title("(a) $1-e^{-M\\rho hT}$ versus exact binomial form"); ax[0].legend(frameon=False, fontsize=8.5)
    ax[0].set_ylim(0, 1e3)
    tx = a[a.Case.str.startswith("taxi")]
    x = np.arange(len(tx)); w = 0.27
    ax[1].bar(x - w, tx.Exact_pct, w, label="E over occupancy distribution (exact)", color="#4c72b0")
    ax[1].bar(x, tx.PlugIn_exactform_pct, w, label="Risk at mean $M$ (exact form)", color="#55a868")
    ax[1].bar(x + w, tx.MeanCount_pct, w, label="Risk at mean $M$ (mean-count form)", color="#dd8452")
    ax[1].set_xticks(x); ax[1].set_xticklabels([c.split(", ")[1] for c in tx.Case])
    ax[1].set_ylabel("Taxi trip (28 min) infection probability (%)"); ax[1].set_title("(b) Substituting the mean occupancy")
    ax[1].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout(); _save(fig, "fig3_approximation")


def fig_pareto():
    d = _t("pareto.csv")
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for _, r in d.iterrows():
        c = TYPE_COL[route_type(r.Route)]
        ax.scatter(r.Duration_min, r.Risk_pct, s=70 if r.Pareto_all or r.Pareto_without_car else 40,
                   color=c, edgecolor="k" if (r.Pareto_all or r.Pareto_without_car) else "none", zorder=3)
        ax.annotate(r.Route, (r.Duration_min, r.Risk_pct), textcoords="offset points", xytext=(6, 4), fontsize=9)
    f2 = d[d.Pareto_without_car].sort_values("Duration_min")
    ax.step(f2.Duration_min, f2.Risk_pct, where="post", color="#55a868", lw=1.6, label="Pareto front without car")
    f1 = d[d.Pareto_all].sort_values("Duration_min")
    ax.scatter(f1.Duration_min, f1.Risk_pct, marker="*", s=220, color="gold", edgecolor="k", zorder=4, label="Pareto-optimal overall")
    ax.set_yscale("log"); ax.set_xlabel("Travel time reported by navigation platform (min)")
    ax.set_ylabel("Infection probability (%) [log scale]"); ax.set_title("Travel time versus infection risk")
    ax.legend(frameon=False, loc="upper right"); ax.grid(alpha=0.25, which="both")
    fig.tight_layout(); _save(fig, "fig4_pareto")


def fig_oat():
    t = _t("oat_types.csv").sort_values("Swing", ascending=True)
    t = t[t.Swing > 1e-4]
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    y = np.arange(len(t))
    ax.barh(y, t.low, color="#4c72b0", label="5th percentile of input")
    ax.barh(y, t.high, color="#dd8452", alpha=0.85, label="95th percentile of input")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels(t.Input)
    ax.set_xlabel("Mean change of log$_{10}$(risk) over routes without a car leg")
    ax.set_title("One-at-a-time sensitivity (parameter types, all modes together)")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); _save(fig, "fig5_oat_tornado")


def fig_mc():
    s = _t("mc_summary.csv"); s = s[s.Scheme == "independent"].set_index("Route").loc[C.ROUTE_ORDER]
    rd = _t("mc_rank_distribution.csv"); m = _t("mc_metrics.csv")
    order = s.sort_values("Baseline_pct").index.tolist()
    fig, ax = plt.subplots(1, 3, figsize=(15, 5), gridspec_kw=dict(width_ratios=[1.1, 1.1, 0.9]))
    y = np.arange(len(order))
    ss = s.loc[order]
    ax[0].hlines(y, ss.P05_pct, ss.P95_pct, color="#4c72b0", lw=3)
    ax[0].scatter(ss.Median_pct, y, color="#4c72b0", s=40, zorder=3, label="Median (5th-95th percentile)")
    ax[0].scatter(ss.Baseline_pct, y, marker="D", color="#c44e52", s=40, zorder=3, label="Baseline")
    ax[0].set_xscale("log"); ax[0].set_yticks(y); ax[0].set_yticklabels(order); ax[0].invert_yaxis()
    ax[0].set_xlabel("Infection probability (%) [log scale]"); ax[0].set_title("(a) Risk under joint uncertainty")
    ax[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    d = rd[rd.Scheme == "independent"].set_index("Rank")[order]
    im = ax[1].imshow(d.values.T, cmap="viridis", aspect="auto", vmin=0, vmax=100)
    ax[1].set_xticks(range(11)); ax[1].set_xticklabels(range(1, 12)); ax[1].set_yticks(y); ax[1].set_yticklabels(order)
    ax[1].set_xlabel("Rank (1 = safest)"); ax[1].set_title("(b) Rank distribution (% of draws)")
    for i in range(len(order)):
        for j in range(11):
            v = d.values.T[i, j]
            if v >= 5:
                ax[1].text(j, i, f"{v:.0f}", ha="center", va="center", color="w" if v < 60 else "k", fontsize=8)
    fig.colorbar(im, ax=ax[1], fraction=0.046, pad=0.02)
    cols = ["Kendall_noncar_mean", "P_baseline_best_noncar_still_best_pct", "P_top3_preserved_pct"]
    labels = ["Mean\nKendall $\\tau$\n(non-car)\n$\\times$100", "P(best\nnon-car route\nunchanged)", "P(three\nsafest routes\npreserved)"]
    mm = m.set_index("Scheme").loc[["common", "independent", "copula"]]
    vals = np.column_stack([100 * mm.Kendall_noncar_mean, mm.P_baseline_best_noncar_still_best_pct, mm.P_top3_preserved_pct])
    x = np.arange(3); w = 0.26
    for k, (sc, c) in enumerate(zip(["common", "independent", "copula"], ["#bbbbbb", "#4c72b0", "#55a868"])):
        ax[2].bar(x + (k - 1) * w, vals[k], w, label={"common": "A: common factor", "independent": "B: independent", "copula": "C: copula (r=0.5)"}[sc], color=c)
    ax[2].set_xticks(x); ax[2].set_xticklabels(labels, fontsize=9); ax[2].set_ylabel("%")
    ax[2].set_title("(c) Rank stability by sampling scheme"); ax[2].legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=1)
    ax[2].set_ylim(0, 105)
    fig.tight_layout(); _save(fig, "fig6_monte_carlo")

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for a, sc, ttl in zip(axs, ["common", "independent", "copula"], ["A: common factor", "B: independent", "C: Gaussian copula (r = 0.5)"]):
        d = rd[rd.Scheme == sc].set_index("Rank")[order]
        im = a.imshow(d.values.T, cmap="viridis", aspect="auto", vmin=0, vmax=100)
        a.set_xticks(range(11)); a.set_xticklabels(range(1, 12)); a.set_yticks(y); a.set_yticklabels(order)
        a.set_xlabel("Rank (1 = safest)"); a.set_title(ttl)
    fig.colorbar(im, ax=axs, fraction=0.02, pad=0.01, label="% of draws")
    _save(fig, "figS_rank_by_scheme")


def fig_sobol():
    d = _t("sobol.csv")
    groups = list(dict.fromkeys(d.Group))
    routes = ["R1", "R2", "R3", "R4", "R5", "R8", "R9", "R10", "R6", "R11"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
    for a, col, ttl in zip(ax, ["S1", "ST"], ["(a) First-order index (group)", "(b) Total-effect index (group)"]):
        M = np.array([[d[(d.Group == g) & (d.Route == r)][col].values[0] for r in routes] for g in groups])
        M = np.clip(M, 0, 1)
        im = a.imshow(M, cmap="magma_r", vmin=0, vmax=0.8, aspect="auto")
        a.set_xticks(range(len(routes))); a.set_xticklabels(routes); a.set_yticks(range(len(groups))); a.set_yticklabels(groups)
        a.set_title(ttl)
        for i in range(len(groups)):
            for j in range(len(routes)):
                a.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8, color="w" if M[i, j] > 0.4 else "k")
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    _save(fig, "fig7_sobol")


def fig_prcc():
    p = _t("mc_prcc.csv")
    routes = ["R8", "R10", "R2", "R1"]
    top = p[p.Route == "R8"].reindex(p[p.Route == "R8"].PRCC.abs().sort_values(ascending=False).index).Key.tolist()[:10]
    top_c = p[(p.Route == "R11")]
    top += [k for k in top_c.reindex(top_c.PRCC.abs().sort_values(ascending=False).index).Key.tolist()[:6] if k not in top]
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    w = 0.2
    p2 = p.assign(Route=p.Route)
    routes = ["R8", "R10", "R1"]
    for k, r in enumerate(routes + ["R2"]):
        v = [p[(p.Route == r) & (p.Key == key)].PRCC.values[0] for key in top]
        ax.barh(np.arange(len(top)) + (k - 1.5) * w, v, w, label=r)
    ax.set_yticks(range(len(top))); ax.set_yticklabels([p[p.Key == k].Input.values[0] for k in top]); ax.invert_yaxis()
    ax.axvline(0, color="k", lw=0.8); ax.set_xlabel("PRCC with route risk (independent sampling)")
    ax.legend(frameon=False, ncol=4, loc="lower right")
    fig.tight_layout(); _save(fig, "figS_prcc")


def fig_structural():
    r = _t("structural_risks.csv").set_index("ID"); m = _t("structural_metrics.csv").set_index("ID")
    base = r.loc["S1a"]
    L = np.log10(r.drop(index=["S1a"]).clip(lower=1e-12) / base.clip(lower=1e-12))
    fig, ax = plt.subplots(1, 2, figsize=(15, 8.2), gridspec_kw=dict(width_ratios=[3.0, 1.2], wspace=0.08))
    im = ax[0].imshow(L.values, cmap="RdBu_r", norm=TwoSlopeNorm(vcenter=0, vmin=-1.5, vmax=1.5), aspect="auto")
    ax[0].set_xticks(range(11)); ax[0].set_xticklabels(C.ROUTE_ORDER)
    ids = L.index.tolist()
    ax[0].set_yticks(range(len(ids))); ax[0].set_yticklabels([f"{i}: {m.loc[i, 'Description'][:78]}" for i in ids], fontsize=8.5)
    ax[0].set_title("(a) Change of route risk, log$_{10}$(variant / baseline)")
    fig.colorbar(im, ax=ax[0], fraction=0.03, pad=0.07, location="bottom", shrink=0.5)
    mm = m.loc[ids]
    ax[1].barh(range(len(ids)), mm.Kendall_noncar, color=["#55a868" if b == "R8" else "#c44e52" for b in mm.Best_noncar])
    ax[1].set_yticks(range(len(ids))); ax[1].set_yticklabels([]); ax[1].set_xlim(0.7, 1.02)
    ax[1].invert_yaxis()
    ax[1].set_title("(b) Kendall $\\tau$ (non-car routes)\ngreen: best non-car route unchanged")
    _save(fig, "fig8_structural")


def fig_ablation():
    r = _t("ablation_risks.csv").set_index("ID"); m = _t("ablation_metrics.csv").set_index("ID")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(width_ratios=[1.6, 1]))
    L = np.log10(r.clip(lower=1e-12) / r.loc["A0"].clip(lower=1e-12)).drop(index="A0")
    im = ax[0].imshow(L.values, cmap="RdBu_r", norm=TwoSlopeNorm(vcenter=0, vmin=-2, vmax=2), aspect="auto")
    ax[0].set_xticks(range(11)); ax[0].set_xticklabels(C.ROUTE_ORDER)
    ids = L.index.tolist(); ax[0].set_yticks(range(len(ids)))
    ax[0].set_yticklabels([f"{i}: {m.loc[i, 'Description'][:46]}" for i in ids], fontsize=9)
    ax[0].set_title("(a) log$_{10}$(variant risk / full-model risk)"); fig.colorbar(im, ax=ax[0], fraction=0.03, pad=0.01)
    mm = m.loc[ids]; x = np.arange(len(ids)); w = 0.38
    ax[1].bar(x - w / 2, mm.Kendall_tau, w, label="all routes", color="#4c72b0")
    ax[1].bar(x + w / 2, mm.Kendall_noncar, w, label="non-car routes", color="#55a868")
    ax[1].set_xticks(x); ax[1].set_xticklabels(ids); ax[1].set_ylabel("Kendall $\\tau$ with full model")
    ax[1].set_title("(b) Ranking agreement"); ax[1].legend(frameon=False)
    ax[1].axhline(0, color="k", lw=0.8)
    fig.tight_layout(); _save(fig, "fig9_ablation")


def make_all():
    for f in (fig_route_risk, fig_scenarios, fig_approximation, fig_pareto, fig_oat, fig_mc, fig_sobol,
              fig_prcc, fig_structural, fig_ablation):
        f()
