"""latex_tables.py -- booktabs tables for the manuscript, generated from output/tables/*.csv."""
import os
import numpy as np
import pandas as pd
import config as C

TAB = os.path.join(C.OUT_DIR, "tables")
LAT = os.path.join(C.OUT_DIR, "latex")


def _esc(s):
    return str(s).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&").replace("#", "\\#")


def _fmt(x, nd=3):
    if isinstance(x, (bool, np.bool_)): return "yes" if x else "no"
    if isinstance(x, (int, np.integer)): return str(x)
    if isinstance(x, (float, np.floating)):
        if np.isnan(x): return "--"
        if np.isinf(x): return "$\\infty$"
        if x != 0 and (abs(x) < 10 ** (-nd) or abs(x) >= 1e5): return f"{x:.2e}".replace("e-0", "e-").replace("e+0", "e+")
        return f"{x:.{nd}f}"
    return _esc(x)


def table(df, caption, label, colfmt=None, nd=3, fn=None, small=True, header=None):
    cols = list(df.columns)
    colfmt = colfmt or "l" + "r" * (len(cols) - 1)
    hdr = header or [_esc(c) for c in cols]
    lines = ["\\begin{table}[htbp]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}"]
    if small: lines.append("\\small")
    lines += [f"\\begin{{tabular}}{{{colfmt}}}", "\\toprule", " & ".join(hdr) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(_fmt(r[c], nd) for c in cols) + " \\\\")
    lines += ["\\botrule", "\\end{tabular}"]
    if fn: lines.append(f"\\\\[2pt]\\footnotesize {fn}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def make_all():
    os.makedirs(LAT, exist_ok=True)
    rd = lambda n: pd.read_csv(os.path.join(TAB, n))
    out = {}
    b = rd("route_baseline.csv")
    d = b[["Route", "Source", "Modes", "Walking_m", "Duration_min", "Walk_pct", "Transfer_pct", "Transit_pct", "Car_pct", "Risk_pct", "Rank"]].copy()
    out["table_route_baseline"] = table(
        d, "Baseline infection probability (\\%) of the 11 Tehran routes ($\\rho=0.7682\\%$, $\\varphi=0.6$, taxi scenario C3) "
           "and its decomposition by exposure type.", "tab:route_baseline", "lllrrrrrrrr", 4,
        header=["Route", "Source", "Modes", "Walk (m)", "Time (min)", "Walk", "Transfer", "Transit", "Car", "Total", "Rank"])
    m = rd("mode_summary.csv")
    m = m[["Environment", "Volume_per_person_m3", "Expected_cotravellers_M", "Expected_infectious_rho_M",
           "hT_per_infector", "Risk_pct (10 min enclosed | 1 km walk)"]]
    out["table_mode_summary"] = table(
        m, "Why modes differ: exposure drivers per environment at baseline (enclosed: 10 min; walking: 1 km). "
           "$M$ is the expected number of co-travellers (encounters for walking); for walking, $hT$ is replaced by the mean risk per encounter.",
        "tab:mode_summary", "lrrrrr", 4,
        header=["Environment", "Volume/person (m$^3$)", "Co-travellers $M$", "$\\rho M$", "$hT$ per infector", "Risk (\\%)"])
    cs = rd("car_scenarios.csv")[["Scenario", "Description", "R6", "R9", "R11"]]
    out["table_car_scenarios"] = table(cs, "Infection probability (\\%) of routes with car legs under alternative co-traveller assumptions.",
                                       "tab:car_scenarios", "llrrr", 4)
    oc = rd("occupancy_scenarios.csv")
    out["table_occupancy"] = table(oc, "Route infection probability (\\%) for fixed occupancy fractions $\\varphi$ of the nominal capacity of subway, BRT and bus.",
                                   "tab:occupancy", "l" + "r" * 11, 4, small=True)
    ui = rd("uncertainty_inputs.csv")[["Parameter", "Unit", "Baseline", "Distribution", "Source"]]
    out["table_uncertainty_inputs"] = table(ui, "Uncertain inputs of the Monte-Carlo, OAT and Sobol analyses.", "tab:uncertainty_inputs", "llrp{5.2cm}p{3.5cm}", 4)
    mm = rd("mc_metrics.csv")
    mm = mm.assign(Scheme=mm.Scheme.map({"common": "A: common factor", "independent": "B: independent", "copula": "C: copula ($r=0.5$)"}))
    mm = mm[["Scheme", "Kendall_all_mean", "Kendall_noncar_mean", "Kendall_noncar_P05", "P_top3_preserved_pct",
             "P_baseline_best_noncar_still_best_pct", "P_car_only_safest_pct"]]
    out["table_mc_metrics"] = table(mm, "Rank stability under three dependence schemes (5\\,000 draws each).", "tab:mc_metrics", "lrrrrrr", 3,
                                    header=["Scheme", "$\\bar\\tau$ (all)", "$\\bar\\tau$ (non-car)", "$\\tau_{5\\%}$ (non-car)", "P(top-3 kept) \\%", "P(R8 best non-car) \\%", "P(car-only safest) \\%"])
    sm = rd("structural_metrics.csv")[["ID", "Description", "Best_route", "Best_noncar", "Kendall_tau", "Kendall_noncar", "BestNonCar_over_BestCarOnly"]]
    out["table_structural"] = table(sm, "Structural sensitivity: safest route, rank agreement with the baseline and ratio of the safest non-car route to the safest car-only route.",
                                    "tab:structural", "llllrrr", 3,
                                    header=["ID", "Alternative assumption", "Safest", "Safest non-car", "$\\tau$ (all)", "$\\tau$ (non-car)", "Ratio"])
    am = rd("ablation_metrics.csv")[["ID", "Description", "Best_route", "Best_noncar", "Kendall_tau", "Kendall_noncar", "Max_abs_rel_change_pct"]]
    out["table_ablation"] = table(am, "Ablation study.", "tab:ablation", "llllrrr", 3,
                                  header=["ID", "Simplification", "Safest", "Safest non-car", "$\\tau$ (all)", "$\\tau$ (non-car)", "Max $|\\Delta|$ (\\%)"])
    for k, v in out.items():
        open(os.path.join(LAT, k + ".tex"), "w").write(v + "\n")
        print(f"  wrote latex/{k}.tex")
