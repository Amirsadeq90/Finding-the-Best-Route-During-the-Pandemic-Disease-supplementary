"""
run_all.py -- reproduces every number, table and figure of the revised Results.

    python run_all.py            # full run (about 2 minutes)
    python run_all.py --quick    # reduced Monte-Carlo / Sobol sizes for a smoke test

Outputs:  output/tables/*.csv   output/figures/*.png|pdf   output/latex/*.tex
"""
import os, sys, time
import numpy as np
import pandas as pd

import config as C
import route_model as R
import walking as W
import case_study as CS
import structural as ST
import oat as OAT
import monte_carlo as MC
import sobol as SB
import sampling as S
import validate
import figures
import latex_tables

QUICK = "--quick" in sys.argv
TAB = os.path.join(C.OUT_DIR, "tables")
os.makedirs(TAB, exist_ok=True)


def save(df, name, **kw):
    df.to_csv(os.path.join(TAB, name), index=False, **kw)
    print(f"  wrote {name:38s} ({len(df)} rows)")


t0 = time.time()
print("1. validation checks")
v = validate.checks(); save(v, "validation_checks.csv")
assert v.Passed.all(), "validation failed"

print("2. model parameters / validation of walking module")
p = R.baseline_params()
save(pd.DataFrame([dict(eta=e, Pbar_enc_computed=W.mean_encounter_risk(eta=e), Pbar_enc_manuscript=ref)
                   for e, ref in validate.PUBLISHED_PBAR.items()]), "walking_validation.csv")
env_rows = []
for m in C.ENCLOSED:
    e = C.ENV[m]
    env_rows.append(dict(Environment=m, L_m=e["L"], W_m=e["W"], H_m=e["H"], V_m3=e["V"], Nominal_capacity=e["cap"],
                         IR_m3_h=e["ir"], AER_per_h=e["aer"], k_dep=C.K_DEP, lambda_v=C.LAMBDA_V, ER_q=C.ER_Q,
                         tau_nom_min=(C.TAU_NOM_MIN if m != "car" else np.nan)))
save(pd.DataFrame(env_rows), "model_parameters_enclosed.csv")
save(pd.DataFrame(S.uncertainty_table()), "uncertainty_inputs.csv")

print("3. case study")
save(CS.baseline_table(), "route_baseline.csv")
save(CS.segment_detail(), "segment_detail.csv")
save(CS.mode_summary(), "mode_summary.csv")
save(CS.occupancy_scenarios(), "occupancy_scenarios.csv")
save(CS.car_scenarios(), "car_scenarios.csv")
save(ST.car_saturation_bound(), "car_saturation_bound.csv")
save(CS.transfer_detail(), "transfer_detail.csv")
save(CS.walking_scenarios(), "walking_scenarios.csv")
save(CS.approximation_check(), "approximation_check.csv")
save(CS.approximation_grid(), "approximation_grid.csv")
wl, wm = CS.walking_limit_table(); save(wl, "walking_limit.csv"); save(wm, "walking_per_route.csv")
save(CS.pareto(), "pareto.csv")
save(ST.emission_sweep(), "emission_sweep.csv")

print("4. one-at-a-time sensitivity")
oat_full, oat_types = OAT.run_oat()
save(oat_full, "oat_full.csv"); save(oat_types, "oat_types.csv")

print("5. structural sensitivity and ablation")
m, r = ST.structural_analysis(); save(m, "structural_metrics.csv"); save(r, "structural_risks.csv")
m, r = ST.ablation_analysis(); save(m, "ablation_metrics.csv"); save(r, "ablation_risks.csv")

print("6. Monte Carlo (3 dependence schemes)")
n_mc = 500 if QUICK else MC.N_DRAWS
res = MC.run_all(n=n_mc)
save(res["summary"], "mc_summary.csv"); save(res["metrics"], "mc_metrics.csv"); save(res["pairs"], "mc_pairs.csv")
save(res["rank"], "mc_rank_distribution.csv"); save(res["prcc"], "mc_prcc.csv"); save(res["convergence"], "mc_convergence.csv")
V_, Y_ = res["draws"]["independent"]
dd = pd.DataFrame(V_, columns=S.KEYS)
for j, k in enumerate(C.ROUTE_ORDER):
    dd[f"risk_{k}"] = Y_[:, j]
dd.to_csv(os.path.join(TAB, "mc_draws_independent.csv.gz"), index=False, compression="gzip")

print("7. grouped Sobol indices")
sob, sv = SB.run_sobol(n=512 if QUICK else SB.N_BASE, n_boot=30 if QUICK else 200)
save(sob, "sobol.csv"); save(sv, "sobol_variance.csv")

print("8. figures and LaTeX tables")
figures.make_all()
latex_tables.make_all()
print(f"done in {time.time() - t0:.0f} s")
