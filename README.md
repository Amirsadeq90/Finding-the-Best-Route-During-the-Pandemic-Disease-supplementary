# LIPP v2 -- Tehran case study, sensitivity, structural and ablation analyses

Rewrite of the code base for the revised manuscript (AIRC well-mixed vehicle model, cohort/turnover
formulation, encounter-based pedestrian model, occupancy and car scenarios).
The previous model (inverse-square distance model, calculator-fitted coefficients) is NOT used anywhere.

## Run
    pip install -r requirements.txt
    cd model
    python run_all.py            # ~75 s; writes output/tables, output/figures, output/latex
    python run_all.py --quick    # smoke test (small Monte-Carlo)
    python validate.py           # 16 independent consistency checks (also run by run_all.py)

## Modules (model/)
| file | content |
|---|---|
| config.py | baseline parameters, 11 routes, scenarios (all numbers in one place) |
| walking.py | encounter-based pedestrian model; reproduces the manuscript's P_enc (6.26e-4, 6.47e-4, 8.30e-4) |
| indoor.py | AIRC hazard h(T), cohort / exact / mean-count forms, two-zone model, close-proximity exposure |
| route_model.py | segment and route risks; `opts` switches every structural variant |
| case_study.py | baseline, mode comparison, occupancy / car scenarios, transfer, approximation checks, walking caps, Pareto |
| oat.py | one-at-a-time sensitivity (single inputs and parameter types) |
| sampling.py | 33 uncertain inputs, marginals, dependence schemes A (common), B (independent), C (Gaussian copula) |
| monte_carlo.py | global uncertainty analysis, rank metrics, pairwise probabilities, PRCC, seed repeatability |
| sobol.py | grouped Sobol' indices (8 groups) with bootstrap CIs |
| structural.py | structural alternatives S1-S7, ablations A1-A6, saturation bound, emission sweep |
| figures.py / latex_tables.py | figures (PNG+PDF, 300 dpi) and booktabs tables |
| data/ | digitised V_a,pre(r) and V_l(r) curves (Cortellessa et al. 2021, Fig. 10) |

## Conventions
* Risks in CSV files named `*_pct` are percentages; `mc_draws_independent.csv.gz` stores fractions.
* Occupancy phi = fraction of nominal capacity (phi = 1: crush load, 229 persons in one metro car).
* Baseline reference: phi = 0.6, taxi scenario C3 (driver + Bin(3,1/3) passengers), rho = 0.007682,
  eta = 0.001, pedestrian density 0.27 ped/m2, continuous-speech encounter profile (speak = 1).
* K = M T / tau is used as a real number (no rounding), so that the Monte-Carlo output is smooth;
  rounding changes the transit risks by < 0.5 %.
* Assumptions that are NOT from the literature are marked "assumption" in output/tables/uncertainty_inputs.csv
  (occupancy distribution, taxi seat occupancy, car AER bounds, emission-rate range, near-field parameters).
