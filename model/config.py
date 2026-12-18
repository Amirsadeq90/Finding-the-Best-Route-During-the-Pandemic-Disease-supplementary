"""
config.py -- all baseline parameters, route definitions and units in one place.

Every number used anywhere in the analyses is defined here (or in
sampling.py for the uncertainty ranges), so the manuscript tables can be
generated from a single source of truth.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
OUT_DIR = os.path.join(HERE, "output")

# ----------------------------------------------------------------------
# Epidemiological inputs
# ----------------------------------------------------------------------
RHO_BASE = 679525 / 88455488          # = 0.007682 (active cases / population)

# ----------------------------------------------------------------------
# Enclosed environments (Table "env_params" of the manuscript)
# ----------------------------------------------------------------------
TRANSIT = ("subway", "brt", "bus")
ENCLOSED = TRANSIT + ("car",)

ENV = {
    #            L      W     H     V(m3)    nominal capacity (M+1)
    "subway": dict(L=19.52, W=2.6, H=2.5, V=126.88, cap=229, aer=11.25, ir=0.780),
    "brt":    dict(L=18.0,  W=2.6, H=2.5, V=117.0,  cap=150, aer=8.5,   ir=0.780),
    "bus":    dict(L=12.0,  W=2.6, H=2.5, V=78.0,   cap=70,  aer=8.5,   ir=0.780),
    "car":    dict(L=1.78,  W=1.44, H=0.93, V=2.384, cap=4,  aer=0.816, ir=0.300),
}
K_DEP = 0.24          # particle deposition rate (1/h)
LAMBDA_V = 0.63       # viral inactivation rate (1/h)
ER_Q = 0.37           # quanta emission rate (quanta/h), resting, oral breathing
TAU_NOM_MIN = 15.0    # nominal co-presence time of a co-traveller (min)
STOP_MIN = 3.0        # average inter-station time (min)
TRANSFER_MIN = 5.0    # interchange exposure (min)

# Occupancy: fraction of nominal capacity actually present.
# phi = 1 is the crush load of the nominal capacity (229 = one metro car at
# peak crowding); phi = 0.6 is the reference peak-hour load (mode of the
# triangular distribution used in the Monte-Carlo analysis).
PHI_BASE = 0.60
PHI_SCENARIOS = (0.25, 0.50, 0.75, 1.00)

# ----------------------------------------------------------------------
# Car / taxi scenarios (co-travellers of the traveller)
#   C1 solo private car: nobody else in the cabin
#   C2 private car with household members (k members, prevalence ratio f_hh)
#   C3 taxi / ride-hailing: driver + Bin(3, p_occ) other passengers  [BASELINE]
#   C4 fully occupied car (3 co-travellers) -- the earlier version's assumption
# ----------------------------------------------------------------------
CAR_SCENARIOS = ("C1", "C2", "C3", "C4")
CAR_BASE = "C3"
P_OCC_BASE = 1.0 / 3.0   # probability that each of the 3 other seats is taken (C3)
F_HH_BASE = 1.0          # household prevalence multiplier relative to rho (C2)
K_HH_BASE = 1            # number of household co-travellers (C2)

# ----------------------------------------------------------------------
# Walking / encounter model
# ----------------------------------------------------------------------
WALK = dict(v=1.4, kappa=1.12, d_c=1.5, b_min=0.0, eta=0.001, hid63=700.0,
            mu_cv=5.6, sigma_cv=1.2, dens=0.18)
ETA_SCENARIOS = (0.0, 0.001, 0.01)
DENS_SCENARIOS = (0.18, 0.27, 0.45)       # ped/m2, HCM LOS thresholds

# ----------------------------------------------------------------------
# Tehran routes (Neshan / Balad, evening peak 18:00).  Segments:
#   ("walk", metres) | ("walkmin", minutes) | ("transit", mode, n_stops)
#   ("car", minutes) | ("transfer",)
# ----------------------------------------------------------------------
ROUTES = {
    "R1":  [("walk", 8200)],
    "R2":  [("walk", 126), ("transit", "bus", 18), ("walk", 1080)],
    "R3":  [("walk", 461), ("transit", "bus", 17), ("walk", 1490)],
    "R4":  [("walk", 190), ("transit", "brt", 2), ("walk", 618),
            ("transit", "subway", 6), ("walk", 1020)],
    "R5":  [("walk", 190), ("transit", "bus", 2), ("walk", 105),
            ("transit", "brt", 9), ("walk", 1090)],
    "R6":  [("car", 28)],
    "R7":  [("walk", 8400)],
    "R8":  [("walk", 100), ("transit", "bus", 18), ("walk", 1000)],
    "R9":  [("walkmin", 7), ("car", 8), ("walkmin", 4), ("car", 7), ("walkmin", 4)],
    "R10": [("walk", 1100), ("transit", "subway", 3), ("transfer",),
            ("transit", "subway", 3), ("walk", 1300)],
    "R11": [("car", 27)],
}
ROUTE_META = {
    "R1":  dict(source="Neshan", km=8.2, minutes=96,  label="Walk only"),
    "R2":  dict(source="Neshan", km=7.5, minutes=58,  label="Walk+Bus+Walk"),
    "R3":  dict(source="Neshan", km=7.8, minutes=62,  label="Walk+Bus+Walk"),
    "R4":  dict(source="Neshan", km=6.8, minutes=52,  label="Walk+BRT+Walk+Subway+Walk"),
    "R5":  dict(source="Neshan", km=7.1, minutes=55,  label="Walk+Bus+Walk+BRT+Walk"),
    "R6":  dict(source="Neshan", km=7.3, minutes=28,  label="Car only"),
    "R7":  dict(source="Balad",  km=8.4, minutes=105, label="Walk only"),
    "R8":  dict(source="Balad",  km=7.6, minutes=59,  label="Walk+Bus+Walk"),
    "R9":  dict(source="Balad",  km=7.4, minutes=32,  label="Walk+Car+Walk+Car+Walk"),
    "R10": dict(source="Balad",  km=6.9, minutes=48,  label="Walk+Subway+Transfer+Subway+Walk"),
    "R11": dict(source="Balad",  km=7.2, minutes=27,  label="Car only"),
}
ROUTE_ORDER = list(ROUTES.keys())
