"""
lipp_model_v2.py -- LIPP segment/route risk with
  (i) corrected mean interpersonal distance (natural log, pedestrian length 31.0 m),
  (ii) exact segment risk of Proposition 1 (mixture over the number of infectious co-travelers),
  (iii) M = occupancy - 1 and an explicit co-presence time tau (cohort formula).
Convention: k = a*E + b with the paper's signs (a>0, b<0 for walking/transit; car: a=0, b>0).
"""
import math

def av_dist(w, h):
    """Mean distance between two uniform points in a w x h rectangle (natural log!)."""
    d = math.hypot(w, h)
    return (1/15)*(w**3/h**2 + h**3/w**2 + d*(3 - w**2/h**2 - h**2/w**2)
                   + 2.5*(h**2/w*math.log((w+d)/h) + w**2/h*math.log((h+d)/w)))

# a, b (full precision from the notebook), geometry (width, length) [m], capacity
ENV = {
 'pedestrian': dict(a=0.00143853, b=-0.71455401, w=4.0,  L=31.0,  cap=40,  E=1740.0),
 'subway':     dict(a=0.00180107, b=-0.82402941, w=2.6,  L=19.52, cap=180, E=780.0),
 'brt':        dict(a=0.00149112, b=-0.38875338, w=2.55, L=17.9,  cap=150, E=780.0),
 'bus':        dict(a=0.00220276, b=-0.56565911, w=2.55, L=12.0,  cap=80,  E=780.0),
 'car':        dict(a=0.0,        b=2.729480,    w=1.2,  L=1.5,   cap=4,   E=780.0),
}
for e in ENV.values():
    e['r'] = av_dist(e['w'], e['L'])
    e['k'] = e['a']*e['E'] + e['b']
    e['h'] = e['k']/e['r']**2            # hazard per infectious co-traveler [1/hr]

RHO = 0.007682
# mean co-presence time tau [hr] (assumption; None -> all co-travelers stay for the whole segment)
TAU = {'pedestrian': 1/60, 'subway': 0.25, 'brt': 0.25, 'bus': 0.25, 'car': None}

def risk_frozen(mode, T, rho=RHO, cap=None):
    """Previous (mean-count) expression: 1 - exp(-rho*cap*h*T)."""
    e = ENV[mode]; n = rho*(e['cap'] if cap is None else cap)
    return 1 - math.exp(-n*e['h']*T)

def risk_exact(mode, T, rho=RHO, M=None, tau='default', h=None):
    """Exact risk: persistent co-travelers (tau=T) or cohort formula with K = M*T/tau."""
    e = ENV[mode]
    M = e['cap']-1 if M is None else M
    h = e['h'] if h is None else h
    if M <= 0: return 0.0
    if tau == 'default': tau = TAU[mode]
    tau = T if (tau is None or tau > T) else tau
    K = M*T/tau
    return 1 - (1 - rho*(1 - math.exp(-h*tau)))**K

def route_risk(segs, fn):
    s = 1.0
    for mode, T in segs: s *= 1 - fn(mode, T)
    return 1 - s

# --- routes (hours); walking at 5 km/h, 3 min per stop, 5-min transfer ---
w = lambda m: m/5000.0
st = lambda n: n*3/60.0
ROUTES = {
 'R1': [('pedestrian', 1.6)],
 'R2': [('pedestrian', w(126)), ('bus', st(18)), ('pedestrian', w(1080))],
 'R3': [('pedestrian', w(461)), ('bus', st(17)), ('pedestrian', w(1490))],
 'R4': [('pedestrian', w(190)), ('brt', st(2)), ('pedestrian', w(618)), ('subway', st(6)), ('pedestrian', w(1020))],
 'R5': [('pedestrian', w(190)), ('bus', st(2)), ('pedestrian', w(105)), ('brt', st(9)), ('pedestrian', w(1090))],
 'R6': [('car', 28/60)],
 'R7': [('pedestrian', 1.75)],
 'R8': [('pedestrian', w(100)), ('bus', st(18)), ('pedestrian', w(1000))],
 'R9': [('pedestrian', 7/60), ('car', 8/60), ('pedestrian', 4/60), ('car', 7/60), ('pedestrian', 4/60)],
 'R10': [('pedestrian', w(1100)), ('subway', st(3)), ('transfer', 5/60), ('subway', st(3)), ('pedestrian', w(1300))],
 'R11': [('car', 27/60)],
}
# transfer exposure (OPERATIONAL DEFINITION TO BE CONFIRMED): 5 min in a station corridor,
# modelled with pedestrian geometry/capacity and light activity (E = 780 L/hr)
TRANSFER = dict(ENV['pedestrian']); TRANSFER['E'] = 780.0
TRANSFER['k'] = TRANSFER['a']*780.0 + TRANSFER['b']; TRANSFER['h'] = TRANSFER['k']/TRANSFER['r']**2
ENV['transfer'] = TRANSFER; TAU['transfer'] = 1/60

if __name__ == '__main__':
    for m, e in ENV.items():
        print(f"{m:11s} r_mean={e['r']:7.3f} m  k={e['k']:7.4f}  h={e['h']:9.5f}/hr")
    print(f"\n{'route':5s}{'frozen':>9s}{'exact':>9s}   (percent)")
    for r, s in ROUTES.items():
        print(f"{r:5s}{100*route_risk(s, risk_frozen):9.3f}{100*route_risk(s, risk_exact):9.3f}")
    print("\ncar-only R6 / R11 by number of co-travelers M (exact):")
    for M in (0, 1, 2, 3):
        print(M, [round(100*risk_exact('car', T, M=M), 3) for T in (28/60, 27/60)])