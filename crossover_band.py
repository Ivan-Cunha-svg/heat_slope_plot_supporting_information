#!/usr/bin/env python3
"""Scale ratio through the crossover to Henry's law: the statistic of the protocol, tau_n = a_cal/<a_rec> with a_cal the slope
of the heat against ln n, evaluated on the exact isotherms (no noise) of the thirteen systems of the bench whose heat-slope
plot descends (W1-W4, G2-G5, X1-X5), restricted to a window of a_rec/RT and to n <= 0.3 N_s.

band(T, a_lo, a_hi) returns {key: tau_n} for the systems that have the window. Run as a script it prints the bands of a few
windows -> crossover_band_output.txt. A measured tau_n inside the band of its own window is what a tail of independent
sites gives there; it does not need any further explanation."""
import numpy as np
from systems import bench_systems, extra_systems, R
KEYS = ("W1", "W2", "W3", "W4", "G2", "G3", "G4", "G5", "X1", "X2", "X3", "X4", "X5")
_SYS = [s for s in bench_systems() + extra_systems() if s.key in KEYS]
_CACHE = {}
def profile(s, T):
    if (s.key, T) not in _CACHE:
        th = np.logspace(-7, np.log10(0.3), 300); lp = np.array([s.lnP_at(t, T) for t in th])
        _CACHE[(s.key, T)] = (th, R*T/s.slope(lp, T), s.heat(lp, T))
    return _CACHE[(s.key, T)]
def band(T, a_lo, a_hi, npts=4):
    out = {}
    for s in _SYS:
        th, a, Q = profile(s, T); w = (a/(R*T) >= a_lo) & (a/(R*T) <= a_hi)
        if w.sum() >= npts: out[s.key] = float(-np.polyfit(np.log(th[w]), Q[w], 1)[0]/a[w].mean())
    return out

if __name__ == "__main__":
    lines = []
    for lo, hi in ((1.2, 1.3), (1.2, 1.6), (1.4, 2.0), (1.4, 3.1), (1.7, 2.5), (2.0, 3.0)):
        b = band(300.0, lo, hi); v = np.array(list(b.values()))
        lines.append(f"a_rec/RT {lo}-{hi}: tau_n {v.min():.2f}-{v.max():.2f} over {len(v)} systems: " + ", ".join(f"{k} {x:.2f}" for k, x in b.items()))
    print("\n".join(lines)); open("crossover_band_output.txt", "w").write("\n".join(lines) + "\n")
