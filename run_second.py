#!/usr/bin/env python3
"""Threshold of the position index: calibration on the systems of the bench and test on the second set (systems2.py).

Two sets, same design and noise as the bench (design.py), both routes, realistic (300 replicas) and good (200) levels:
  cal   the twelve systems of the bench with a continuous tail and a descending or horizontal plot (W1-W4, G1-G3, X1-X5),
        simulated again with other seeds; the threshold LAM_END of protocol.py was chosen on this set (summarize_second.py)
  test  the sixteen systems of systems2.py, to which the protocol is applied unchanged
Seeds: replica r of system i (cal systems first, then test) uses numpy.random.default_rng([SEED2, i, r]); the isosteric data
are generated first, then analysed, then the calorimetric data of the same replica.
Usage: python3 run_second.py   -> second_results.csv.gz   (about 3 minutes on two cores)
"""
import gzip, csv, time
import numpy as np
from multiprocessing import Pool
from systems import bench_systems, extra_systems
from systems2 import second_systems
from design import exact_design, noisy, noisy_cal, exact_doses, LEVELS, SIGMA_Q
from protocol import analyse

SEED2 = 20261122
CAL = {"W1": ("edge", 1), "W2": ("edge", 2), "W3": ("edge", 3), "W4": ("edge", 2.5), "G1": ("exponential", 1), "G2": ("stretched", 1.5),
       "G3": ("stretched", 2), "X4": ("stretched", 3), "X5": ("stretched", 4), "X1": ("gaussian", None), "X2": ("gaussian", None), "X3": ("gaussian", None)}
def all_systems():
    L = [("cal", s, *CAL[s.key]) for s in bench_systems() + extra_systems() if s.key in CAL]
    return L + [("test", s, kind, par) for s, kind, par in second_systems()]
NUM = ["npts", "a_lo", "a_hi", "tau", "Lam", "Lam_lo", "Lam_hi", "tau_n", "xi", "xi_lo", "xi_hi", "Eiso", "k", "henry_gap"]
FIELDS = ["level", "set", "system", "kind", "par", "route", "replica", "verdict"] + NUM
REPS = {"realistic": 300, "good": 200}

def job(args):
    i, level = args; st, s, kind, par = all_systems()[i]; sn, sP, npts = LEVELS[level]; T0 = 300.0
    ex = exact_design(s, npts); doses = exact_doses(s, ex, T0); rows = []
    for r in range(REPS[level]):
        rng = np.random.default_rng([SEED2, i, r])
        o = analyse(noisy(ex, sn, sP, rng), rng=rng)
        rows.append([level, st, s.key, kind, par, "iso", r, o["verdict"]] + [float(o[f]) for f in NUM])
        data, heat = noisy_cal(ex, doses, T0, sn, sP, SIGMA_Q[level], rng, all_temps=True)
        o = analyse(data, rng=rng, heat=heat)
        rows.append([level, st, s.key, kind, par, "cal", r, o["verdict"]] + [float(o[f]) for f in NUM])
    return rows

if __name__ == "__main__":
    t = time.time(); n = len(all_systems())
    with Pool() as pool: out = pool.map(job, [(i, lev) for lev in REPS for i in range(n)], chunksize=1)
    with gzip.open("second_results.csv.gz", "wt", newline="") as f:
        w = csv.writer(f); w.writerow(FIELDS)
        for rows in out:
            for row in rows: w.writerow([f"{v:.5g}" if isinstance(v, float) else v for v in row])
    print(f"{sum(len(r) for r in out)} analyses in {time.time() - t:.0f} s -> second_results.csv.gz")
