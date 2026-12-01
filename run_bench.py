#!/usr/bin/env python3
"""Runs the test bench: every system x configuration x replica, and writes results.csv.gz (one line per analysis).

Configurations (noise levels of design.LEVELS and design.SIGMA_Q; T = 282, 300, 318 K unless stated)
  isosteric route (three isotherms; the heat is the isosteric heat of the noisy isotherms)
    realistic, good, ideal    : full design
    cut0.90, cut0.75, cut0.60 : realistic noise, dilute end truncated at the loading where the exact slope is m_cut
    narrowT                   : realistic noise, T = 291, 300, 309 K (+-3 %)
  calorimetric route (one isotherm, at 300 K, and the heat of each dose)
    cal-realistic, cal-good, cal-ideal, cal-cut0.90, cal-cut0.75, cal-cut0.60
  both                        : realistic noise, three isotherms and the calorimetric heats at 300 K; analysed by the two
                                routes, to measure how well they agree (dtau, dQ)
Seeds are fixed: replica r of system i in configuration c uses numpy.random.default_rng([SEED, c, i, r]).
Usage: python3 run_bench.py [replicas]      (default 500; about 8 minutes on two cores)
"""
import sys, gzip, csv, time
import numpy as np
from multiprocessing import Pool
from systems import bench_systems, extra_systems
from design import exact_design, exact_doses, noisy, noisy_cal, LEVELS, SIGMA_Q, TEMPS
from protocol import analyse

SEED = 20261121
NARROW = (291.0, 300.0, 309.0)
CONFIGS = [("realistic", "iso", "realistic", None, TEMPS), ("good", "iso", "good", None, TEMPS), ("ideal", "iso", "ideal", None, TEMPS),
           ("cut0.90", "iso", "realistic", 0.90, TEMPS), ("cut0.75", "iso", "realistic", 0.75, TEMPS), ("cut0.60", "iso", "realistic", 0.60, TEMPS),
           ("narrowT", "iso", "realistic", None, NARROW),
           ("cal-realistic", "cal", "realistic", None, TEMPS), ("cal-good", "cal", "good", None, TEMPS), ("cal-ideal", "cal", "ideal", None, TEMPS),
           ("cal-cut0.90", "cal", "realistic", 0.90, TEMPS), ("cal-cut0.75", "cal", "realistic", 0.75, TEMPS), ("cal-cut0.60", "cal", "realistic", 0.60, TEMPS),
           ("both", "both", "realistic", None, TEMPS)]
NUM = ["npts", "m_max", "a_lo", "a_hi", "spread", "sQ", "tau", "tau_slopes", "tau_id", "Lam", "Lam_lo", "Lam_hi", "tau_n", "xi", "xi_lo", "xi_hi",
       "Eiso", "E_lo", "E_hi", "k", "henry_gap", "dQdn"]
FIELDS = ["config", "system", "replica", "verdict"] + NUM + ["dQ"]

def job(args):
    ci, si, nrep = args; name, route, level, m_cut, temps = CONFIGS[ci]; s = (bench_systems() + extra_systems())[si]
    sn, sP, npts = LEVELS[level]; T0 = sorted(temps)[1]; rows = []
    if m_cut is not None:                    # truncation is defined only if the full design goes beyond m_cut at its dilute end
        lnP, th = exact_design(s, npts, temps=temps)[T0]
        if s.slope(lnP[0], T0)[0] < m_cut + 0.02: return rows
    ex = exact_design(s, npts, temps=temps, m_cut=m_cut)
    doses = exact_doses(s, ex, T0) if route != "iso" else None
    for r in range(nrep):
        rng = np.random.default_rng([SEED, ci, si, r]); dQ = np.nan
        if route == "iso":
            o = analyse(noisy(ex, sn, sP, rng), rng=rng)
        else:
            data, heat = noisy_cal(ex, doses, T0, sn, sP, SIGMA_Q[level], rng, all_temps=(route == "both"))
            o = analyse(data, rng=rng, heat=heat)
            if route == "both":              # the same replica by the isosteric route: difference of the two heats in the window
                oi = analyse(data, rng=rng); p, q = o["points"], oi["points"]; f = np.isfinite(q["Q"])
                if f.sum() >= 2 and p["ok"].any():
                    j = np.argsort(q["n"][f]); qi = np.interp(np.log(p["n"][p["ok"]]), np.log(q["n"][f][j]), q["Q"][f][j], left=np.nan, right=np.nan)
                    dQ = float(np.nanmedian(p["Q"][p["ok"]] - qi)) if np.isfinite(qi).any() else np.nan
        rows.append([name, s.key, r, o["verdict"]] + [float(o[f]) for f in NUM] + [dQ])
    return rows

if __name__ == "__main__":
    nrep = int(sys.argv[1]) if len(sys.argv) > 1 else 500; t = time.time()
    nsys = len(bench_systems() + extra_systems())
    with Pool() as pool: out = pool.map(job, [(ci, si, nrep) for ci in range(len(CONFIGS)) for si in range(nsys)], chunksize=1)
    with gzip.open("results.csv.gz", "wt", newline="") as f:
        w = csv.writer(f); w.writerow(FIELDS)
        for rows in out:
            for row in rows: w.writerow([f"{v:.5g}" if isinstance(v, float) else v for v in row])
    print(f"{sum(len(r) for r in out)} analyses in {time.time() - t:.0f} s -> results.csv.gz")
