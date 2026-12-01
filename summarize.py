#!/usr/bin/env python3
"""Summarizes results.csv.gz into bench_summary.txt (the numbers quoted in the validation section of the paper)."""
import gzip, csv, collections
import numpy as np
from systems import bench_systems, extra_systems

GUMBEL = ("exponential", "stretched", "growing scale")
def group(v):
    if v in GUMBEL: return "Gumbel tail"
    if v.startswith("undecided") or v.startswith("xi < 0"): return "not decidable"
    return v
ORDER = ["end point", "homogeneous", "Gumbel tail", "power law", "scales inconsistent", "not decidable", "lateral", "Henry", "abstain"]
ISO = ("realistic", "good", "ideal", "cut0.90", "cut0.75", "cut0.60", "narrowT")
CAL = ("cal-realistic", "cal-good", "cal-ideal", "cal-cut0.90", "cal-cut0.75", "cal-cut0.60")

rows = list(csv.DictReader(gzip.open("results.csv.gz", "rt")))
data = collections.defaultdict(list)
for r in rows: data[(r["config"], r["system"])].append(r)
systems = bench_systems() + extra_systems(); out = []
def say(x=""): print(x); out.append(x)
def f(r, k): return float(r[k])
def q(v, p): return np.percentile(v, p) if len(v) else np.nan

for cfg in ISO + CAL + ("both",):
    say(f"=== configuration: {cfg} ===")
    say(f"{'system':32s} {'N':>4s} {'pts':>4s} {'a/RT':>10s} {'tau':>5s} {'Lam':>5s} {'tau_n':>5s} | verdicts (%) | end-point replicas: E_iso median [quartiles] (true), bias; k median [quartiles] (true); 95% interval covers the truth (%)")
    for s in systems:
        L = data.get((cfg, s.key))
        if not L: continue
        N = len(L); c = collections.Counter(group(r["verdict"]) for r in L)
        ver = ", ".join(f"{v} {100*c[v]/N:.0f}" for v in ORDER if c[v])
        tau = np.array([f(r, "tau") for r in L]); tau = tau[np.isfinite(tau)]
        tn = np.array([f(r, "tau_n") for r in L]); tn = tn[np.isfinite(tn)]
        lam = np.array([f(r, "Lam") for r in L]); lam = lam[np.isfinite(lam)]
        alo = np.nanmedian([f(r, "a_lo") for r in L]); ahi = np.nanmedian([f(r, "a_hi") for r in L])
        ep = [r for r in L if r["verdict"] == "end point"]; txt = ""
        if ep:
            E = np.array([f(r, "Eiso") for r in ep]); k = np.array([f(r, "k") for r in ep]); tr = s.truth
            txt = f"E_iso {np.median(E):.1f} [{q(E,25):.1f}, {q(E,75):.1f}]"
            if tr["Emax"] is not None:
                cov = np.mean([(f(r, "E_lo") <= tr["Emax"] <= f(r, "E_hi")) for r in ep])
                txt += f" ({tr['Emax']:g}), bias {np.median(E)-tr['Emax']:+.1f}"
            txt += f"; k {np.median(k):.2f} [{q(k,25):.2f}, {q(k,75):.2f}]"
            if tr.get("k") is not None: txt += f" ({tr['k']:g})"
            if tr["Emax"] is not None: txt += f"; coverage {100*cov:.0f}"
            gap = np.array([f(r, "henry_gap") for r in ep]); gap = gap[np.isfinite(gap)]
            if len(gap): txt += f"; Henry gap median {np.median(gap):+.2f} (available in {100*len(gap)/len(ep):.0f}%)"
        hom = [r for r in L if r["verdict"] == "homogeneous"]
        if hom: txt += f" | homogeneous replicas: Q {np.median([f(r,'Eiso') for r in hom]):.1f}"
        gt = [r for r in L if r["verdict"] in ("stretched", "exponential", "growing scale", "power law")]
        if gt and not ep: txt += f" | xi median {np.median([f(r,'xi') for r in gt]):+.2f}"
        say(f"{s.key+' '+s.label:32s} {N:4d} {np.median([int(r['npts']) for r in L]):4.0f} {alo:4.2f}-{ahi:4.2f} {np.median(tau) if len(tau) else float('nan'):5.2f} {np.median(lam) if len(lam) else float('nan'):5.2f} {np.median(tn) if len(tn) else float('nan'):5.2f} | {ver} | {txt}")
    say()

for cfg in ("realistic", "cal-realistic"):
  say(f"=== detailed verdicts, {cfg} ===")
  for s in systems:
    L = data[(cfg, s.key)]; c = collections.Counter(r["verdict"] for r in L)
    say(f"{s.key}: " + ", ".join(f"{k} {v}" for k, v in c.most_common()) + f"; median sigma_Q {np.nanmedian([f(r,'sQ') for r in L]):.2f}, median heat range {np.nanmedian([f(r,'spread') for r in L]):.2f}")
  say()
for name, cfgs in (("isosteric route", ("realistic", "good", "ideal")), ("calorimetric route", ("cal-realistic", "cal-good", "cal-ideal"))):
    say(f"=== verdicts among the systems without a power-law edge, {name} (three noise levels, full design) ===")
    for grp, keys in (("continuous negative controls of the thirteen (G1-G5, F1)", ["G1", "G2", "G3", "G4", "G5", "F1"]),
                      ("homogeneous controls (H1, H3)", ["H1", "H3"]), ("Gaussians of intermediate width (X1-X3)", ["X1", "X2", "X3"]),
                      ("stretched, rho = 3 and 4 (X4, X5)", ["X4", "X5"])):
        L = [r for c in cfgs for k in keys for r in data[(c, k)]]
        e = sum(r["verdict"] == "end point" for r in L); i = sum(r["verdict"] == "scales inconsistent" for r in L)
        say(f"{grp}: end point {e} of {len(L)}; scales inconsistent {i}")
    say()
say("=== position index Lambda: median [5 %, 95 %] over the replicas (the stretching exponent rho of a stretched exponential) ===")
for cfg in ("realistic", "good", "ideal", "cal-realistic", "cal-good", "cal-ideal"):
    say(f"{cfg}: " + "; ".join(f"{s.key} {q(v,50):.2f} [{q(v,5):.2f}, {q(v,95):.2f}]" for s in systems
                              for v in [np.array([x for x in (f(r, "Lam") for r in data[(cfg, s.key)]) if np.isfinite(x)])] if len(v)))
say()
say("=== scale ratio tau_n of the replicas with a descending plot (verdicts end point or stretched): 5 %, 50 %, 95 % ===")
for cfg in ("realistic", "cal-realistic"):
    say(f"{cfg}: " + "; ".join(f"{s.key} {q(v,5):.2f}/{q(v,50):.2f}/{q(v,95):.2f}" for s in systems
                              for v in [np.array([f(r, "tau_n") for r in data[(cfg, s.key)] if r["verdict"] in ("end point", "stretched")])] if len(v) >= 50))
say()
say("=== agreement of the two routes on the same replica (configuration 'both', realistic noise) ===")
say("system: tau(identity, calorimetric heat) - tau(slopes at three temperatures), median [quartiles]; Q_cal - Q_st(isosteres), median over the window, median [quartiles] over replicas")
allt = []; allq = []
for s in systems:
    L = data[("both", s.key)]; dt = np.array([f(r, "tau_id") - f(r, "tau_slopes") for r in L]); dt = dt[np.isfinite(dt)]
    dq = np.array([f(r, "dQ") for r in L]); dq = dq[np.isfinite(dq)]; allt += list(dt); allq += list(dq)
    say(f"{s.key}: dtau {np.median(dt) if len(dt) else float('nan'):+.2f} [{q(dt,25):+.2f}, {q(dt,75):+.2f}] (5-95 %: {q(dt,5):+.2f}, {q(dt,95):+.2f}); dQ {np.median(dq):+.2f} [{q(dq,25):+.2f}, {q(dq,75):+.2f}] (5-95 %: {q(dq,5):+.2f}, {q(dq,95):+.2f})")
say(f"all systems: dtau quartiles [{q(allt,25):+.2f}, {q(allt,75):+.2f}], 5-95 % [{q(allt,5):+.2f}, {q(allt,95):+.2f}]; dQ quartiles [{q(allq,25):+.2f}, {q(allq,75):+.2f}], 5-95 % [{q(allq,5):+.2f}, {q(allq,95):+.2f}]")
open("bench_summary.txt", "w").write("\n".join(out) + "\n")
