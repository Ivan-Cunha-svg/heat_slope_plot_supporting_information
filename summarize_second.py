#!/usr/bin/env python3
"""second_results.csv.gz -> second_summary.txt: the threshold of the position index on the calibration set, and the
protocol, unchanged, on the second set."""
import gzip, csv, collections
import numpy as np
rows = list(csv.DictReader(gzip.open("second_results.csv.gz", "rt")))
G = collections.defaultdict(list)
for r in rows: G[(r["level"], r["set"], r["route"], r["system"])].append(r)
out = []
def say(s=""): print(s); out.append(s)
def f(r, k): return float(r[k])
def q(v, p):
    v = np.asarray(v, float); v = v[np.isfinite(v)]; return np.percentile(v, p) if len(v) else np.nan
def group(v): return "Gumbel tail" if v in ("exponential", "stretched", "growing scale") else ("not decidable" if v.startswith(("undecided", "xi < 0")) else v)
def end_at(r, L):          # the verdict that the replica would receive with the threshold L of the position index
    return r["verdict"] in ("end point", "stretched") and np.isfinite(f(r, "Lam")) and f(r, "Lam") >= L

say("=== calibration: balanced accuracy between the edges (W1-W4) and the tails without an end point (G1-G3, X4, X5) of the cal set ===")
grid = np.arange(2.5, 10.01, 0.25)
for level in ("realistic", "good"):
    for route in ("iso", "cal"):
        L_ = [r for (lv, st, ro, sy), v in G.items() if lv == level and st == "cal" and ro == route for r in v]
        ed = [r for r in L_ if r["kind"] == "edge"]; ne = [r for r in L_ if r["kind"] in ("stretched", "exponential")]
        acc = np.array([50*(np.mean([end_at(r, L) for r in ed]) + 1 - np.mean([end_at(r, L) for r in ne])) for L in grid])
        best = grid[np.argmax(acc)]; near = grid[acc >= acc.max() - 0.5]
        say(f"{level:9s} {route}: best threshold {best:.2f} (balanced accuracy {acc.max():.1f} %); within 0.5 % of the best for {near.min():.2f}-{near.max():.2f}; "
            + "; ".join(f"L = {L:g}: {a:.1f}" for L, a in zip(grid, acc) if L in (3.5, 4.0, 4.25, 4.5, 5.0)))
say()
for level in ("realistic", "good"):
    for route in ("iso", "cal"):
        say(f"=== {level}, {'isosteric' if route == 'iso' else 'calorimetric'} route ===")
        say(f"{'set':4s} {'system':5s} {'kind':11s} {'par':>4s} {'pts':>3s} {'a/RT':>9s} {'tau':>5s} {'tau_n':>5s}  Lambda median [5 %, 95 %] | verdicts (%) | end-point replicas: E_iso, k (medians)")
        for st in ("cal", "test"):
            for (lv, s_, ro, sy), L_ in G.items():
                if lv != level or s_ != st or ro != route: continue
                c = collections.Counter(group(r["verdict"]) for r in L_); N = len(L_)
                ver = ", ".join(f"{k} {100*v/N:.0f}" for k, v in c.most_common())
                ep = [r for r in L_ if r["verdict"] == "end point"]
                txt = f" | E_iso {q([f(r,'Eiso') for r in ep],50):.1f}, k {q([f(r,'k') for r in ep],50):.2f}" if ep else ""
                lam = [f(r, "Lam") for r in L_]
                say(f"{st:4s} {sy:5s} {L_[0]['kind']:11s} {L_[0]['par']:>4s} {q([f(r,'npts') for r in L_],50):3.0f} {q([f(r,'a_lo') for r in L_],50):4.2f}-{q([f(r,'a_hi') for r in L_],50):4.2f}"
                    f" {q([f(r,'tau') for r in L_],50):5.2f} {q([f(r,'tau_n') for r in L_],50):5.2f}  {q(lam,50):5.2f} [{q(lam,5):5.2f}, {q(lam,95):5.2f}] | {ver}{txt}")
        T = [r for (lv, s_, ro, sy), v in G.items() if lv == level and s_ == "test" and ro == route for r in v]
        e = 100*np.mean([r["verdict"] == "end point" for r in T if r["kind"] == "edge"])
        for name, keep in (("stretched with rho <= 4 and exponential", lambda r: r["kind"] in ("stretched", "exponential") and float(r["par"]) <= 4),
                           ("stretched with rho = 6 and 8", lambda r: r["kind"] == "stretched" and float(r["par"]) > 4), ("Gaussians", lambda r: r["kind"] == "gaussian")):
            say(f"test set: 'end point' in {100*np.mean([r['verdict'] == 'end point' for r in T if keep(r)]):.1f} % of the replicas of the {name}")
        tau_end = lambda r: r["verdict"] in ("end point", "stretched") and np.isfinite(f(r, "tau")) and f(r, "tau") >= 2.5
        say("for comparison, the thermal index with a threshold of 2.5 in the place of the position index would give 'end point' in (%): "
            + ", ".join(f"{sy} {100*np.mean([tau_end(r) for r in v]):.0f}" for (lv, s_, ro, sy), v in G.items() if lv == level and s_ == "test" and ro == route))
        s_all = 100*np.mean([r["verdict"] == "end point" for r in T if r["kind"] in ("stretched", "exponential")])
        say(f"test set: edges declared {e:.1f} %; all stretched and exponential declared {s_all:.1f} %; balanced accuracy {0.5*(e + 100 - s_all):.1f} %")
        say()
open("second_summary.txt", "w").write("\n".join(out) + "\n")
