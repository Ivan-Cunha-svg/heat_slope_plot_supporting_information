#!/usr/bin/env python3
"""Numerical check, on the exact isotherms of the eighteen bench systems, of three identities of the paper:
a_cal = tau_n * a_rec  (Maxwell relation), with  a_cal = -dQ_st/dln n|_T,  a_rec = RT/m,  tau_n = dln m/dln T at fixed loading;
tau_P = tau_n - (Q_st/RT) dln m/dln P|_T;  and the factorization  tau_P = tau_n * Lambda,  Lambda = 1 - dln a_rec/dln Q_st|_T
(not evaluated for the single site, whose heat does not depend on the loading)."""
import numpy as np
from systems import bench_systems, extra_systems, R
T = 300.0; RT = R*T
def lnP_at(s, th, TT): return s.lnP_at(th, TT)
def Q_at(s, th, d=0.25):       # isosteric heat at loading th
    return -R*(lnP_at(s, th, T+d) - lnP_at(s, th, T-d))/(1/(T+d) - 1/(T-d))
def m_at(s, th, TT): return s.slope(lnP_at(s, th, TT), TT)[0]
def row(s, th, h=0.02, d=0.5):
    m = m_at(s, th, T); a_rec = RT/m
    a_cal = -(Q_at(s, th*np.exp(h)) - Q_at(s, th*np.exp(-h)))/(2*h)
    tau_n = (np.log(m_at(s, th, T+d)) - np.log(m_at(s, th, T-d)))/(np.log(T+d) - np.log(T-d))
    l = lnP_at(s, th, T); tau_P = (np.log(s.slope(l, T+d)[0]) - np.log(s.slope(l, T-d)[0]))/(np.log(T+d) - np.log(T-d))
    c = (np.log(s.slope(l+h, T)[0]) - np.log(s.slope(l-h, T)[0]))/(2*h); Q = Q_at(s, th)
    dQ = np.log(Q_at(s, th*np.exp(h))) - np.log(Q_at(s, th*np.exp(-h)))
    Lam = 1 + (np.log(m_at(s, th*np.exp(h), T)) - np.log(m_at(s, th*np.exp(-h), T)))/dQ if abs(dQ) > 1e-9 else np.nan
    return a_rec/RT, a_cal/a_rec, tau_n, tau_P, tau_n - Q/RT*c, Lam
if __name__ == "__main__":
    print("system                        theta   a_rec/RT  a_cal/a_rec  tau_n   tau_P(direct)  tau_n-(Q/RT)dlnm/dlnP   Lambda  tau_n*Lambda")
    d1 = d2 = d3 = 0.0
    for s in bench_systems() + extra_systems():
        for th in (0.01, 0.05, 0.2):
            r = row(s, th); d1 = max(d1, abs(r[1] - r[2])); d2 = max(d2, abs(r[3] - r[4]))
            if np.isfinite(r[5]): d3 = max(d3, abs(r[3] - r[2]*r[5]))
            print(f"{s.key} {s.label:26s} {th:5.2f}  {r[0]:6.2f}   {r[1]:7.3f}   {r[2]:7.3f}   {r[3]:7.3f}   {r[4]:7.3f}   {r[5]:8.3f}  {r[2]*r[5]:7.3f}")
    print(f"largest |a_cal/a_rec - tau_n| = {d1:.4f}; largest |tau_P(direct) - identity| = {d2:.4f}; largest |tau_P(direct) - tau_n*Lambda| = {d3:.4f}")
