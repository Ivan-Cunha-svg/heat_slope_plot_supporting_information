#!/usr/bin/env python3
"""Second set of synthetic systems, used to test the threshold of the position index out of sample.

Sixteen systems with other parameters than those of the bench (systems.py): five edges (one with a low end point and one
Beta body), five stretched exponentials with rho = 2 to 8, two Gaussians, an exponential, and three systems with a linear
enthalpy-entropy compensation, ln K = E/RT - E/(R T_c) with T_c = 1200 K (deeper sites more restricted): the isotherm sees
the free energy E(1 - T/T_c) and the isosteric heat reads E. Langmuir kernel, P0 = 1, N_s = 1.
"""
import numpy as np
from scipy.special import expit
from systems import System, edge, stretched, gaussian, exponential, beta_body, R

class Comp(System):
    def __init__(self, base, Tc, key, label):
        super().__init__(key, label, base.cls, base.E, base.w, dict(base.truth), base.params + f"; compensation T_c = {Tc}")
        self.Tc = Tc
    def _x(self, lnP, T):
        return np.atleast_1d(lnP)[:, None] + self.E[None, :]*(1.0/(R*T) - 1.0/(R*self.Tc))
    def theta(self, lnP, T):
        return (expit(self._x(lnP, T))*self.w[None, :]).sum(axis=1)
    def heat(self, lnP, T):
        x = self._x(lnP, T); g = expit(x)*expit(-x)*self.w[None, :]
        return (g*self.E[None, :]).sum(axis=1)/g.sum(axis=1)

def second_systems():
    """(system, kind, true exponent k or rho); kind is 'edge', 'stretched', 'gaussian' or 'exponential'"""
    return [
        (edge("E1", "edge k=1, Emax 40, W 18", 1, 40.0, 18.0), "edge", 1),
        (edge("E2", "edge k=2, Emax 60, W 30", 2, 60.0, 30.0), "edge", 2),
        (edge("E3", "edge k=3, Emax 45, W 20", 3, 45.0, 20.0), "edge", 3),
        (edge("E4", "edge k=2, Emax 35, W 16", 2, 35.0, 16.0), "edge", 2),
        (beta_body("E5", "Beta(3, 2.5) body on [15, 42]", 3.0, 2.5, 15.0, 42.0), "edge", 2.5),
        (stretched("S2", "stretched rho=2, E0 18", 2.0, 18.0), "stretched", 2),
        (stretched("S3", "stretched rho=3, E0 28", 3.0, 28.0), "stretched", 3),
        (stretched("S4", "stretched rho=4, E0 34", 4.0, 34.0), "stretched", 4),
        (stretched("S6", "stretched rho=6, E0 40", 6.0, 40.0), "stretched", 6),
        (stretched("S8", "stretched rho=8, E0 44", 8.0, 44.0), "stretched", 8),
        (gaussian("N3", "Gaussian mean 30, s=3", 30.0, 3.0), "gaussian", None),
        (gaussian("N5", "Gaussian mean 30, s=5", 30.0, 5.0), "gaussian", None),
        (exponential("Ex", "exponential a=5, E >= 12", 5.0, 12.0), "exponential", 1),
        (Comp(edge("_", "", 2, 50.0, 22.0), 1200.0, "E2c", "edge k=2, Emax 50, W 22, T_c 1200"), "edge", 2),
        (Comp(stretched("_", "", 2.0, 22.0), 1200.0, "S2c", "stretched rho=2, E0 22, T_c 1200"), "stretched", 2),
        (Comp(stretched("_", "", 3.0, 28.0), 1200.0, "S3c", "stretched rho=3, E0 28, T_c 1200"), "stretched", 3),
    ]
