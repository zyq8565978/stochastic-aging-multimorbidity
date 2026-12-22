"""Life-course projections and empirical age-profile checks.

The dynamic state is the number of functional deficits. A multinomial draw per
origin state transports all exchangeable synthetic people in that state at once.
This is the exact sampling law for independent simulated people conditional on
the current state counts, not a new model or a Gaussian approximation.
"""

import math
import numpy as np
from src.harmonization.panel_builder import N

DT = 0.25
SIZE = 5000
B = 100
STEPS = 200
AGES = np.arange(50, 91, 5)
KEYS = ("LE50", "DFLE50", "YLFD50", "pctYLFD50")


class Chain:
    def __init__(self, m):
        self.m = m
        self.f = np.arange(m + 1) / m
        self.healthy = self.f < 0.20
        src = []
        changed = []
        stay = []
        mult = []
        start = {}
        for i in range(m + 1):
            start[i] = len(src)
            for j in range(i + 1):
                src.append(i)
                changed.append(j)
                stay.append(i - j)
                mult.append(math.comb(i, j))
        self.src = np.array(src)
        self.k = np.array(changed, dtype=float)
        self.no = np.array(stay, dtype=float)
        self.logc = np.log(mult)
        self.didx = []
        self.ridx = []
        self.first = []
        for i in range(m + 1):
            for j in range(m + 1):
                self.first.append(len(self.ridx))
                for repairs in range(max(0, i - j), min(i, m - j) + 1):
                    self.ridx.append(start[i] + repairs)
                    self.didx.append(start[m - i] + j - i + repairs)
        self.first = np.array(self.first)
        self.ridx = np.array(self.ridx)
        self.didx = np.array(self.didx)

    def kernel(self, d, r):
        """Convolution K[i,j] of independent damage and repair binomials."""

        def logs(intensity):
            # log(1-exp(-I)), log(exp(-I)) with safe handling of tiny rates.
            u = np.clip(DT * intensity, 1.0e-200, 1.0e6)
            return np.log(-np.expm1(-u)), -u

        cut, keep = logs(d)
        p = np.exp(
            self.logc + self.k * cut[:, self.m - self.src] + self.no * keep[:, self.m - self.src]
        )
        cut, keep = logs(r)
        q = np.exp(self.logc + self.k * cut[:, self.src] + self.no * keep[:, self.src])
        a = np.add.reduceat(p[:, self.didx] * q[:, self.ridx], self.first, axis=1)
        mat = a.reshape(-1, self.m + 1, self.m + 1)
        mass = mat.sum(axis=2, keepdims=True)
        if not np.allclose(mass, 1.0, atol=2e-10, rtol=0.0):
            raise ArithmeticError("state transport")
        return mat / mass


def _initial(d, m):
    u = d.loc[d.age.ge(50) & d.age.lt(56)].sort_values(["pid", "w"]).drop_duplicates("pid")
    if len(u) < 10:
        raise ArithmeticError("insufficient reference")
    z = np.clip(u.f.to_numpy() * m, 0, m)
    i = z.astype(int)
    # Fractional observed FI from item missingness maps to the two neighboring
    # integer counts with weights that preserve the original expectation.
    prob = np.bincount(i, 1 - (z - i), minlength=m + 1) + np.bincount(
        np.minimum(m, i + 1), z - i, minlength=m + 1
    )
    prob = prob / prob.sum()
    if abs(prob @ np.arange(m + 1) / m - u.f.mean()) > 1e-10:
        raise ArithmeticError("invalid baseline")
    return prob, dict(baseline_people=N(len(u)), baseline_mean_f=float(u.f.mean()))
