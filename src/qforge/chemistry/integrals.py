"""STO-3G basis and analytic integrals over s-type Gaussians.

Closed-form overlap, kinetic, nuclear-attraction and electron-repulsion
integrals for 1s Gaussians (Szabo & Ostlund, *Modern Quantum Chemistry*,
Appendix A). This covers molecules built from H and He, e.g. H2, HeH+ and H3+.
All quantities are in atomic units (bohr, hartree).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = ["BasisFunction", "sto3g", "overlap_matrix", "kinetic_matrix", "nuclear_matrix",
           "eri_tensor", "boys0", "ANGSTROM_TO_BOHR", "STO3G_ZETA", "NUCLEAR_CHARGE"]

ANGSTROM_TO_BOHR = 1.0 / 0.529177210903

# STO-3G fit of a zeta=1 Slater 1s orbital (Hehre, Stewart & Pople 1969)
_STO3G_EXP = np.array([2.227660584, 0.4057711562, 0.1098175104])
_STO3G_COEF = np.array([0.1543289673, 0.5353281423, 0.4446345422])
# Slater exponents used by STO-3G
STO3G_ZETA = {"H": 1.24, "He": 2.0925}
NUCLEAR_CHARGE = {"H": 1, "He": 2}


@dataclass(frozen=True)
class BasisFunction:
    """Contracted 1s Gaussian: sum_k d_k N_k exp(-alpha_k |r - center|^2)."""

    center: np.ndarray
    exponents: np.ndarray
    coefficients: np.ndarray  # includes primitive normalisation


def sto3g(symbol: str, center) -> BasisFunction:
    zeta = STO3G_ZETA[symbol]
    alpha = _STO3G_EXP * zeta ** 2
    norm = (2 * alpha / np.pi) ** 0.75
    return BasisFunction(np.asarray(center, float), alpha, _STO3G_COEF * norm)


def boys0(t: float) -> float:
    """F0(t) = ∫_0^1 exp(-t u²) du."""
    if t < 1e-10:
        return 1.0 - t / 3.0
    return 0.5 * math.sqrt(math.pi / t) * math.erf(math.sqrt(t))


def _pairs(a: BasisFunction, b: BasisFunction):
    rab2 = float(np.sum((a.center - b.center) ** 2))
    for alpha, ca in zip(a.exponents, a.coefficients, strict=True):
        for beta, cb in zip(b.exponents, b.coefficients, strict=True):
            p = alpha + beta
            P = (alpha * a.center + beta * b.center) / p
            k = math.exp(-alpha * beta / p * rab2)
            yield ca * cb, alpha, beta, p, P, k, rab2


def overlap(a: BasisFunction, b: BasisFunction) -> float:
    return sum(c * (math.pi / p) ** 1.5 * k for c, _, _, p, _, k, _ in _pairs(a, b))


def kinetic(a: BasisFunction, b: BasisFunction) -> float:
    total = 0.0
    for c, alpha, beta, p, _, k, rab2 in _pairs(a, b):
        mu = alpha * beta / p
        total += c * mu * (3 - 2 * mu * rab2) * (math.pi / p) ** 1.5 * k
    return total


def nuclear(a: BasisFunction, b: BasisFunction, center, charge: float) -> float:
    C = np.asarray(center, float)
    total = 0.0
    for c, _, _, p, P, k, _ in _pairs(a, b):
        total += c * (-2 * math.pi / p) * charge * k * boys0(p * float(np.sum((P - C) ** 2)))
    return total


def eri(a: BasisFunction, b: BasisFunction, c: BasisFunction, d: BasisFunction) -> float:
    """(ab|cd) in chemists' notation."""
    total = 0.0
    for cab, _, _, p, P, kab, _ in _pairs(a, b):
        for ccd, _, _, q, Q, kcd, _ in _pairs(c, d):
            t = p * q / (p + q) * float(np.sum((P - Q) ** 2))
            total += (cab * ccd * 2 * math.pi ** 2.5 / (p * q * math.sqrt(p + q))
                      * kab * kcd * boys0(t))
    return total


def overlap_matrix(basis) -> np.ndarray:
    return np.array([[overlap(a, b) for b in basis] for a in basis])


def kinetic_matrix(basis) -> np.ndarray:
    return np.array([[kinetic(a, b) for b in basis] for a in basis])


def nuclear_matrix(basis, nuclei) -> np.ndarray:
    """nuclei: iterable of (charge, position)."""
    return np.array([[sum(nuclear(a, b, R, Z) for Z, R in nuclei) for b in basis] for a in basis])


def eri_tensor(basis) -> np.ndarray:
    n = len(basis)
    g = np.zeros((n, n, n, n))
    for i in range(n):
        for j in range(i + 1):
            for k in range(n):
                for l in range(k + 1):
                    if (i * (i + 1) // 2 + j) < (k * (k + 1) // 2 + l):
                        continue
                    v = eri(basis[i], basis[j], basis[k], basis[l])
                    for (a, b, c, d) in ((i, j, k, l), (j, i, k, l), (i, j, l, k), (j, i, l, k),
                                         (k, l, i, j), (l, k, i, j), (k, l, j, i), (l, k, j, i)):
                        g[a, b, c, d] = v
    return g
