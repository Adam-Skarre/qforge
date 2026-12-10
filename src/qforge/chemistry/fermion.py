"""Second quantisation and the Jordan–Wigner transformation.

Spin-orbital p is mapped to qubit p, with |1> meaning "occupied":

    a_p^†  =  Z_0 ⊗ ... ⊗ Z_{p-1} ⊗ (X_p - i Y_p)/2
    a_p    =  Z_0 ⊗ ... ⊗ Z_{p-1} ⊗ (X_p + i Y_p)/2

The Z string carries the fermionic sign, so the canonical anticommutation
relations hold exactly (checked in the test suite).
"""

from __future__ import annotations

from functools import cache

import numpy as np

from qforge.pauli import PauliString, PauliSum

__all__ = ["creation", "annihilation", "number_operator", "molecular_qubit_hamiltonian",
           "spin_orbital_integrals", "excitation_generator"]


@cache
def _ladder(p: int, dagger: bool) -> PauliSum:
    zs = tuple((q, "Z") for q in range(p))
    sign = -1 if dagger else 1
    return PauliSum({
        PauliString(zs + ((p, "X"),)): 0.5,
        PauliString(zs + ((p, "Y"),)): sign * 0.5j,
    })


def creation(p: int) -> PauliSum:
    return _ladder(p, True)


def annihilation(p: int) -> PauliSum:
    return _ladder(p, False)


def number_operator(num_modes: int) -> PauliSum:
    """N = Σ a_p^† a_p = Σ (1 - Z_p)/2."""
    N = PauliSum()
    for p in range(num_modes):
        N += PauliSum.from_sparse([("", 0.5), (f"Z{p}", -0.5)])
    return N


def spin_orbital_integrals(h_mo: np.ndarray, g_mo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Expand spatial-orbital integrals to spin orbitals p = 2*i + sigma.

    Returns (h_pq, <pq|rs>) where <pq|rs> = (pr|qs) is the physicists' notation.
    """
    n = h_mo.shape[0]
    m = 2 * n
    spatial = np.arange(m) // 2
    spin = np.arange(m) % 2
    h = h_mo[np.ix_(spatial, spatial)] * (spin[:, None] == spin[None, :])
    chem = g_mo[np.ix_(spatial, spatial, spatial, spatial)]                # (pq|rs) by spatial index
    same_pq = spin[:, None] == spin[None, :]
    chem = chem * same_pq[:, :, None, None] * same_pq[None, None, :, :]   # spin-conserving
    phys = chem.transpose(0, 2, 1, 3)                                     # <pq|rs> = (pr|qs)
    return h, phys


def molecular_qubit_hamiltonian(h_mo: np.ndarray, g_mo: np.ndarray, constant: float,
                                tol: float = 1e-12) -> PauliSum:
    """H = E_nuc + Σ h_pq a†_p a_q + ½ Σ <pq|rs> a†_p a†_q a_s a_r, mapped with Jordan–Wigner."""
    h, v = spin_orbital_integrals(h_mo, g_mo)
    m = h.shape[0]
    H = PauliSum.identity(constant)
    for p in range(m):
        for q in range(m):
            if abs(h[p, q]) > tol:
                H += h[p, q] * (creation(p) * annihilation(q))
    for p in range(m):
        for q in range(m):
            if p == q:
                continue
            pq = creation(p) * creation(q)
            for r in range(m):
                for s in range(m):
                    if r == s or abs(v[p, q, r, s]) < tol:
                        continue
                    H += 0.5 * v[p, q, r, s] * (pq * (annihilation(s) * annihilation(r)))
    H = H.simplify(1e-10)
    if not H.is_hermitian():
        raise RuntimeError("Jordan–Wigner Hamiltonian is not Hermitian; check the integrals")
    return H.real().simplify(1e-10)


def excitation_generator(occupied: tuple[int, ...], virtual: tuple[int, ...]) -> PauliSum:
    """Anti-Hermitian UCC generator T - T^† for T = a†_virt... a_occ..., under Jordan–Wigner.

    Returned as a Pauli sum whose coefficients are purely imaginary.
    """
    T = PauliSum.identity(1.0)
    for a in virtual:
        T = T * creation(a)
    for i in reversed(occupied):
        T = T * annihilation(i)
    return (T - T.adjoint()).simplify(1e-12)
