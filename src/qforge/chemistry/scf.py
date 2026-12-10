"""Restricted Hartree–Fock via the Roothaan–Hall self-consistent-field equations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["RHFResult", "rhf"]


@dataclass
class RHFResult:
    energy: float                 # total energy incl. nuclear repulsion (hartree)
    electronic_energy: float
    nuclear_repulsion: float
    orbital_energies: np.ndarray
    coefficients: np.ndarray      # AO -> MO, columns are orbitals
    density: np.ndarray
    fock: np.ndarray
    core_hamiltonian: np.ndarray
    eri_ao: np.ndarray
    num_electrons: int
    iterations: int

    def mo_integrals(self) -> tuple[np.ndarray, np.ndarray]:
        """(h_pq, (pq|rs)) in the molecular-orbital basis (chemists' notation)."""
        C = self.coefficients
        h = C.T @ self.core_hamiltonian @ C
        g = np.einsum("pi,qj,rk,sl,pqrs->ijkl", C, C, C, C, self.eri_ao, optimize=True)
        return h, g


def rhf(S: np.ndarray, Hcore: np.ndarray, eri: np.ndarray, num_electrons: int,
        nuclear_repulsion: float, max_iter: int = 200, tol: float = 1e-10) -> RHFResult:
    if num_electrons % 2:
        raise ValueError("restricted HF needs an even number of electrons")
    nocc = num_electrons // 2
    w, U = np.linalg.eigh(S)
    X = U @ np.diag(w ** -0.5) @ U.T          # symmetric orthogonalisation S^{-1/2}
    P = np.zeros_like(S)                      # core-Hamiltonian guess
    energy_old = 0.0
    it = 0
    for it in range(1, max_iter + 1):  # noqa: B007 (reported in the result)
        J = np.einsum("ls,mnsl->mn", P, eri)
        Kx = np.einsum("ls,mlsn->mn", P, eri)
        F = Hcore + J - 0.5 * Kx
        eps, Cp = np.linalg.eigh(X.T @ F @ X)
        C = X @ Cp
        P_new = 2 * C[:, :nocc] @ C[:, :nocc].T
        e_elec = 0.5 * float(np.sum(P_new * (Hcore + F)))
        converged = abs(e_elec - energy_old) < tol and np.max(np.abs(P_new - P)) < 1e-8
        P, energy_old = P_new, e_elec
        if converged:
            break
    # final Fock/energy consistent with the converged density
    J = np.einsum("ls,mnsl->mn", P, eri)
    Kx = np.einsum("ls,mlsn->mn", P, eri)
    F = Hcore + J - 0.5 * Kx
    e_elec = 0.5 * float(np.sum(P * (Hcore + F)))
    return RHFResult(e_elec + nuclear_repulsion, e_elec, nuclear_repulsion, eps, C, P, F,
                     Hcore, eri, num_electrons, it)
