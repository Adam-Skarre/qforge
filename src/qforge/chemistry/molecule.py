"""End-to-end electronic-structure pipeline for small molecules.

    geometry ─► STO-3G integrals ─► RHF ─► MO integrals ─► Jordan–Wigner
             ─► qubit Hamiltonian ─► exact diagonalisation (FCI) or VQE
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from qforge import _kernels as K
from qforge.chemistry.fermion import molecular_qubit_hamiltonian
from qforge.chemistry.integrals import (
    ANGSTROM_TO_BOHR,
    NUCLEAR_CHARGE,
    eri_tensor,
    kinetic_matrix,
    nuclear_matrix,
    overlap_matrix,
    sto3g,
)
from qforge.chemistry.scf import RHFResult, rhf
from qforge.pauli import PauliSum

__all__ = ["Molecule", "h2", "heh_plus", "h3_plus"]


@dataclass
class Molecule:
    """Atoms as (symbol, (x, y, z)) with coordinates in ångström."""

    atoms: Sequence[tuple[str, Sequence[float]]]
    charge: int = 0

    @property
    def nuclei(self) -> list[tuple[int, np.ndarray]]:
        return [(NUCLEAR_CHARGE[s], np.asarray(r, float) * ANGSTROM_TO_BOHR) for s, r in self.atoms]

    @property
    def num_electrons(self) -> int:
        return sum(z for z, _ in self.nuclei) - self.charge

    @property
    def nuclear_repulsion(self) -> float:
        nuc = self.nuclei
        return sum(za * zb / float(np.linalg.norm(ra - rb))
                   for i, (za, ra) in enumerate(nuc) for zb, rb in nuc[:i])

    @cached_property
    def basis(self):
        return [sto3g(s, r) for (s, _), (_, r) in zip(self.atoms, self.nuclei, strict=True)]

    @cached_property
    def hartree_fock(self) -> RHFResult:
        S = overlap_matrix(self.basis)
        Hcore = kinetic_matrix(self.basis) + nuclear_matrix(self.basis, self.nuclei)
        return rhf(S, Hcore, eri_tensor(self.basis), self.num_electrons, self.nuclear_repulsion)

    @property
    def num_spin_orbitals(self) -> int:
        return 2 * len(self.basis)

    @cached_property
    def qubit_hamiltonian(self) -> PauliSum:
        h, g = self.hartree_fock.mo_integrals()
        return molecular_qubit_hamiltonian(h, g, self.nuclear_repulsion)

    @property
    def hf_bitstring(self) -> int:
        """Occupation of the lowest spin orbitals, as a basis-state index."""
        return (1 << self.num_electrons) - 1

    def fci_energy(self) -> float:
        """Exact ground-state energy in the N-electron sector (full CI)."""
        H = self.qubit_hamiltonian.to_matrix(self.num_spin_orbitals)
        idx = np.arange(H.shape[0])
        sector = idx[K.popcount(idx) == self.num_electrons]
        return float(np.linalg.eigvalsh(H[np.ix_(sector, sector)])[0])


def h2(bond_length: float = 0.7414) -> Molecule:
    return Molecule([("H", (0, 0, 0)), ("H", (0, 0, bond_length))])


def heh_plus(bond_length: float = 0.7743) -> Molecule:
    return Molecule([("He", (0, 0, 0)), ("H", (0, 0, bond_length))], charge=1)


def h3_plus(side: float = 0.85) -> Molecule:
    """Equilateral triangular H3+ (the most abundant molecular ion in the universe)."""
    h = side * np.sqrt(3) / 2
    return Molecule([("H", (0, 0, 0)), ("H", (side, 0, 0)), ("H", (side / 2, h, 0))], charge=1)
