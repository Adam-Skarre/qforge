"""Electronic structure from scratch: STO-3G integrals, Hartree–Fock and Jordan–Wigner."""

from qforge.chemistry.fermion import (
    annihilation,
    creation,
    molecular_qubit_hamiltonian,
    number_operator,
)
from qforge.chemistry.molecule import Molecule, h2, h3_plus, heh_plus
from qforge.chemistry.scf import RHFResult, rhf

__all__ = [
    "Molecule", "h2", "heh_plus", "h3_plus", "rhf", "RHFResult",
    "creation", "annihilation", "number_operator", "molecular_qubit_hamiltonian",
]
