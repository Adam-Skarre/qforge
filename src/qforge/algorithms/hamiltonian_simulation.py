"""Hamiltonian simulation: Pauli-string exponentials and Trotter–Suzuki product formulas."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
from scipy.linalg import expm

from qforge.circuit import Circuit
from qforge.pauli import PauliString, PauliSum
from qforge.statevector import Statevector, StatevectorSimulator

__all__ = [
    "pauli_evolution", "trotter_circuit", "exact_evolution", "transverse_field_ising",
    "trotter_error",
]


def pauli_evolution(qc: Circuit, pauli: PauliString, angle: float) -> Circuit:
    """Append exp(-i · angle · P) using a basis change, a CNOT ladder and one RZ.

    X is rotated to Z by H, Y by H·S†; the parity of the involved qubits is
    computed onto the last one, rotated by RZ(2·angle), and uncomputed.
    """
    if pauli.weight == 0:
        qc.global_phase -= angle
        return qc
    qubits = list(pauli.qubits)
    for q, p in pauli.ops:
        if p == "X":
            qc.h(q)
        elif p == "Y":
            qc.sdg(q).h(q)
    for a, b in pairwise(qubits):
        qc.cx(a, b)
    qc.rz(2 * angle, qubits[-1])
    for a, b in reversed(list(pairwise(qubits))):
        qc.cx(a, b)
    for q, p in pauli.ops:
        if p == "X":
            qc.h(q)
        elif p == "Y":
            qc.h(q).s(q)
    return qc


def trotter_circuit(hamiltonian: PauliSum, time: float, steps: int, order: int = 1,
                    num_qubits: int | None = None) -> Circuit:
    """Product-formula approximation of exp(-i H t).

    order=1: (Π_k e^{-i c_k P_k dt})^steps, error O(t²/steps)
    order=2: symmetric Strang splitting, error O(t³/steps²)
    """
    n = hamiltonian.num_qubits if num_qubits is None else num_qubits
    terms = [(p, c.real) for p, c in hamiltonian.simplify().terms.items()]
    if any(abs(c.imag) > 1e-12 for _, c in hamiltonian.terms.items()):
        raise ValueError("Hamiltonian must be Hermitian (real coefficients)")
    dt = time / steps
    qc = Circuit(n, name=f"Trotter{order}(steps={steps})")
    for _ in range(steps):
        if order == 1:
            for p, c in terms:
                pauli_evolution(qc, p, c * dt)
        elif order == 2:
            for p, c in terms[:-1]:
                pauli_evolution(qc, p, c * dt / 2)
            pauli_evolution(qc, terms[-1][0], terms[-1][1] * dt)
            for p, c in reversed(terms[:-1]):
                pauli_evolution(qc, p, c * dt / 2)
        else:
            raise ValueError("order must be 1 or 2")
    return qc


def exact_evolution(hamiltonian: PauliSum, time: float, initial: Statevector) -> Statevector:
    h = hamiltonian.to_matrix(initial.num_qubits)
    return Statevector(expm(-1j * time * h) @ initial.data)


def transverse_field_ising(n: int, J: float = 1.0, h: float = 1.0, periodic: bool = False) -> PauliSum:
    """H = -J Σ Z_i Z_{i+1} - h Σ X_i."""
    H = PauliSum()
    bonds = [(i, i + 1) for i in range(n - 1)] + ([(n - 1, 0)] if periodic and n > 2 else [])
    for i, j in bonds:
        H += PauliSum.from_sparse([(f"Z{i} Z{j}", -J)])
    for i in range(n):
        H += PauliSum.from_sparse([(f"X{i}", -h)])
    return H


def trotter_error(hamiltonian: PauliSum, time: float, steps: int, order: int,
                  initial: Statevector) -> float:
    """|| ψ_trotter - ψ_exact || for the given initial state."""
    qc = trotter_circuit(hamiltonian, time, steps, order, initial.num_qubits)
    approx = StatevectorSimulator().statevector(qc, initial)
    exact = exact_evolution(hamiltonian, time, initial)
    return float(np.linalg.norm(approx.data - exact.data))
