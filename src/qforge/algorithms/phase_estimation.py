"""Quantum phase estimation (QPE)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qforge.algorithms.qft import inverse_qft
from qforge.circuit import Circuit
from qforge.statevector import StatevectorSimulator

__all__ = ["phase_estimation_circuit", "estimate_phase", "PhaseEstimate"]


def phase_estimation_circuit(unitary: np.ndarray, num_counting: int,
                             eigenstate_prep: Circuit | None = None) -> Circuit:
    """QPE circuit for a unitary given as a matrix.

    Qubits ``0..t-1`` form the counting register (qubit 0 = least significant
    bit of the phase estimate); the remaining qubits hold the eigenstate.
    ``U^(2^k)`` is computed classically by repeated squaring and applied as a
    single controlled gate, the standard way to emulate an oracle-level QPE.
    """
    u = np.asarray(unitary, dtype=complex)
    m = int(round(np.log2(u.shape[0])))
    t = num_counting
    qc = Circuit(t + m, name="QPE")
    target = list(range(t + m - 1, t - 1, -1))  # matrix convention: most significant first
    if eigenstate_prep is not None:
        qc.compose(eigenstate_prep, qubits=list(range(t, t + m)))
    qc.h(range(t))
    power = u.copy()
    for k in range(t):
        qc.unitary(power, target, controls=(k,), name=f"U^{1 << k}")
        power = power @ power
    qc.compose(inverse_qft(t), qubits=list(range(t)))
    return qc


@dataclass
class PhaseEstimate:
    phase: float              # best estimate in [0, 1)
    probability: float        # probability of the most likely outcome
    distribution: np.ndarray  # P(counting register = j), j = 0..2^t - 1


def estimate_phase(unitary: np.ndarray, num_counting: int,
                   eigenstate_prep: Circuit | None = None) -> PhaseEstimate:
    qc = phase_estimation_circuit(unitary, num_counting, eigenstate_prep)
    sv = StatevectorSimulator().statevector(qc)
    dist = sv.probabilities(list(range(num_counting)))
    j = int(np.argmax(dist))
    return PhaseEstimate(j / 2 ** num_counting, float(dist[j]), dist)
