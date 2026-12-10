"""Quantum channels (Kraus form) and a simple gate-level noise model."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from qforge import gates

__all__ = [
    "Channel", "NoiseModel", "bit_flip", "phase_flip", "depolarizing",
    "amplitude_damping", "phase_damping", "pauli_channel",
]


@dataclass(frozen=True, eq=False)
class Channel:
    """A completely positive trace-preserving map given by Kraus operators."""

    name: str
    kraus: tuple[np.ndarray, ...]

    @property
    def num_qubits(self) -> int:
        return int(np.log2(self.kraus[0].shape[0]))

    def is_trace_preserving(self, atol: float = 1e-10) -> bool:
        total = sum(k.conj().T @ k for k in self.kraus)
        return np.allclose(total, np.eye(total.shape[0]), atol=atol)

    def apply_to_matrix(self, rho: np.ndarray) -> np.ndarray:
        return sum(k @ rho @ k.conj().T for k in self.kraus)


def pauli_channel(px: float, py: float, pz: float) -> Channel:
    pi = 1 - px - py - pz
    if min(pi, px, py, pz) < 0:
        raise ValueError("probabilities must be non-negative and sum to <= 1")
    ks = [np.sqrt(pi) * gates.I, np.sqrt(px) * gates.X, np.sqrt(py) * gates.Y, np.sqrt(pz) * gates.Z]
    return Channel("pauli", tuple(k for k in ks if np.any(k)))


def bit_flip(p: float) -> Channel:
    return Channel("bit_flip", pauli_channel(p, 0, 0).kraus)


def phase_flip(p: float) -> Channel:
    return Channel("phase_flip", pauli_channel(0, 0, p).kraus)


def depolarizing(p: float, num_qubits: int = 1) -> Channel:
    """rho -> (1-p) rho + p/(4^n - 1) * sum_{P != I} P rho P."""
    paulis = [gates.I, gates.X, gates.Y, gates.Z]
    ks = []
    for combo in itertools.product(range(4), repeat=num_qubits):
        m = np.ones((1, 1), dtype=complex)
        for c in combo:
            m = np.kron(m, paulis[c])
        weight = (1 - p) if not any(combo) else p / (4 ** num_qubits - 1)
        if weight > 0:
            ks.append(np.sqrt(weight) * m)
    return Channel(f"depolarizing{num_qubits}", tuple(ks))


def amplitude_damping(gamma: float) -> Channel:
    """Energy relaxation (T1): |1> decays to |0> with probability gamma."""
    k0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    k1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    return Channel("amplitude_damping", (k0, k1))


def phase_damping(lam: float) -> Channel:
    """Pure dephasing (T2): off-diagonal elements shrink by sqrt(1 - lam)."""
    k0 = np.array([[1, 0], [0, np.sqrt(1 - lam)]], dtype=complex)
    k1 = np.array([[0, 0], [0, np.sqrt(lam)]], dtype=complex)
    return Channel("phase_damping", (k0, k1))


@dataclass
class NoiseModel:
    """Channels inserted after every gate, plus optional readout bit flips.

    ``single_qubit`` is applied to each qubit a 1-qubit gate touches;
    ``two_qubit`` (a 2-qubit channel) after every 2-qubit gate; gates on
    three or more qubits get ``single_qubit`` on each of their qubits.
    """

    single_qubit: Channel | None = None
    two_qubit: Channel | None = None
    readout_error: float = 0.0
    idle: Channel | None = None
    extra: dict[str, Channel] = field(default_factory=dict)

    @classmethod
    def depolarizing(cls, p1: float, p2: float | None = None, readout: float = 0.0) -> NoiseModel:
        p2 = 10 * p1 if p2 is None else p2
        return cls(depolarizing(p1), depolarizing(p2, 2) if p2 else None, readout)

    def channels_after(self, qubits: tuple[int, ...]) -> list[tuple[Channel, tuple[int, ...]]]:
        if len(qubits) == 2 and self.two_qubit is not None:
            return [(self.two_qubit, qubits)]
        if self.single_qubit is not None:
            return [(self.single_qubit, (q,)) for q in qubits]
        return []
