"""Quantum error correction: the 3-qubit repetition code and Shor's 9-qubit code.

Decoding is done coherently (majority vote with Toffoli gates) so that the
whole encode → noise → decode pipeline is a channel that the density-matrix
simulator evaluates *exactly*, without Monte-Carlo sampling.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from qforge.circuit import Circuit
from qforge.density import DensityMatrix, DensityMatrixSimulator, apply_channel
from qforge.noise import Channel, bit_flip, depolarizing
from qforge.statevector import Statevector

__all__ = [
    "repetition_encoder", "repetition_decoder", "shor_encoder", "shor_decoder",
    "logical_error_rate_bit_flip", "average_logical_infidelity", "CARDINAL_STATES",
]

# The six Pauli eigenstates form a 2-design: averaging any channel's fidelity
# over them gives the exact average fidelity over the whole Bloch sphere.
_s = 1 / np.sqrt(2)
CARDINAL_STATES = [
    np.array([1, 0], complex), np.array([0, 1], complex),
    np.array([_s, _s], complex), np.array([_s, -_s], complex),
    np.array([_s, 1j * _s], complex), np.array([_s, -1j * _s], complex),
]


def repetition_encoder() -> Circuit:
    """|ψ>|00> -> α|000> + β|111> (data on qubit 0)."""
    return Circuit(3, name="enc3").cx(0, 1).cx(0, 2)


def repetition_decoder() -> Circuit:
    """Undo the encoding and correct any single bit flip by majority vote onto qubit 0."""
    return Circuit(3, name="dec3").cx(0, 1).cx(0, 2).ccx(1, 2, 0)


def shor_encoder() -> Circuit:
    """Shor's [[9,1,3]] code: phase-flip code of bit-flip-code blocks."""
    qc = Circuit(9, name="enc9")
    qc.cx(0, 3).cx(0, 6)
    qc.h([0, 3, 6])
    for b in (0, 3, 6):
        qc.cx(b, b + 1).cx(b, b + 2)
    return qc


def shor_decoder() -> Circuit:
    """Coherent decoder that corrects an arbitrary error on any single qubit."""
    qc = Circuit(9, name="dec9")
    for b in (0, 3, 6):                      # bit-flip correction inside each block
        qc.cx(b, b + 1).cx(b, b + 2).ccx(b + 1, b + 2, b)
    qc.h([0, 3, 6])                          # phase-flip correction across blocks
    qc.cx(0, 3).cx(0, 6).ccx(3, 6, 0)
    return qc


def _logical_channel_fidelity(num_qubits: int, encoder: Circuit, decoder: Circuit,
                              noise: Callable[[np.ndarray], np.ndarray], psi: np.ndarray) -> float:
    full = np.zeros(1 << num_qubits, complex)
    full[0], full[1] = psi[0], psi[1]          # data on qubit 0, ancillas |0>
    sim = DensityMatrixSimulator()
    rho = sim.evolve(encoder, Statevector(full)).data
    rho = noise(rho.reshape((2,) * (2 * num_qubits))).reshape(rho.shape)
    rho = sim.evolve(decoder, DensityMatrix(rho))
    reduced = rho.partial_trace([0]).data
    return float(np.real(np.vdot(psi, reduced @ psi)))


def _independent_noise(channel: Channel, num_qubits: int):
    def apply(t: np.ndarray) -> np.ndarray:
        for q in range(num_qubits):
            t = apply_channel(t, channel, (q,), num_qubits)
        return t
    return apply


def logical_error_rate_bit_flip(p: float) -> float:
    """Exact logical error of the 3-qubit code under independent bit flips (input |0>)."""
    f = _logical_channel_fidelity(3, repetition_encoder(), repetition_decoder(),
                                  _independent_noise(bit_flip(p), 3), CARDINAL_STATES[0])
    return 1 - f


def average_logical_infidelity(code: str, p: float) -> float:
    """1 - average fidelity of the encoded qubit under i.i.d. depolarizing noise of strength p.

    For an unencoded qubit the same quantity is 2p/3.
    """
    if code == "shor9":
        n, enc, dec = 9, shor_encoder(), shor_decoder()
    elif code == "repetition3":
        n, enc, dec = 3, repetition_encoder(), repetition_decoder()
    else:
        raise ValueError("code must be 'shor9' or 'repetition3'")
    noise = _independent_noise(depolarizing(p), n)
    fids = [_logical_channel_fidelity(n, enc, dec, noise, s) for s in CARDINAL_STATES]
    return 1 - float(np.mean(fids))
