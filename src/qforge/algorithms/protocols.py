"""Entanglement protocols: GHZ states, teleportation and superdense coding."""

from __future__ import annotations

import numpy as np

from qforge.circuit import Circuit
from qforge.statevector import Branch, Statevector, StatevectorSimulator

__all__ = ["ghz", "teleportation_circuit", "teleport", "superdense_coding"]


def ghz(n: int) -> Circuit:
    """(|0...0> + |1...1>)/sqrt(2) with a log-depth CNOT tree."""
    qc = Circuit(n, name=f"GHZ{n}")
    qc.h(0)
    have = 1
    while have < n:
        for src in range(min(have, n - have)):
            qc.cx(src, have + src)
        have *= 2
    return qc


def teleportation_circuit(state_prep: Circuit | None = None) -> Circuit:
    """Teleport qubit 0 to qubit 2 using mid-circuit measurement and feed-forward.

    Alice holds qubits 0 (the message) and 1; Bob holds qubit 2. The X and Z
    corrections are classically conditioned on Alice's two measurement bits.
    """
    qc = Circuit(3, 2, name="teleport")
    if state_prep is not None:
        qc.compose(state_prep, qubits=[0])
    qc.h(1).cx(1, 2)              # shared Bell pair
    qc.cx(0, 1).h(0)              # Bell-basis rotation on Alice's side
    qc.measure(0, 0).measure(1, 1)
    qc.x(2).c_if(1, 1)            # Bob's corrections
    qc.z(2).c_if(0, 1)
    return qc


def teleport(theta: float, phi: float) -> tuple[Statevector, list[Branch]]:
    """Teleport cos(θ/2)|0> + e^{iφ} sin(θ/2)|1>; returns (input state, all measurement branches)."""
    prep = Circuit(1).ry(theta, 0).p(phi, 0)
    target = Statevector.from_circuit(prep)
    branches = StatevectorSimulator().branches(teleportation_circuit(prep))
    return target, branches


def superdense_coding(bits: int) -> int:
    """Send two classical bits by transmitting one qubit of a Bell pair."""
    if not 0 <= bits < 4:
        raise ValueError("bits must be in 0..3")
    qc = Circuit(2, 2)
    qc.h(0).cx(0, 1)
    if bits & 1:
        qc.x(0)
    if bits & 2:
        qc.z(0)
    qc.cx(0, 1).h(0)
    qc.measure([0, 1], [0, 1])
    probs = StatevectorSimulator().run(qc, shots=1).final_state.probabilities()
    decoded = int(np.argmax(probs))
    # measured (q1 q0) = (b0, b1) -> rebuild the integer
    return ((decoded >> 1) & 1) | ((decoded & 1) << 1)
