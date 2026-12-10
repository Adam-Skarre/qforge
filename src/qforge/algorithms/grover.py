"""Grover search, amplitude amplification and quantum counting."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from qforge.algorithms.phase_estimation import phase_estimation_circuit
from qforge.circuit import Circuit
from qforge.statevector import StatevectorSimulator

__all__ = [
    "phase_oracle", "diffuser", "grover_operator", "grover_circuit", "optimal_iterations",
    "success_probability", "grover_search", "GroverResult", "quantum_counting", "CountingResult",
]


def phase_oracle(marked: Iterable[int], num_qubits: int) -> Circuit:
    """|x> -> -|x> for every marked x, built from X gates and a multi-controlled Z."""
    qc = Circuit(num_qubits, name="Oracle")
    controls, target = list(range(num_qubits - 1)), num_qubits - 1
    for x in sorted(set(marked)):
        if not 0 <= x < 2 ** num_qubits:
            raise ValueError(f"marked item {x} out of range")
        zeros = [q for q in range(num_qubits) if not (x >> q) & 1]
        for q in zeros:
            qc.x(q)
        qc.mcz(controls, target)
        for q in zeros:
            qc.x(q)
    return qc


def diffuser(num_qubits: int) -> Circuit:
    """Inversion about the mean, 2|s><s| - I (including its global phase of -1)."""
    qc = Circuit(num_qubits, name="Diffuser")
    qc.h(range(num_qubits))
    for q in range(num_qubits):
        qc.x(q)
    qc.mcz(list(range(num_qubits - 1)), num_qubits - 1)
    for q in range(num_qubits):
        qc.x(q)
    qc.h(range(num_qubits))
    qc.global_phase = math.pi  # H X MCZ X H = I - 2|s><s|; flip sign to get 2|s><s| - I
    return qc


def grover_operator(marked: Iterable[int], num_qubits: int) -> Circuit:
    g = Circuit(num_qubits, name="G")
    g.compose(phase_oracle(marked, num_qubits))
    g.compose(diffuser(num_qubits))
    return g


def optimal_iterations(num_items: int, num_marked: int) -> int:
    """floor(pi / (4 theta)) with sin(theta) = sqrt(M/N): maximises the success probability."""
    theta = math.asin(math.sqrt(num_marked / num_items))
    return max(0, math.floor(math.pi / (4 * theta)))


def success_probability(num_items: int, num_marked: int, iterations: int) -> float:
    """Closed form sin^2((2k+1) theta)."""
    theta = math.asin(math.sqrt(num_marked / num_items))
    return math.sin((2 * iterations + 1) * theta) ** 2


def grover_circuit(marked: Iterable[int], num_qubits: int, iterations: int | None = None,
                   measure: bool = True) -> Circuit:
    marked = sorted(set(marked))
    k = optimal_iterations(2 ** num_qubits, len(marked)) if iterations is None else iterations
    qc = Circuit(num_qubits, name=f"Grover(k={k})")
    qc.h(range(num_qubits))
    g = grover_operator(marked, num_qubits)
    for _ in range(k):
        qc.compose(g)
    if measure:
        qc.measure_all()
    return qc


@dataclass
class GroverResult:
    iterations: int
    success_probability: float   # exact, from the statevector
    counts: dict[str, int]
    top_result: int
    found: bool


def grover_search(marked: Iterable[int], num_qubits: int, iterations: int | None = None,
                  shots: int = 1024, seed: int | None = None) -> GroverResult:
    marked = sorted(set(marked))
    k = optimal_iterations(2 ** num_qubits, len(marked)) if iterations is None else iterations
    qc = grover_circuit(marked, num_qubits, k, measure=True)
    res = StatevectorSimulator(seed).run(qc, shots)
    probs = res.final_state.probabilities()
    top = int(res.most_frequent(), 2)
    return GroverResult(k, float(probs[marked].sum()), res.counts, top, top in marked)


@dataclass
class CountingResult:
    estimate: float          # estimated number of marked items M
    phase: float             # measured eigenphase / 2pi
    num_counting_qubits: int
    distribution: np.ndarray


def quantum_counting(marked: Iterable[int], num_qubits: int, num_counting: int = 6) -> CountingResult:
    """Estimate how many items are marked by phase estimation on the Grover operator.

    G has eigenvalues exp(±2i theta) on the plane spanned by the marked and
    unmarked uniform states, with sin^2(theta) = M/N. The uniform state |s>
    lives in that plane, so QPE returns phi ≈ theta/pi or 1 - theta/pi, and
    M = N sin^2(pi phi) for either branch.
    """
    g = grover_operator(marked, num_qubits).to_matrix()
    prep = Circuit(num_qubits).h(range(num_qubits))
    qc = phase_estimation_circuit(g, num_counting, prep)
    dist = StatevectorSimulator().statevector(qc).probabilities(list(range(num_counting)))
    j = int(np.argmax(dist))
    phi = j / 2 ** num_counting
    return CountingResult(2 ** num_qubits * math.sin(math.pi * phi) ** 2, phi, num_counting, dist)
