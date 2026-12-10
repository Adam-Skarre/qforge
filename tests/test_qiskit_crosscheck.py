"""Differential testing against IBM's Qiskit (skipped when Qiskit is not installed).

Random circuits are exported to OpenQASM 2, re-imported by Qiskit, and the
final statevectors are compared amplitude by amplitude (up to the global
phase that OpenQASM 2 cannot represent).
"""

import numpy as np
import pytest
from conftest import random_circuit

from qforge import Circuit, PauliSum, Statevector

qiskit = pytest.importorskip("qiskit")
from qiskit import QuantumCircuit  # noqa: E402
from qiskit.quantum_info import SparsePauliOp  # noqa: E402
from qiskit.quantum_info import Statevector as QiskitStatevector  # noqa: E402


def qiskit_state(qc: Circuit) -> np.ndarray:
    return QiskitStatevector.from_instruction(QuantumCircuit.from_qasm_str(qc.to_qasm())).data


@pytest.mark.parametrize("seed", range(200))
def test_random_circuits_match_qiskit(seed):
    rng = np.random.default_rng(seed)
    qc = random_circuit(int(rng.integers(1, 7)), int(rng.integers(5, 60)), rng)
    ours = Statevector.from_circuit(qc).data
    theirs = qiskit_state(qc)
    overlap = abs(np.vdot(ours, theirs))
    assert overlap == pytest.approx(1.0, abs=1e-10)


def test_algorithm_circuits_match_qiskit():
    from qforge.algorithms import ghz, qft
    from qforge.algorithms.qaoa import qaoa_circuit, random_regular_graph

    g = random_regular_graph(6, 3, seed=2)
    for qc in (qft(5), ghz(6), qaoa_circuit(g, [0.3, 0.8], [0.5, 0.1])):
        prep = Circuit(qc.num_qubits)
        for q in range(qc.num_qubits):
            prep.ry(0.3 + 0.2 * q, q)
        full = prep.compose(qc)
        assert abs(np.vdot(Statevector.from_circuit(full).data, qiskit_state(full))) == pytest.approx(1.0)


def test_pauli_expectations_match_qiskit(rng):
    labels = ["".join(rng.choice(list("IXYZ"), 4)) for _ in range(12)]
    coeffs = rng.normal(size=12)
    ours = PauliSum.from_list(zip(labels, coeffs, strict=True))
    theirs = SparsePauliOp(labels, coeffs)
    assert np.allclose(ours.to_matrix(4), theirs.to_matrix())
    qc = random_circuit(4, 40, rng)
    psi = Statevector.from_circuit(qc).data
    assert ours.expectation(psi) == pytest.approx(np.real(QiskitStatevector(psi).expectation_value(theirs)))
