"""Core simulator: gate conventions, kernels, measurement and circuit utilities."""

import numpy as np
import pytest
from conftest import random_circuit

from qforge import Circuit, QasmExportError, Statevector, StatevectorSimulator, gates
from qforge._kernels import marginal_probabilities


def kron_all(*ms):
    out = np.ones((1, 1))
    for m in ms:
        out = np.kron(out, m)
    return out


def test_gate_matrices_are_unitary():
    fixed = [gates.I, gates.X, gates.Y, gates.Z, gates.H, gates.S, gates.SDG, gates.T, gates.TDG,
             gates.SX, gates.CX, gates.CZ, gates.SWAP]
    param = [gates.rx(0.3), gates.ry(-1.2), gates.rz(2.2), gates.phase(0.7), gates.u(0.1, 0.2, 0.3),
             gates.rzz(0.9)]
    assert all(gates.is_unitary(m) for m in fixed + param)


@pytest.mark.parametrize("identity", [
    (gates.H @ gates.Z @ gates.H, gates.X),
    (gates.S @ gates.S, gates.Z),
    (gates.T @ gates.T, gates.S),
    (gates.SX @ gates.SX, gates.X),
    (gates.rz(np.pi / 2), np.exp(-1j * np.pi / 4) * gates.S),
    (gates.u(np.pi, 0, np.pi), gates.X),
])
def test_textbook_identities(identity):
    a, b = identity
    assert np.allclose(a, b)


def test_little_endian_kron_convention():
    # On qubits (q1, q0) the state |q1 q0> has index 2*q1 + q0: a gate on qubit 0 is I ⊗ U.
    u = gates.u(0.4, 1.1, -0.3)
    assert np.allclose(Circuit(2).u(0.4, 1.1, -0.3, 0).to_matrix(), kron_all(gates.I, u))
    assert np.allclose(Circuit(2).u(0.4, 1.1, -0.3, 1).to_matrix(), kron_all(u, gates.I))
    # cx(control=0, target=1) in the little-endian basis |q1 q0>
    expected = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]])
    assert np.allclose(Circuit(2).cx(0, 1).to_matrix(), expected)


def test_multi_controlled_gate_matches_dense_matrix():
    qc = Circuit(4).mcx([0, 2, 3], 1)
    m = qc.to_matrix()
    for x in range(16):
        expected = x ^ 0b0010 if (x & 0b1101) == 0b1101 else x
        assert m[expected, x] == pytest.approx(1)


def test_unitary_gate_on_non_adjacent_qubits(rng):
    from scipy.stats import unitary_group

    u = unitary_group.rvs(4, random_state=7)
    qc = Circuit(3).unitary(u, [2, 0])   # q2 is the most significant factor of u
    # build the expected matrix explicitly: permute to (q2, q0, q1) ordering
    full = np.zeros((8, 8), complex)
    for x in range(8):
        q0, q1, q2 = x & 1, (x >> 1) & 1, (x >> 2) & 1
        col = 2 * q2 + q0
        for row in range(4):
            r2, r0 = row >> 1, row & 1
            y = (r2 << 2) | (q1 << 1) | r0
            full[y, x] += u[row, col]
    assert np.allclose(qc.to_matrix(), full)


def test_bell_and_ghz_states():
    sv = Statevector.from_circuit(Circuit(2).h(0).cx(0, 1))
    assert np.allclose(sv.data, [2 ** -0.5, 0, 0, 2 ** -0.5])
    from qforge.algorithms import ghz

    for n in range(2, 9):
        p = Statevector.from_circuit(ghz(n)).probabilities()
        assert p[0] == pytest.approx(0.5) and p[-1] == pytest.approx(0.5)
    assert ghz(8).depth() == 4  # H + log2(8) CNOT layers


def test_random_circuits_preserve_norm_and_match_their_unitary(rng):
    for _ in range(25):
        n = int(rng.integers(1, 6))
        qc = random_circuit(n, 30, rng)
        sv = Statevector.from_circuit(qc)
        assert sv.norm() == pytest.approx(1.0)
        assert np.allclose(qc.to_matrix()[:, 0], sv.data)


def test_inverse_undoes_circuit(rng):
    for _ in range(10):
        qc = random_circuit(4, 40, rng)
        qc.permutation(rng.permutation(4), [3, 1])
        qc.diagonal(np.exp(1j * rng.uniform(0, 6, 8)), [0, 1, 2])
        assert np.allclose((qc.copy().compose(qc.inverse())).to_matrix(), np.eye(16))


def test_controlled_composition_matches_controlled_unitary(rng):
    body = random_circuit(2, 15, rng, three_qubit=False)
    body.global_phase = 0.37
    u = body.to_matrix()
    qc = Circuit(3).compose(body, qubits=[1, 2], controls=[0])
    expected = Circuit(3).unitary(u, [2, 1], controls=[0]).to_matrix()
    assert np.allclose(qc.to_matrix(), expected)


def test_permutation_and_diagonal_gates():
    table = [3, 0, 1, 2]
    qc = Circuit(3).x(0).permutation(table, [0, 1], controls=[2])
    assert Statevector.from_circuit(qc).probabilities()[1] == pytest.approx(1)  # control off
    qc = Circuit(3).x(0).x(2).permutation(table, [0, 1], controls=[2])
    assert Statevector.from_circuit(qc).probabilities()[0b100] == pytest.approx(1)  # 1 -> 0
    d = np.exp(1j * np.arange(4))
    sv = Statevector.from_circuit(Circuit(2).h(0).h(1).diagonal(d, [0, 1]))
    assert np.allclose(sv.data, d / 2)


def test_marginal_probabilities_ordering():
    probs = np.zeros(8)
    probs[0b110] = 1.0   # q2=1, q1=1, q0=0
    assert np.argmax(marginal_probabilities(probs, [1, 2], 3)) == 0b11
    assert np.argmax(marginal_probabilities(probs, [0, 2], 3)) == 0b10
    assert np.argmax(marginal_probabilities(probs, [2, 0], 3)) == 0b01


def test_sampling_statistics():
    qc = Circuit(1, 1).ry(2 * np.arccos(np.sqrt(0.2)), 0).measure(0, 0)
    counts = StatevectorSimulator(seed=3).run(qc, shots=20_000).counts
    assert counts["1"] / 20_000 == pytest.approx(0.8, abs=0.01)


def test_measurement_bit_order_matches_qiskit():
    qc = Circuit(3, 3).x(0).measure([0, 1, 2], [0, 1, 2])
    assert StatevectorSimulator().run(qc, shots=10).counts == {"001": 10}


def test_mid_circuit_measurement_and_reset():
    qc = Circuit(2, 2).h(0).measure(0, 0).cx(0, 1).reset(0).measure(0, 1)
    branches = StatevectorSimulator().branches(qc)
    assert sorted(b.bitstring for b in branches) == ["00", "01"]
    for b in branches:
        assert b.probability == pytest.approx(0.5)
        assert b.state.probabilities()[(b.clbits[0] << 1)] == pytest.approx(1)  # q1 copied, q0 reset
    counts = StatevectorSimulator(seed=1).run(qc, shots=2000).counts
    assert set(counts) == {"00", "01"} and abs(counts["01"] - 1000) < 150


def test_drawing_is_stable():
    text = Circuit(3).h(0).cx(0, 2).rz(np.pi / 4, 1).draw()
    assert text.splitlines()[0].startswith("q0: ─H──●")
    assert "┼" in text and "⊕" in text and "RZ(π/4)" in text


def test_qasm_export_rejects_unsupported_ops():
    with pytest.raises(QasmExportError):
        Circuit(4).mcx([0, 1, 2], 3).to_qasm()
    assert "cu1" in Circuit(2).cp(0.5, 0, 1).to_qasm()


def test_depth_and_counts():
    qc = Circuit(3).h(0).h(1).cx(0, 1).cx(1, 2).x(0)
    assert qc.depth() == 3
    assert qc.count_ops() == {"h": 2, "cx": 2, "x": 1}
    assert qc.num_nonlocal_gates == 2
