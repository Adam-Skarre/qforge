"""QAOA, quantum error correction and Hamiltonian simulation."""

import itertools

import numpy as np
import pytest

from qforge import Circuit, PauliString, Statevector, StatevectorSimulator
from qforge.algorithms.error_correction import (
    average_logical_infidelity,
    logical_error_rate_bit_flip,
    shor_decoder,
    shor_encoder,
)
from qforge.algorithms.hamiltonian_simulation import (
    pauli_evolution,
    transverse_field_ising,
    trotter_error,
)
from qforge.algorithms.qaoa import (
    Graph,
    brute_force_maxcut,
    cut_values,
    interp_schedule,
    maxcut_hamiltonian,
    optimize_qaoa,
    qaoa_circuit,
    qaoa_statevector,
    random_regular_graph,
)

# --------------------------------------------------------------------- QAOA


def test_random_regular_graph_is_simple_and_regular():
    g = random_regular_graph(12, 3, seed=1)
    deg = np.zeros(12, int)
    for a, b, _ in g.edges:
        assert a != b
        deg[a] += 1
        deg[b] += 1
    assert np.all(deg == 3) and len(set((a, b) for a, b, _ in g.edges)) == 18


def test_cut_values_match_hamiltonian_diagonal():
    g = Graph.from_edges(4, [(0, 1, 1.0), (1, 2, 2.5), (2, 3, 1.0), (0, 3, 0.5)])
    assert np.allclose(np.diag(maxcut_hamiltonian(g).to_matrix(4)).real, cut_values(g))
    assert brute_force_maxcut(g)[0] == pytest.approx(5.0)


def test_gate_level_circuit_equals_fast_path():
    g = random_regular_graph(8, 3, seed=3)
    gam, bet = [0.2, 1.1, -0.4], [0.7, 0.1, 0.3]
    psi_gates = StatevectorSimulator().statevector(qaoa_circuit(g, gam, bet)).data
    assert np.allclose(psi_gates, qaoa_statevector(g, gam, bet))  # including global phase


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_p1_beats_farhi_bound_on_3_regular_graphs(seed):
    g = random_regular_graph(10, 3, seed=seed)
    res = optimize_qaoa(g, 1, restarts=10, seed=seed)
    assert res.approximation_ratio >= 0.6924


def test_deeper_qaoa_improves_monotonically():
    g = random_regular_graph(10, 3, seed=7)
    ratios = [r.approximation_ratio for r in interp_schedule(g, 4, seed=0)]
    assert all(b >= a - 1e-6 for a, b in itertools.pairwise(ratios))
    assert ratios[-1] > 0.9


# ----------------------------------------------------------- error correction


@pytest.mark.parametrize("p", [0.0, 0.01, 0.1, 0.25, 0.5])
def test_repetition_code_matches_analytic_logical_error(p):
    assert logical_error_rate_bit_flip(p) == pytest.approx(3 * p ** 2 - 2 * p ** 3, abs=1e-12)


@pytest.mark.parametrize("qubit", range(9))
@pytest.mark.parametrize("error", ["x", "y", "z"])
def test_shor_code_corrects_any_single_qubit_pauli(qubit, error):
    psi = Statevector.from_circuit(Circuit(1).ry(1.3, 0).p(0.4, 0))
    qc = Circuit(9).ry(1.3, 0).p(0.4, 0)
    qc.compose(shor_encoder())
    getattr(qc, error)(qubit)
    qc.compose(shor_decoder())
    out = Statevector.from_circuit(qc)
    assert np.real(psi.data.conj() @ out.reduced_density_matrix([0]) @ psi.data) == pytest.approx(1.0)


def test_shor_code_suppresses_errors_below_pseudothreshold():
    for p in (1e-3, 1e-2):
        logical = average_logical_infidelity("shor9", p)
        assert logical < 2 * p / 3                      # beats an unencoded qubit
        assert logical < 40 * p ** 2                    # quadratic suppression
    assert average_logical_infidelity("shor9", 0.2) > 2 * 0.2 / 3   # above threshold it hurts


# ---------------------------------------------------- Hamiltonian simulation


@pytest.mark.parametrize("label", ["X0", "Y1", "Z0 Z2", "X0 Y1 Z2", "Y0 Y1 X2"])
def test_pauli_gadget_is_exact_exponential(label):
    from scipy.linalg import expm

    P = PauliString.parse(label)
    qc = pauli_evolution(Circuit(3), P, 0.37)
    assert np.allclose(qc.to_matrix(), expm(-1j * 0.37 * P.to_matrix(3)))


def test_trotter_error_scaling():
    H = transverse_field_ising(6, J=1.0, h=0.7)
    psi0 = Statevector.zero(6)
    e1 = [trotter_error(H, 1.0, s, 1, psi0) for s in (8, 16, 32)]
    e2 = [trotter_error(H, 1.0, s, 2, psi0) for s in (8, 16, 32)]
    slope1 = np.polyfit(np.log([8, 16, 32]), np.log(e1), 1)[0]
    slope2 = np.polyfit(np.log([8, 16, 32]), np.log(e2), 1)[0]
    assert slope1 == pytest.approx(-1, abs=0.1)
    assert slope2 == pytest.approx(-2, abs=0.1)
