"""Textbook algorithms checked against closed-form predictions."""

import math

import numpy as np
import pytest

from qforge import Circuit, Statevector
from qforge.algorithms import (
    bernstein_vazirani,
    boolean_oracle,
    deutsch_jozsa,
    dft_matrix,
    estimate_phase,
    grover_circuit,
    grover_search,
    inverse_qft,
    optimal_iterations,
    qft,
    quantum_counting,
    simon,
    simon_oracle,
    success_probability,
    superdense_coding,
    teleport,
)
from qforge.algorithms.shor import (
    classical_order,
    continued_fraction_candidates,
    find_order,
    order_finding_circuit,
    shor_factor,
)

# ------------------------------------------------------------------ QFT / QPE


@pytest.mark.parametrize("m", range(1, 8))
def test_qft_is_the_dft(m):
    assert np.allclose(qft(m).to_matrix(), dft_matrix(m))
    assert np.allclose(inverse_qft(m).to_matrix(), dft_matrix(m).conj().T)


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_approximate_qft_error_is_bounded_by_dropped_angles(degree):
    m = 8
    err = np.linalg.norm(qft(m, approximation_degree=degree).to_matrix() - dft_matrix(m), 2)
    # each dropped controlled rotation CP(θ) moves the unitary by |e^{iθ} - 1| <= θ
    bound = sum((m - d) * np.pi / 2 ** d for d in range(m - degree, m))
    assert 0 < err <= bound
    assert qft(m, approximation_degree=degree).size < qft(m).size


@pytest.mark.parametrize("phase", [0.0, 0.125, 0.3125, 0.5, 0.71875])
def test_qpe_exact_for_dyadic_phases(phase):
    u = np.diag([1, np.exp(2j * np.pi * phase)])
    est = estimate_phase(u, 5, Circuit(1).x(0))
    assert est.phase == pytest.approx(phase)
    assert est.probability == pytest.approx(1.0)


def test_qpe_concentrates_for_non_dyadic_phase():
    est = estimate_phase(np.diag([1, np.exp(2j * np.pi / 3)]), 6, Circuit(1).x(0))
    assert abs(est.phase - 1 / 3) <= 1 / 64
    assert est.probability > 4 / np.pi ** 2  # textbook lower bound for the closest estimate


# ------------------------------------------------------------- oracle problems


@pytest.mark.parametrize("n", [1, 3, 5])
def test_deutsch_jozsa(n):
    rng = np.random.default_rng(n)
    assert deutsch_jozsa(boolean_oracle(lambda x: 0, n), n) == "constant"
    assert deutsch_jozsa(boolean_oracle(lambda x: 1, n), n) == "constant"
    for _ in range(3):
        table = np.zeros(2 ** n, int)
        table[rng.choice(2 ** n, 2 ** (n - 1), replace=False)] = 1
        assert deutsch_jozsa(boolean_oracle(table, n), n) == "balanced"


@pytest.mark.parametrize("secret", [0, 1, 0b1011, 0b111111, 0b100101])
def test_bernstein_vazirani_recovers_secret_in_one_query(secret):
    assert bernstein_vazirani(secret, 6) == secret


@pytest.mark.parametrize("secret", [0b1, 0b110, 0b1011, 0b10101])
def test_simon_finds_hidden_period(secret):
    n = 5
    oracle = simon_oracle(secret, n)
    # the oracle really is 2-to-1 with period s
    outputs = {}
    for x in range(2 ** n):
        prep = Circuit(2 * n)
        for q in range(n):
            if (x >> q) & 1:
                prep.x(q)
        y = int(np.argmax(Statevector.from_circuit(prep.compose(oracle)).probabilities())) >> n
        outputs.setdefault(y, set()).add(x)
    assert all(len(v) == 2 and (min(v) ^ max(v)) == secret for v in outputs.values())
    assert simon(oracle, n, seed=secret).secret == secret


# ------------------------------------------------------------------- Grover


@pytest.mark.parametrize("n,marked", [(3, [5]), (5, [3, 17]), (8, [200]), (10, [1, 2, 3, 900])])
def test_grover_matches_closed_form(n, marked):
    N, M = 2 ** n, len(marked)
    for k in range(optimal_iterations(N, M) + 2):
        sv = Statevector.from_circuit(grover_circuit(marked, n, k, measure=False))
        assert sv.probabilities()[marked].sum() == pytest.approx(success_probability(N, M, k), abs=1e-9)


def test_grover_finds_marked_item():
    res = grover_search([0b1011001], 7, seed=5)
    assert res.found and res.top_result == 0b1011001
    assert res.iterations == optimal_iterations(128, 1) == 8
    assert res.success_probability > 0.99


@pytest.mark.parametrize("marked", [[3], [1, 7, 9], list(range(8))])
def test_quantum_counting(marked):
    res = quantum_counting(marked, 5, num_counting=7)
    assert round(res.estimate) == len(marked)


# --------------------------------------------------------------------- Shor


def test_continued_fractions():
    # 1/6 ≈ 171/1024 → convergents 1/5, 1/6
    assert 6 in continued_fraction_candidates(171, 10, 21)
    assert continued_fraction_candidates(0, 10, 21) == []


def test_order_finding_distribution_peaks_at_multiples_of_2t_over_r():
    a, N = 7, 15
    qc = order_finding_circuit(a, N)
    t = qc.num_qubits - 4
    dist = Statevector.from_circuit(qc).probabilities(list(range(t)))
    r = classical_order(a, N)
    peaks = {k * 2 ** t // r for k in range(r)}
    assert set(np.flatnonzero(dist > 1e-9)) == peaks
    assert np.allclose(dist[list(peaks)], 1 / r)


@pytest.mark.parametrize("a,N", [(2, 15), (7, 15), (2, 21), (5, 21), (3, 35), (2, 33)])
def test_order_finding_recovers_true_order(a, N):
    r, _, _ = find_order(a, N, shots=12, seed=a * N)
    assert r == classical_order(a, N)


@pytest.mark.parametrize("N", [15, 21, 33, 35, 39, 51, 55])
def test_shor_factors(N):
    res = shor_factor(N, seed=N)
    assert res.success
    p, q = res.factors
    assert p * q == N and 1 < p < N
    assert res.attempts[-1].note == "success"


def test_shor_classical_shortcuts():
    assert shor_factor(22).classical_shortcut == "N is even"
    assert shor_factor(49).factors == (7, 7)


# ---------------------------------------------------------------- protocols


@pytest.mark.parametrize("theta,phi", [(0.0, 0.0), (np.pi, 0.0), (1.1, 0.7), (2.5, -2.0)])
def test_teleportation_is_exact_in_every_branch(theta, phi):
    target, branches = teleport(theta, phi)
    assert len(branches) == 4
    assert sum(b.probability for b in branches) == pytest.approx(1.0)
    for b in branches:
        rho_bob = b.state.reduced_density_matrix([2])
        assert np.real(target.data.conj() @ rho_bob @ target.data) == pytest.approx(1.0)


def test_superdense_coding():
    assert [superdense_coding(b) for b in range(4)] == [0, 1, 2, 3]


def test_grover_iteration_count_formula():
    for N in (4, 16, 1024, 2 ** 20):
        assert optimal_iterations(N, 1) == math.floor(math.pi / 4 / math.asin(1 / math.sqrt(N)))
