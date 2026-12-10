"""Pauli algebra and expectation values."""

import itertools

import numpy as np
import pytest
from conftest import random_circuit

from qforge import PauliString, PauliSum, Statevector
from qforge.algorithms.vqe import estimate_expectation
from qforge.pauli import qubitwise_commuting_groups

LETTERS = "IXYZ"


def test_single_qubit_products_match_matrices():
    for a, b in itertools.product("XYZ", repeat=2):
        pa, pb = PauliString.parse(f"{a}0"), PauliString.parse(f"{b}0")
        phase, prod = pa.compose(pb)
        assert np.allclose(pa.to_matrix(1) @ pb.to_matrix(1), phase * prod.to_matrix(1))


def test_random_string_products(rng):
    for _ in range(50):
        a = PauliString.from_label("".join(rng.choice(list(LETTERS), 4)))
        b = PauliString.from_label("".join(rng.choice(list(LETTERS), 4)))
        phase, c = a.compose(b)
        assert np.allclose(a.to_matrix(4) @ b.to_matrix(4), phase * c.to_matrix(4))
        assert a.commutes(b) == np.allclose(a.to_matrix(4) @ b.to_matrix(4), b.to_matrix(4) @ a.to_matrix(4))


def test_label_conventions():
    p = PauliString.from_label("XIZ")          # rightmost character = qubit 0
    assert p == PauliString.parse("Z0 X2")
    assert p.label(3) == "XIZ"


def test_apply_and_expectation_match_dense(rng):
    H = PauliSum.from_list([("XZY", 0.3), ("ZZI", -1.2), ("IIX", 0.5), ("III", 2.0), ("YYY", 0.1)])
    psi = Statevector.from_circuit(random_circuit(3, 25, rng)).data
    M = H.to_matrix(3)
    assert np.allclose(H.apply(psi), M @ psi)
    assert H.expectation(psi) == pytest.approx(np.real(psi.conj() @ M @ psi))


def test_sum_algebra():
    A = PauliSum.from_sparse([("X0", 1.0), ("Z1", 2.0)])
    B = PauliSum.from_sparse([("Y0", 1.0)])
    comm = (A * B - B * A).simplify()
    assert np.allclose(comm.to_matrix(2), A.to_matrix(2) @ B.to_matrix(2) - B.to_matrix(2) @ A.to_matrix(2))
    assert (A - A).simplify().terms == {}


def test_qubitwise_grouping_covers_all_terms():
    H = PauliSum.from_list([("XX", 1), ("XI", 1), ("ZZ", 1), ("IZ", 1), ("YY", 1), ("II", 3)])
    groups = qubitwise_commuting_groups(H)
    flat = [p for g in groups for p in g]
    assert len(flat) == 5 and len(groups) == 3
    for g in groups:
        assert all(a.qubitwise_commutes(b) for a in g for b in g)


def test_shot_based_estimate_converges(rng):
    H = PauliSum.from_list([("XZ", 0.7), ("YY", -0.4), ("ZI", 1.1), ("II", -0.3), ("XX", 0.25)])
    qc = random_circuit(2, 20, rng)
    exact = H.expectation(Statevector.from_circuit(qc).data)
    est = estimate_expectation(qc, H, shots=40_000, seed=11)
    assert est == pytest.approx(exact, abs=0.03)
