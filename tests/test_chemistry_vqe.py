"""Quantum chemistry from first principles, validated against published values.

Reference numbers are from Szabo & Ostlund, *Modern Quantum Chemistry*
(Dover, 1996): the worked H2 / STO-3G example at R = 1.4 bohr (chapters 3
and 4) and the HeH+ SCF program output at R = 1.4632 bohr (Appendix B).
"""

import numpy as np
import pytest

from qforge.algorithms.vqe import (
    VQE,
    hardware_efficient_ansatz,
    parameter_shift_gradient,
    uccsd_ansatz,
    uccsd_excitations,
)
from qforge.chemistry import annihilation, creation, h2, h3_plus, heh_plus, number_operator
from qforge.chemistry.integrals import (
    ANGSTROM_TO_BOHR,
    eri_tensor,
    kinetic_matrix,
    nuclear_matrix,
    overlap_matrix,
)
from qforge.pauli import PauliSum

R_SZABO = 1.4 / ANGSTROM_TO_BOHR  # 1.4 bohr in ångström


@pytest.fixture(scope="module")
def h2_szabo():
    return h2(R_SZABO)


def test_sto3g_integrals_match_szabo_ostlund(h2_szabo):
    b = h2_szabo.basis
    S, T = overlap_matrix(b), kinetic_matrix(b)
    Hcore = T + nuclear_matrix(b, h2_szabo.nuclei)
    g = eri_tensor(b)
    assert S[0, 1] == pytest.approx(0.6593, abs=1e-4)
    assert T[0, 0] == pytest.approx(0.7600, abs=1e-4)
    assert T[0, 1] == pytest.approx(0.2365, abs=1e-4)
    assert Hcore[0, 0] == pytest.approx(-1.1204, abs=1e-4)
    assert Hcore[0, 1] == pytest.approx(-0.9584, abs=1e-4)
    assert g[0, 0, 0, 0] == pytest.approx(0.7746, abs=1e-4)
    assert g[0, 0, 1, 1] == pytest.approx(0.5697, abs=1e-4)
    assert g[1, 0, 0, 0] == pytest.approx(0.4441, abs=1e-4)
    assert g[1, 0, 1, 0] == pytest.approx(0.2970, abs=1e-4)


def test_eri_symmetry(h2_szabo):
    g = eri_tensor(h3_plus().basis)
    assert np.allclose(g, g.transpose(1, 0, 2, 3))
    assert np.allclose(g, g.transpose(2, 3, 0, 1))


def test_hartree_fock_h2(h2_szabo):
    hf = h2_szabo.hartree_fock
    assert hf.energy == pytest.approx(-1.1167, abs=1e-4)
    assert hf.orbital_energies == pytest.approx([-0.578, 0.670], abs=1e-3)


def test_hartree_fock_heh_plus():
    hf = heh_plus(1.4632 / ANGSTROM_TO_BOHR).hartree_fock
    assert hf.electronic_energy == pytest.approx(-4.227529, abs=1e-5)
    assert hf.energy == pytest.approx(-2.860662, abs=1e-5)


def test_full_ci_h2(h2_szabo):
    # minimal-basis H2 correlation energy: -0.0206 hartree
    assert h2_szabo.fci_energy() == pytest.approx(-1.1373, abs=1e-4)
    assert h2_szabo.fci_energy() - h2_szabo.hartree_fock.energy == pytest.approx(-0.0206, abs=1e-4)


def test_hf_determinant_energy_equals_scf_energy(h2_szabo):
    H = h2_szabo.qubit_hamiltonian
    psi = np.zeros(16)
    psi[h2_szabo.hf_bitstring] = 1
    assert H.expectation(psi) == pytest.approx(h2_szabo.hartree_fock.energy, abs=1e-10)


def test_jordan_wigner_anticommutation():
    m = 4
    for p in range(m):
        for q in range(m):
            ac = (annihilation(p) * creation(q) + creation(q) * annihilation(p)).simplify()
            expected = PauliSum.identity(1.0) if p == q else PauliSum()
            assert np.allclose(ac.to_matrix(m), expected.to_matrix(m))
            aa = (annihilation(p) * annihilation(q) + annihilation(q) * annihilation(p)).simplify()
            assert np.allclose(aa.to_matrix(m), 0)


def test_hamiltonian_conserves_particle_number(h2_szabo):
    H = h2_szabo.qubit_hamiltonian.to_matrix(4)
    N = number_operator(4).to_matrix(4)
    assert np.allclose(H @ N, N @ H)
    assert np.allclose(H, H.conj().T)


def test_uccsd_excitation_counts():
    assert len(uccsd_excitations(4, 2)) == 3     # 2 singles + 1 double
    assert len(uccsd_excitations(6, 2)) == 8     # 4 singles + 4 doubles


@pytest.mark.parametrize("bond", [0.5, 0.7414, 1.5, 2.5])
def test_vqe_uccsd_reaches_fci_for_h2(bond):
    mol = h2(bond)
    build, k = uccsd_ansatz(4, 2)
    res = VQE(mol.qubit_hamiltonian, build, k).run()
    assert res.energy == pytest.approx(mol.fci_energy(), abs=1e-6)


def test_vqe_uccsd_h3_plus_within_chemical_accuracy():
    mol = h3_plus()
    build, k = uccsd_ansatz(mol.num_spin_orbitals, mol.num_electrons)
    res = VQE(mol.qubit_hamiltonian, build, k).run()
    assert abs(res.energy - mol.fci_energy()) < 1.6e-3
    assert res.energy < mol.hartree_fock.energy


def test_parameter_shift_matches_finite_differences(h2_szabo):
    H = h2_szabo.qubit_hamiltonian
    build, k = hardware_efficient_ansatz(4, 2, initial_bits=0b0011)
    vqe = VQE(H, build, k)
    theta = np.random.default_rng(0).uniform(-1, 1, k)
    ps = parameter_shift_gradient(vqe.energy, theta)
    eps = 1e-6
    fd = np.array([(vqe.energy(theta + eps * e) - vqe.energy(theta - eps * e)) / (2 * eps)
                   for e in np.eye(k)])
    assert np.allclose(ps, fd, atol=1e-7)


def test_hardware_efficient_vqe_with_parameter_shift(h2_szabo):
    build, k = hardware_efficient_ansatz(4, 2, initial_bits=0b0011)
    res = VQE(h2_szabo.qubit_hamiltonian, build, k, gradient="parameter-shift").run(
        initial=np.random.default_rng(1).normal(scale=0.1, size=k))
    assert res.energy == pytest.approx(h2_szabo.fci_energy(), abs=1e-4)
