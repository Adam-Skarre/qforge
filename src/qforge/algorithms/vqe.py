"""Variational quantum eigensolver (VQE): ansätze, gradients and shot-based estimation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from qforge.algorithms.hamiltonian_simulation import pauli_evolution
from qforge.chemistry.fermion import excitation_generator
from qforge.circuit import Circuit
from qforge.pauli import PauliSum, qubitwise_commuting_groups
from qforge.statevector import StatevectorSimulator

__all__ = [
    "VQE", "VQEResult", "uccsd_excitations", "uccsd_ansatz", "hardware_efficient_ansatz",
    "parameter_shift_gradient", "estimate_expectation",
]


# ---------------------------------------------------------------- ansätze
def uccsd_excitations(num_spin_orbitals: int, num_electrons: int) -> list[tuple[tuple, tuple]]:
    """Spin-conserving singles and doubles from the HF reference (spin orbital p has spin p % 2)."""
    occ = list(range(num_electrons))
    vir = list(range(num_electrons, num_spin_orbitals))
    ex = []
    for i in occ:
        for a in vir:
            if i % 2 == a % 2:
                ex.append(((i,), (a,)))
    for x, i in enumerate(occ):
        for j in occ[x + 1:]:
            for y, a in enumerate(vir):
                for b in vir[y + 1:]:
                    if sorted((i % 2, j % 2)) == sorted((a % 2, b % 2)):
                        ex.append(((i, j), (a, b)))
    return ex


def uccsd_ansatz(num_spin_orbitals: int, num_electrons: int) -> tuple[Callable[[np.ndarray], Circuit], int]:
    """Trotterised (disentangled) UCCSD on top of the Hartree–Fock determinant.

    Each excitation's generator θ(T - T†) is Jordan–Wigner mapped to a sum of
    mutually commuting Pauli strings with imaginary coefficients i·c_k, so
    exp(θ(T - T†)) = Π_k exp(-i (-θ c_k) P_k) exactly, one Pauli gadget each.
    """
    excitations = uccsd_excitations(num_spin_orbitals, num_electrons)
    generators = []
    for occ, vir in excitations:
        G = excitation_generator(occ, vir)
        generators.append([(p, c.imag) for p, c in G.terms.items()])

    def build(theta: np.ndarray) -> Circuit:
        qc = Circuit(num_spin_orbitals, name="UCCSD")
        for q in range(num_electrons):
            qc.x(q)
        for t, terms in zip(theta, generators, strict=True):
            for p, c in terms:
                pauli_evolution(qc, p, -t * c)
        return qc

    return build, len(excitations)


def hardware_efficient_ansatz(num_qubits: int, layers: int,
                              initial_bits: int = 0) -> tuple[Callable[[np.ndarray], Circuit], int]:
    """Layers of RY rotations and a linear CZ entangler; every parameter enters exactly once."""
    num_params = num_qubits * (layers + 1)

    def build(theta: np.ndarray) -> Circuit:
        qc = Circuit(num_qubits, name="HEA")
        for q in range(num_qubits):
            if (initial_bits >> q) & 1:
                qc.x(q)
        it = iter(theta)
        for layer in range(layers + 1):
            for q in range(num_qubits):
                qc.ry(next(it), q)
            if layer < layers:
                for q in range(num_qubits - 1):
                    qc.cz(q, q + 1)
        return qc

    return build, num_params


# --------------------------------------------------------------- gradients
def parameter_shift_gradient(cost: Callable[[np.ndarray], float], theta: np.ndarray,
                             shift: float = np.pi / 2) -> np.ndarray:
    """Exact gradient for circuits where each parameter enters one gate exp(-i θ G/2), G² = 1:

        ∂E/∂θ_k = [E(θ + s e_k) - E(θ - s e_k)] / (2 sin s)

    Unlike finite differences this is exact and works with hardware-estimated E.
    """
    theta = np.asarray(theta, float)
    grad = np.zeros_like(theta)
    for k in range(theta.size):
        e = np.zeros_like(theta)
        e[k] = shift
        grad[k] = (cost(theta + e) - cost(theta - e)) / (2 * np.sin(shift))
    return grad


# --------------------------------------------------------------- sampling
def estimate_expectation(circuit: Circuit, hamiltonian: PauliSum, shots: int,
                         seed: int | np.random.Generator | None = None) -> float:
    """Estimate <H> the way hardware would: rotate each qubit-wise-commuting group
    of Pauli terms into the Z basis and sample bitstrings (``shots`` per group)."""
    rng = np.random.default_rng(seed)
    sim = StatevectorSimulator()
    state = sim.statevector(circuit)
    total = sum(c.real for p, c in hamiltonian.terms.items() if p.weight == 0)
    n = circuit.num_qubits
    for group in qubitwise_commuting_groups(hamiltonian):
        basis: dict[int, str] = {}
        for p in group:
            basis.update(dict(p.ops))
        rot = Circuit(n)
        for q, letter in basis.items():
            if letter == "X":
                rot.h(q)
            elif letter == "Y":
                rot.sdg(q).h(q)
        probs = state.evolve(rot).probabilities()
        samples = rng.choice(probs.size, size=shots, p=probs / probs.sum())
        for p in group:
            mask = sum(1 << q for q in p.qubits)
            parity = np.array([bin(s & mask).count("1") & 1 for s in samples])
            total += hamiltonian.terms[p].real * float(np.mean(1 - 2 * parity))
    return float(total)


# ------------------------------------------------------------------- VQE
@dataclass
class VQEResult:
    energy: float
    parameters: np.ndarray
    num_evaluations: int
    history: list[float] = field(default_factory=list)
    circuit: Circuit | None = None


class VQE:
    """Minimise <ψ(θ)|H|ψ(θ)> with a classical optimiser (exact statevector energies)."""

    def __init__(self, hamiltonian: PauliSum, ansatz: Callable[[np.ndarray], Circuit], num_params: int,
                 optimizer: str = "BFGS", gradient: str | None = None):
        self.hamiltonian = hamiltonian
        self.ansatz = ansatz
        self.num_params = num_params
        self.optimizer = optimizer
        self.gradient = gradient
        self._sim = StatevectorSimulator()

    def energy(self, theta: np.ndarray) -> float:
        return self.hamiltonian.expectation(self._sim.statevector(self.ansatz(theta)).data)

    def run(self, initial: np.ndarray | None = None, tol: float = 1e-10) -> VQEResult:
        x0 = np.zeros(self.num_params) if initial is None else np.asarray(initial, float)
        history: list[float] = []

        def f(theta):
            e = self.energy(theta)
            history.append(e)
            return e

        jac = None
        if self.gradient == "parameter-shift":
            def jac(th):
                return parameter_shift_gradient(self.energy, th)
        res = minimize(f, x0, method=self.optimizer, jac=jac, tol=tol)
        return VQEResult(float(res.fun), res.x, len(history), history, self.ansatz(res.x))
