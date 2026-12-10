<div align="center">

# qforge

**Quantum algorithms from first principles.**

A quantum-computing toolkit written from scratch in NumPy: a statevector and density-matrix simulator, noise channels, Pauli algebra, and working implementations of the canonical quantum algorithms, from Deutsch–Jozsa to Shor's factoring, VQE molecular chemistry and QAOA.

[![CI](https://github.com/Adam-Skarre/qforge/actions/workflows/ci.yml/badge.svg)](https://github.com/Adam-Skarre/qforge/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-257de0)
![Tests](https://img.shields.io/badge/tests-365%20passing-00b894)
![Cross-checked](https://img.shields.io/badge/cross--checked%20against-Qiskit-6a4ce2)
![Lint](https://img.shields.io/badge/lint-ruff-f47230)
![License](https://img.shields.io/badge/license-MIT-666666)

<img src="docs/figures/h2_dissociation.png" width="92%" alt="H2 dissociation curve: Hartree–Fock, exact full CI and VQE energies versus bond length, with VQE matching full CI to 1e-14 hartree">

<sub>The H₂ bond-breaking curve, computed end to end by qforge: Gaussian integrals → Hartree–Fock → Jordan–Wigner → VQE.
VQE matches exact diagonalisation to ~10⁻¹⁴ Ha at every bond length, where Hartree–Fock fails as the bond breaks.</sub>

</div>

---

## Highlights

- **A simulator built from the ground up.** Simulating a circuit never forms a 2ⁿ×2ⁿ matrix. Gates act on strided views of the state tensor, controlled gates touch only the subspace where all their controls are |1⟩, and Shor's modular arithmetic runs as a vectorised basis permutation. The same kernels drive the density-matrix simulator, which treats ρ as a 2n-qubit vector.
- **Shor's algorithm that actually factors.** `qforge factor 91` runs quantum order finding on a **21-qubit** register and prints `91 = 7 × 13` in about a second. The output distribution and continued-fraction post-processing are visible at every step.
- **Quantum chemistry with no chemistry package.** STO-3G Gaussian integrals (Boys function), restricted Hartree–Fock, the MO transform, second quantisation, the Jordan–Wigner mapping, and a UCCSD ansatz built from Pauli-exponential gadgets. The integrals and Hartree–Fock energies reproduce the published textbook values for H₂ and HeH⁺.
- **Noise and error correction.** Kraus channels (depolarizing, amplitude/phase damping, bit/phase flip), a gate-level noise model, readout error, and an *exact* (not sampled) logical-error analysis of the repetition code and Shor's [[9,1,3]] code, including its pseudo-threshold.
- **Verified, not just demoed.** 365 tests. Each algorithm is checked against a closed-form prediction (Grover's sin²((2k+1)θ), the repetition code's 3p² − 2p³, Farhi's 0.6924 QAOA bound, Trotter error slopes of −1 and −2). The simulator is **differential-tested against IBM's Qiskit** on 200 random circuits through an OpenQASM 2 round trip.

## Algorithms

| Area | Algorithm | What it demonstrates | How it is validated |
|---|---|---|---|
| Oracles | Deutsch–Jozsa, Bernstein–Vazirani | one-query exponential/linear separations | exact outcomes on random balanced functions and secrets |
| | Simon's problem | hidden XOR-period via GF(2) linear algebra | oracle checked to be 2-to-1; secret recovered |
| Search | Grover + amplitude amplification | √N speed-up, optimal iteration count | matches sin²((2k+1)θ) to 10⁻⁹ for every k |
| | Quantum counting | QPE on the Grover operator estimates the number of solutions M | rounds to the true M |
| Fourier | QFT, inverse QFT, approximate QFT | O(n²) circuit for the DFT | equals the DFT matrix; AQFT error ≤ Σ dropped angles |
| | Quantum phase estimation | eigenphase read-out | exact for dyadic phases; ≥ 4/π² peak otherwise |
| Factoring | **Shor's algorithm** | order finding + continued fractions + gcd | factors 15, 21, 33, 35, 39, 51, 55, 91 |
| Chemistry | **VQE** (UCCSD and hardware-efficient ansätze) | H₂, HeH⁺, H₃⁺ ground states | equals full CI; textbook HF energies; anticommutation relations |
| | Parameter-shift gradients, shot-based estimation | what runs on real hardware | gradient = finite differences; estimator converges |
| Optimisation | **QAOA** for weighted MaxCut | depth-p ansatz, INTERP warm starts | gate-level circuit = fast path; ≥ 0.6924 at p = 1 |
| Dynamics | Trotter–Suzuki (1st/2nd order) | Hamiltonian simulation of a transverse-field Ising chain | error slopes −1 and −2 |
| Protocols | Teleportation, superdense coding, GHZ | mid-circuit measurement + classical feed-forward | fidelity 1 in **every** measurement branch |
| QEC | 3-qubit repetition, Shor [[9,1,3]] | coherent syndrome decoding | corrects all 27 single-qubit Paulis; 3p² − 2p³ exactly |

## Quick start

```bash
git clone https://github.com/Adam-Skarre/qforge.git && cd qforge
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # numpy + scipy at runtime; pytest, ruff, matplotlib, qiskit for development
pytest                           # 365 tests, ~10 s
```

```python
from qforge import Circuit, Statevector, StatevectorSimulator

bell = Circuit(2).h(0).cx(0, 1)
print(Statevector.from_circuit(bell))            # Statevector(0.707|00⟩ + 0.707|11⟩)

counts = StatevectorSimulator(seed=1).run(bell.copy().measure_all(), shots=1000).counts
print(counts)                                    # {'00': 507, '11': 493}
```

```python
from qforge.algorithms import shor_factor, grover_search
from qforge.algorithms.vqe import VQE, uccsd_ansatz
from qforge.chemistry import h2

print(shor_factor(35, seed=1).factors)           # (5, 7)
print(grover_search([77], 8).success_probability)  # 0.9999...

mol = h2(0.7414)                                 # bond length in ångström
ansatz, n_params = uccsd_ansatz(mol.num_spin_orbitals, mol.num_electrons)
print(VQE(mol.qubit_hamiltonian, ansatz, n_params).run().energy, mol.fci_energy())
# -1.13727017483 -1.13727017483
```

### Command line

Every number below is real output.

```text
$ qforge factor 91
  a = 76  measured [4096, 0, 0, 12288, 13655, 9557] -> order r = 12  [success]
91 = 7 × 13
  21 qubits (14 counting + 7 work), 141 gates, 0.99 s

$ qforge h2 --bond 2.0
H2 / STO-3G at 2.0 Å  (15 Pauli terms on 4 qubits)
  Hartree–Fock     -0.783793 Ha
  VQE (UCCSD)      -0.948641 Ha   (176 energy evaluations)
  exact (FCI)      -0.948641 Ha
  |VQE - FCI|      1.25e-14 Ha  (chemical accuracy: 1.6e-03)

$ qforge maxcut --nodes 12 --depth 4
random 3-regular graph: 12 nodes, 18 edges
  p = 1:  <C>/C_max = 0.7790   P(max cut) = 0.049
  p = 2:  <C>/C_max = 0.8524   P(max cut) = 0.135
  p = 3:  <C>/C_max = 0.8925   P(max cut) = 0.265
  p = 4:  <C>/C_max = 0.9232   P(max cut) = 0.445

$ qforge draw teleport
q0: ──────────●────────H─────M──
              │
q1: ─H──●─────⊕────────M────────
        │
q2: ────⊕──X[c1=1]──Z[c0=1]─────
```

## Results

All figures are regenerated from scratch by [`examples/make_figures.py`](examples/make_figures.py). Nothing is hard-coded.

**Shor's algorithm.** The 10-qubit counting register after order finding for a = 2, N = 21. Probability concentrates at m ≈ (k/r)·2¹⁰. Continued fractions turn any peak into a candidate for r = 6, and gcd(2³ ± 1, 21) gives the factors 7 and 3.

<img src="docs/figures/shor.png" alt="Shor order-finding output distribution with six peaks at multiples of 1024/6">

**Grover search.** Simulated success probability lies exactly on the closed-form curve sin²((2k+1)θ). The right panel runs the same circuit through the density-matrix simulator under depolarizing noise, which damps the amplitude-amplification oscillation toward the 1/N floor.

<img src="docs/figures/grover.png" alt="Grover success probability versus iterations, noiseless and under several depolarizing noise strengths">

**QAOA for MaxCut.** On the left, the depth-1 energy landscape of a random 3-regular graph. On the right, deeper circuits warm-started with INTERP push the approximation ratio past 0.96 and raise the probability of sampling an optimal cut from 4 % to 64 %.

<img src="docs/figures/qaoa.png" alt="QAOA p=1 landscape heatmap and approximation ratio versus depth">

<table><tr>
<td width="50%"><img src="docs/figures/qec.png" alt="Logical versus physical error for the repetition and Shor codes"></td>
<td width="50%"><img src="docs/figures/trotter.png" alt="Trotter error versus number of steps, first and second order"></td>
</tr><tr>
<td><b>Error correction.</b> This is an exact density-matrix calculation, not Monte Carlo. Shor's code suppresses errors quadratically and beats an unencoded qubit below a pseudo-threshold of p ≈ 0.085. The bit-flip-only repetition code is <i>worse</i> than no code under depolarizing noise, because it cannot see phase errors.</td>
<td><b>Hamiltonian simulation.</b> First- and second-order product formulas for an 8-spin Ising chain converge with the textbook slopes, −0.96 and −2.01.</td>
</tr></table>

## Validation

Correctness claims are backed by tests, not screenshots:

| Check | Reference |
|---|---|
| 200 random circuits (all gate types, 1–6 qubits) give the same statevector as Qiskit | `tests/test_qiskit_crosscheck.py` |
| H₂ STO-3G integrals S₁₂ = 0.6593, T₁₁ = 0.7600, (11\|11) = 0.7746, … | Szabo & Ostlund, *Modern Quantum Chemistry*, ch. 3 |
| H₂ at 1.4 bohr: E(HF) = −1.1167, E(FCI) = −1.1373 Ha | Szabo & Ostlund, ch. 3–4 |
| HeH⁺ at 1.4632 bohr: E(HF) = −2.860662 Ha (agrees to 4 × 10⁻⁶) | Szabo & Ostlund, Appendix B |
| {a_p, a_q†} = δ_pq for the Jordan–Wigner operators; H commutes with N | `tests/test_chemistry_vqe.py` |
| QFT = DFT matrix for 1–7 qubits | `tests/test_algorithms.py` |
| Grover success = sin²((2k+1)θ); repetition code logical error = 3p² − 2p³ | closed form |
| QAOA p = 1 ratio ≥ 0.6924 on 3-regular graphs | Farhi, Goldstone & Gutmann (2014) |
| Pauli-gadget circuits equal `scipy.linalg.expm(-iθP)` | `tests/test_qaoa_qec_trotter.py` |
| Shor code recovers the input after every single-qubit X, Y, Z error (27 cases) | `tests/test_qaoa_qec_trotter.py` |

## How it works

<details>
<summary><b>Conventions</b></summary>

Basis states are little-endian: qubit 0 is the least significant bit of the index, the same as Qiskit. Gate matrices use the textbook convention, where the first listed qubit is the most significant tensor factor. So `Circuit.unitary(U, [a, b])` applies `U` with `a` as its high bit. Measurement bitstrings print classical bit 0 on the right.
</details>

<details>
<summary><b>Simulator kernels</b> (<code>src/qforge/_kernels.py</code>)</summary>

The state is a tensor of shape `(2,)*n`. Before a gate is applied, every run of untouched qubit axes is merged into one axis, so a k-qubit gate always sees at most 2k + 1 axes. Indexing the control axes at 1 yields a *view* of the controlled subspace, and the gate is applied to that view in place:

- **diagonal gates** (Z, S, T, RZ, CP, …) scale the two half-slices,
- **anti-diagonal gates** (X, Y) swap them,
- **dense single-qubit gates** use a batched 2×2 `matmul`,
- **multi-qubit gates** contract with `tensordot`.

Basis permutations (reversible arithmetic) and diagonal oracles are vectorised index maps. The density-matrix simulator calls the same functions on a 2n-qubit tensor: U on the row qubits, U* on the column qubits.

Measured on an Apple M2 Pro, this runs at 0.9–2.3× the speed of Qiskit's NumPy-based `Statevector` across 8–22 qubits ([`benchmarks/`](benchmarks/benchmark.py)).
</details>

<details>
<summary><b>Pauli algebra</b> (<code>src/qforge/pauli.py</code>)</summary>

A Pauli string is i^{n_Y} X^x Z^z for bit masks x and z, so P|b⟩ = i^{n_Y}(−1)^{popcount(b∧z)}|b⊕x⟩. Expectation values and Hamiltonian–vector products are therefore O(terms · 2ⁿ) with no matrices. Products of Pauli sums (needed for Jordan–Wigner) track phases exactly. Terms are grouped into qubit-wise-commuting sets for shot-based estimation.
</details>

<details>
<summary><b>Chemistry pipeline</b> (<code>src/qforge/chemistry/</code>)</summary>

1. **Integrals.** Closed-form overlap, kinetic, nuclear-attraction and electron-repulsion integrals over contracted 1s Gaussians, with the Boys function F₀. ERIs use the 8-fold permutational symmetry.
2. **RHF.** Roothaan–Hall SCF with symmetric orthogonalisation.
3. **MO transform.** h_pq and (pq|rs) are transformed with one `einsum`, then expanded to spin orbitals.
4. **Second quantisation.** H = Σ h_pq a†_p a_q + ½ Σ ⟨pq|rs⟩ a†_p a†_q a_s a_r, mapped with Jordan–Wigner (15 Pauli terms for H₂, 66 for H₃⁺).
5. **UCCSD.** Each excitation generator θ(T − T†) maps to commuting Pauli strings, so its exponential is an exact product of Pauli gadgets: basis change, CNOT ladder, RZ.
</details>

<details>
<summary><b>An honest note on Shor's algorithm</b></summary>

The controlled modular multipliers U^(2^k): |y⟩ → |a^(2^k)·y mod N⟩ are applied as exact controlled *permutation* gates rather than decomposed into one- and two-qubit gates. Textbooks and most simulators make the same "oracle-level" choice. A full gate-level decomposition, such as Beauregard's QFT-adder construction, would need about n + 2 more ancilla qubits and turn the 21-qubit simulation of N = 91 into a ~30-qubit one. Everything else is the real algorithm: the superposition, the phase kickback, the inverse QFT, sampling, and classical post-processing.
</details>

## Project layout

```
src/qforge/
├── circuit.py          Circuit builder, inverse/compose/control, depth & gate counts
├── _kernels.py         strided-view gate kernels, permutation & diagonal kernels
├── statevector.py      Statevector, sampling, mid-circuit measurement, branch enumeration
├── density.py          density-matrix simulator, partial trace, fidelity
├── noise.py            Kraus channels and noise models
├── pauli.py            Pauli strings / sums, bit-mask expectation values, grouping
├── drawing.py, qasm.py Unicode diagrams, OpenQASM 2 export
├── cli.py              `qforge factor | grover | h2 | maxcut | draw`
├── algorithms/         qft, phase_estimation, grover, shor, oracles, vqe, qaoa,
│                       hamiltonian_simulation, error_correction, protocols
└── chemistry/          integrals (STO-3G), scf (RHF), fermion (Jordan–Wigner), molecule
tests/                  365 tests, including the Qiskit differential suite
examples/               make_figures.py: regenerates every figure in this README
benchmarks/             benchmark.py: throughput against Qiskit's Statevector
```

## Development

```bash
make test        # pytest
make lint        # ruff
make figures     # regenerate docs/figures (~1.5 min)
make bench       # simulator benchmark
```

## References

- M. A. Nielsen & I. L. Chuang, *Quantum Computation and Quantum Information* (Cambridge, 2010)
- A. Szabo & N. S. Ostlund, *Modern Quantum Chemistry* (Dover, 1996)
- P. W. Shor, "Polynomial-time algorithms for prime factorization and discrete logarithms on a quantum computer," *SIAM J. Comput.* 26, 1484 (1997)
- L. K. Grover, "A fast quantum mechanical algorithm for database search," *STOC* (1996)
- G. Brassard, P. Høyer & A. Tapp, "Quantum counting," *ICALP* (1998)
- A. Peruzzo *et al.*, "A variational eigenvalue solver on a photonic quantum processor," *Nat. Commun.* 5, 4213 (2014)
- E. Farhi, J. Goldstone & S. Gutmann, "A quantum approximate optimization algorithm," arXiv:1411.4028 (2014)
- L. Zhou *et al.*, "Quantum approximate optimization algorithm: performance, mechanism, and implementation on near-term devices," *Phys. Rev. X* 10, 021067 (2020)
- P. W. Shor, "Scheme for reducing decoherence in quantum computer memory," *Phys. Rev. A* 52, R2493 (1995)

## License

MIT. See [LICENSE](LICENSE).
