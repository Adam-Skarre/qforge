"""Statevector simulation: exact amplitudes, sampling, mid-circuit measurement."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from qforge import _kernels as K
from qforge.circuit import Circuit, Instruction

__all__ = ["Statevector", "StatevectorSimulator", "Result", "Branch", "evolve"]


def apply_instruction(psi: np.ndarray, ins: Instruction, n: int) -> np.ndarray:
    """Apply one unitary instruction to a state tensor of shape (2,)*n + batch."""
    if ins.matrix is not None:
        return K.apply_unitary(psi, ins.matrix, ins.targets, ins.controls, n)
    if ins.table is not None:
        return K.apply_permutation(psi, ins.table, ins.targets, ins.controls, n)
    if ins.diagonal is not None:
        return K.apply_diagonal(psi, ins.diagonal, ins.targets, ins.controls, n)
    if ins.name == "barrier":
        return psi
    raise ValueError(f"{ins.name!r} is not a unitary instruction")


def evolve(psi: np.ndarray, circuit: Circuit, n: int) -> np.ndarray:
    """Apply every (unitary) instruction of ``circuit`` to ``psi`` in place where possible."""
    for ins in circuit.instructions:
        psi = apply_instruction(psi, ins, n)
    if circuit.global_phase:
        psi *= np.exp(1j * circuit.global_phase)
    return psi


class Statevector:
    """An n-qubit pure state with little-endian basis ordering."""

    def __init__(self, data: Sequence[complex] | np.ndarray):
        arr = np.asarray(data, dtype=np.complex128).ravel().copy()
        n = int(round(np.log2(arr.size)))
        if arr.size != 1 << n:
            raise ValueError("statevector length must be a power of two")
        self.data = arr
        self.num_qubits = n

    @classmethod
    def zero(cls, num_qubits: int) -> Statevector:
        return cls.basis(0, num_qubits)

    @classmethod
    def basis(cls, index: int | str, num_qubits: int | None = None) -> Statevector:
        if isinstance(index, str):
            num_qubits = len(index)
            index = int(index, 2)
        assert num_qubits is not None
        v = np.zeros(1 << num_qubits, dtype=np.complex128)
        v[index] = 1.0
        return cls(v)

    @classmethod
    def from_circuit(cls, circuit: Circuit) -> Statevector:
        return StatevectorSimulator().statevector(circuit)

    def evolve(self, circuit: Circuit) -> Statevector:
        return StatevectorSimulator().statevector(circuit, initial=self)

    # ----------------------------------------------------------- queries
    def probabilities(self, qubits: Sequence[int] | None = None) -> np.ndarray:
        p = np.abs(self.data) ** 2
        if qubits is None:
            return p
        return K.marginal_probabilities(p, list(qubits), self.num_qubits)

    def probabilities_dict(self, qubits: Sequence[int] | None = None, tol: float = 1e-12) -> dict[str, float]:
        p = self.probabilities(qubits)
        width = self.num_qubits if qubits is None else len(qubits)
        return {format(i, f"0{width}b"): float(v) for i, v in enumerate(p) if v > tol}

    def expectation(self, operator) -> float:
        """<psi|O|psi> for a :class:`~qforge.pauli.PauliSum` (or anything with ``expectation``)."""
        return operator.expectation(self.data)

    def inner(self, other: Statevector) -> complex:
        return complex(np.vdot(self.data, other.data))

    def fidelity(self, other: Statevector) -> float:
        return abs(self.inner(other)) ** 2

    def equiv(self, other: Statevector, atol: float = 1e-9) -> bool:
        """Equal up to a global phase."""
        return abs(abs(self.inner(other)) - 1.0) < atol and np.isclose(self.norm(), 1.0)

    def norm(self) -> float:
        return float(np.linalg.norm(self.data))

    def reduced_density_matrix(self, keep: Sequence[int]) -> np.ndarray:
        """Partial trace onto ``keep`` (``keep[0]`` = least significant qubit of the result)."""
        n = self.num_qubits
        t = self.data.reshape((2,) * n)
        keep_axes = [n - 1 - q for q in reversed(list(keep))]
        other = [a for a in range(n) if a not in keep_axes]
        m = np.transpose(t, keep_axes + other).reshape(1 << len(keep), -1)
        return m @ m.conj().T

    def sample_counts(self, shots: int, qubits: Sequence[int] | None = None,
                      seed: int | np.random.Generator | None = None) -> dict[str, int]:
        rng = np.random.default_rng(seed)
        qubits = list(range(self.num_qubits)) if qubits is None else list(qubits)
        p = self.probabilities(qubits)
        p = p / p.sum()
        outcomes = rng.choice(p.size, size=shots, p=p)
        values, freq = np.unique(outcomes, return_counts=True)
        return {format(int(v), f"0{len(qubits)}b"): int(f) for v, f in zip(values, freq, strict=True)}

    def __repr__(self) -> str:
        return f"Statevector({self.to_ket()})"

    def to_ket(self, decimals: int = 3, max_terms: int = 16) -> str:
        terms = []
        for i in np.argsort(-np.abs(self.data), kind="stable")[:max_terms]:
            a = self.data[i]
            if abs(a) < 10 ** (-decimals):
                break
            a = complex(round(a.real, decimals), round(a.imag, decimals))
            if a.imag == 0:
                coef = f"{a.real:g}"
            elif a.real == 0:
                coef = f"{a.imag:g}j"
            else:
                coef = f"({a.real:g}{a.imag:+g}j)"
            terms.append((i, f"{coef}|{i:0{self.num_qubits}b}⟩"))
        terms.sort()
        return " + ".join(t for _, t in terms).replace("+ -", "- ") or "0"


@dataclass
class Branch:
    """One measurement history of a circuit with mid-circuit measurements."""

    probability: float
    clbits: tuple[int, ...]
    state: Statevector

    @property
    def bitstring(self) -> str:
        return "".join(str(b) for b in reversed(self.clbits))


@dataclass
class Result:
    """Sampled measurement outcomes. Bitstrings put clbit 0 on the right (Qiskit order)."""

    counts: dict[str, int]
    shots: int
    num_clbits: int
    final_state: Statevector | None = field(default=None, repr=False)

    def probabilities(self) -> dict[str, float]:
        return {k: v / self.shots for k, v in self.counts.items()}

    def most_frequent(self) -> str:
        return max(self.counts, key=self.counts.__getitem__)

    def int_counts(self) -> dict[int, int]:
        return {int(k, 2): v for k, v in self.counts.items()}


class StatevectorSimulator:
    """Exact statevector simulator.

    * Circuits whose measurements are all terminal are simulated once and
      sampled (fast path).
    * Circuits with mid-circuit measurement, reset or classically
      conditioned gates are simulated shot by shot (quantum trajectories), or
      enumerated exactly with :meth:`branches`.
    """

    def __init__(self, seed: int | np.random.Generator | None = None):
        self.rng = np.random.default_rng(seed)

    # ----------------------------------------------------------- public API
    def statevector(self, circuit: Circuit, initial: Statevector | None = None) -> Statevector:
        """Final state of a measurement-free circuit."""
        for ins in circuit.instructions:
            if not (ins.is_unitary or ins.name == "barrier") or ins.condition is not None:
                raise ValueError("statevector() needs a circuit without measurement/reset/conditions; "
                                 "use run() or branches()")
        n = circuit.num_qubits
        psi = self._initial(n, initial)
        return Statevector(evolve(psi, circuit, n).ravel())

    def run(self, circuit: Circuit, shots: int = 1024, initial: Statevector | None = None) -> Result:
        n = circuit.num_qubits
        split = _terminal_measurement_split(circuit)
        if split is not None:
            body = Circuit(n, circuit.num_clbits)
            body.instructions = circuit.instructions[:split]
            body.global_phase = circuit.global_phase
            state = self.statevector(body, initial)
            measures = circuit.instructions[split:]
            if not measures:
                return Result({}, shots, circuit.num_clbits, state)
            qubits = [m.targets[0] for m in measures]
            clbits = [m.clbits[0] for m in measures]
            p = state.probabilities(qubits)
            outcomes = self.rng.choice(p.size, size=shots, p=p / p.sum())
            counts: dict[str, int] = {}
            for value, freq in zip(*np.unique(outcomes, return_counts=True), strict=True):
                bits = [0] * circuit.num_clbits
                for m, c in enumerate(clbits):
                    bits[c] = (int(value) >> m) & 1
                key = "".join(map(str, reversed(bits)))
                counts[key] = counts.get(key, 0) + int(freq)
            return Result(counts, shots, circuit.num_clbits, state)

        counts = {}
        for _ in range(shots):
            bits, _psi = self._trajectory(circuit, initial)
            key = "".join(map(str, reversed(bits)))
            counts[key] = counts.get(key, 0) + 1
        return Result(counts, shots, circuit.num_clbits)

    def branches(self, circuit: Circuit, initial: Statevector | None = None,
                 tol: float = 1e-12) -> list[Branch]:
        """Exact enumeration of every measurement history with its probability."""
        n = circuit.num_qubits
        out: list[Branch] = []

        def recurse(start: int, psi: np.ndarray, prob: float, bits: list[int]) -> None:
            for pos in range(start, len(circuit.instructions)):
                ins = circuit.instructions[pos]
                if ins.name in ("measure", "reset"):
                    q = ins.targets[0]
                    for outcome in (0, 1):
                        p = _outcome_probability(psi, q, outcome, n)
                        if p * prob <= tol:
                            continue
                        new = _collapse(psi.copy(), q, outcome, p, n)
                        new_bits = list(bits)
                        if ins.name == "measure":
                            new_bits[ins.clbits[0]] = outcome
                        elif outcome == 1:
                            new = _flip(new, q, n)
                        recurse(pos + 1, new, prob * p, new_bits)
                    return
                if _condition_holds(ins, bits):
                    psi = apply_instruction(psi, ins, n)
            if circuit.global_phase:
                psi = psi * np.exp(1j * circuit.global_phase)
            out.append(Branch(prob, tuple(bits), Statevector(psi.ravel())))

        recurse(0, self._initial(n, initial), 1.0, [0] * circuit.num_clbits)
        return out

    # ------------------------------------------------------------ internals
    @staticmethod
    def _initial(n: int, initial: Statevector | None) -> np.ndarray:
        if initial is None:
            psi = np.zeros(1 << n, dtype=np.complex128)
            psi[0] = 1.0
        else:
            if initial.num_qubits != n:
                raise ValueError("initial state has the wrong number of qubits")
            psi = initial.data.copy()
        return psi.reshape((2,) * n)

    def _trajectory(self, circuit: Circuit, initial: Statevector | None):
        n = circuit.num_qubits
        psi = self._initial(n, initial)
        bits = [0] * circuit.num_clbits
        for ins in circuit.instructions:
            if ins.name in ("measure", "reset"):
                q = ins.targets[0]
                p1 = _outcome_probability(psi, q, 1, n)
                outcome = int(self.rng.random() < p1)
                psi = _collapse(psi, q, outcome, p1 if outcome else 1 - p1, n)
                if ins.name == "measure":
                    bits[ins.clbits[0]] = outcome
                elif outcome:
                    psi = _flip(psi, q, n)
            elif _condition_holds(ins, bits):
                psi = apply_instruction(psi, ins, n)
        return bits, psi


def _terminal_measurement_split(circuit: Circuit) -> int | None:
    """Index where a block of terminal measurements starts, or None if mid-circuit ops exist."""
    ins = circuit.instructions
    split = len(ins)
    while split > 0 and ins[split - 1].name in ("measure", "barrier"):
        split -= 1
    measured = set()
    for m in ins[split:]:
        if m.name == "measure":
            if m.targets[0] in measured:
                return None
            measured.add(m.targets[0])
    for i in ins[:split]:
        if i.name in ("measure", "reset") or i.condition is not None:
            return None
    return split


def _condition_holds(ins: Instruction, bits: list[int]) -> bool:
    if ins.condition is None:
        return True
    clbits, value = ins.condition
    return sum(bits[c] << k for k, c in enumerate(clbits)) == value


def _slice(n: int, q: int, value: int, ndim: int) -> tuple:
    idx: list = [slice(None)] * ndim
    idx[n - 1 - q] = value
    return tuple(idx)


def _outcome_probability(psi: np.ndarray, q: int, outcome: int, n: int) -> float:
    return float(np.sum(np.abs(psi[_slice(n, q, outcome, psi.ndim)]) ** 2))


def _collapse(psi: np.ndarray, q: int, outcome: int, prob: float, n: int) -> np.ndarray:
    psi[_slice(n, q, 1 - outcome, psi.ndim)] = 0.0
    psi /= np.sqrt(prob)
    return psi


def _flip(psi: np.ndarray, q: int, n: int) -> np.ndarray:
    return np.flip(psi, axis=n - 1 - q).copy()
