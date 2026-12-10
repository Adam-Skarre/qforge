"""Density-matrix simulation with noise.

An n-qubit density matrix rho is stored as a 2n-qubit tensor: virtual qubits
0..n-1 index the column (ket-dagger) side and n..2n-1 the row side, so
``U rho U^dagger`` is "apply U to qubits q+n, conj(U) to qubits q" and the same
strided kernels as the statevector simulator do all the work.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from qforge import _kernels as K
from qforge.circuit import Circuit, Instruction
from qforge.noise import Channel, NoiseModel
from qforge.statevector import Statevector

__all__ = ["DensityMatrix", "DensityMatrixSimulator", "state_fidelity"]


class DensityMatrix:
    def __init__(self, data: np.ndarray):
        m = np.asarray(data, dtype=np.complex128)
        if m.ndim == 1:
            m = np.outer(m, m.conj())
        n = int(round(np.log2(m.shape[0])))
        if m.shape != (1 << n, 1 << n):
            raise ValueError("density matrix must be 2^n x 2^n")
        self.data = m.copy()
        self.num_qubits = n

    @classmethod
    def from_statevector(cls, sv: Statevector) -> DensityMatrix:
        return cls(sv.data)

    @classmethod
    def zero(cls, n: int) -> DensityMatrix:
        m = np.zeros((1 << n, 1 << n), dtype=np.complex128)
        m[0, 0] = 1
        return cls(m)

    def probabilities(self, qubits: Sequence[int] | None = None) -> np.ndarray:
        p = np.clip(np.real(np.diag(self.data)), 0, None)
        if qubits is None:
            return p
        return K.marginal_probabilities(p, list(qubits), self.num_qubits)

    def purity(self) -> float:
        return float(np.real(np.trace(self.data @ self.data)))

    def trace(self) -> float:
        return float(np.real(np.trace(self.data)))

    def expectation(self, operator) -> float:
        return float(np.real(np.trace(operator.to_matrix(self.num_qubits) @ self.data)))

    def partial_trace(self, keep: Sequence[int]) -> DensityMatrix:
        """Reduced state on ``keep`` (``keep[0]`` = least significant qubit of the result)."""
        n = self.num_qubits
        t = self.data.reshape((2,) * (2 * n))
        keep_axes = [n - 1 - q for q in reversed(list(keep))]
        drop = [a for a in range(n) if a not in keep_axes]
        # move kept row axes, kept col axes, then traced pairs
        perm = keep_axes + [a + n for a in keep_axes] + drop + [a + n for a in drop]
        t = np.transpose(t, perm)
        k, d = 1 << len(keep_axes), 1 << len(drop)
        t = t.reshape(k, k, d, d)
        return DensityMatrix(np.einsum("abii->ab", t))

    def fidelity(self, other: DensityMatrix | Statevector) -> float:
        return state_fidelity(self, other)


def state_fidelity(a: DensityMatrix | Statevector, b: DensityMatrix | Statevector) -> float:
    """Uhlmann fidelity (squared convention: 1 for identical states)."""
    if isinstance(a, Statevector) and isinstance(b, Statevector):
        return a.fidelity(b)
    if isinstance(a, Statevector):
        a, b = b, a
    if isinstance(b, Statevector):
        return float(np.real(np.vdot(b.data, a.data @ b.data)))
    w, v = np.linalg.eigh(a.data)
    sqrt_a = (v * np.sqrt(np.clip(w, 0, None))) @ v.conj().T
    m = sqrt_a @ b.data @ sqrt_a
    ev = np.clip(np.linalg.eigvalsh(m), 0, None)
    return float(np.sum(np.sqrt(ev)) ** 2)


class DensityMatrixSimulator:
    """Exact mixed-state simulation; measurements and resets act as channels."""

    def __init__(self, noise: NoiseModel | None = None, seed: int | None = None):
        self.noise = noise
        self.rng = np.random.default_rng(seed)

    def evolve(self, circuit: Circuit, initial: DensityMatrix | Statevector | None = None) -> DensityMatrix:
        n = circuit.num_qubits
        if initial is None:
            rho = DensityMatrix.zero(n).data
        elif isinstance(initial, Statevector):
            rho = DensityMatrix.from_statevector(initial).data
        else:
            rho = initial.data.copy()
        t = rho.reshape((2,) * (2 * n))
        for ins in circuit.instructions:
            if ins.condition is not None:
                raise ValueError("classically conditioned gates need the statevector simulator")
            if ins.name == "barrier":
                continue
            if ins.name == "measure":  # non-selective measurement = full dephasing
                t = _dephase(t, ins.targets[0], n)
                continue
            if ins.name == "reset":
                t = _reset(t, ins.targets[0], n)
                continue
            t = _apply_unitary_instruction(t, ins, n)
            if self.noise is not None:
                for ch, qs in self.noise.channels_after(ins.qubits):
                    t = apply_channel(t, ch, qs, n)
        if circuit.global_phase:
            pass  # a global phase cancels in rho
        return DensityMatrix(t.reshape(1 << n, 1 << n))

    def run(self, circuit: Circuit, shots: int = 1024) -> dict[str, int]:
        """Sample terminal measurements of a noisy circuit (with readout error)."""
        meas = [i for i in circuit.instructions if i.name == "measure"]
        body = Circuit(circuit.num_qubits, circuit.num_clbits)
        body.instructions = [i for i in circuit.instructions if i.name != "measure"]
        rho = self.evolve(body)
        qubits = [m.targets[0] for m in meas]
        p = rho.probabilities(qubits)
        flip = self.noise.readout_error if self.noise else 0.0
        if flip:
            for k in range(len(qubits)):  # independent symmetric readout flips
                pt = p.reshape(-1, 2, 1 << k)
                p = ((1 - flip) * pt + flip * pt[:, ::-1, :]).ravel()
        outcomes = self.rng.choice(p.size, size=shots, p=p / p.sum())
        counts: dict[str, int] = {}
        for v, f in zip(*np.unique(outcomes, return_counts=True), strict=True):
            bits = [0] * circuit.num_clbits
            for k, m in enumerate(meas):
                bits[m.clbits[0]] = (int(v) >> k) & 1
            key = "".join(map(str, reversed(bits)))
            counts[key] = counts.get(key, 0) + int(f)
        return counts


def _apply_unitary_instruction(t: np.ndarray, ins: Instruction, n: int) -> np.ndarray:
    rows = tuple(q + n for q in ins.targets)
    rctl = tuple(q + n for q in ins.controls)
    if ins.matrix is not None:
        t = K.apply_unitary(t, ins.matrix, rows, rctl, 2 * n)
        return K.apply_unitary(t, ins.matrix.conj(), ins.targets, ins.controls, 2 * n)
    if ins.table is not None:
        t = K.apply_permutation(t, ins.table, rows, rctl, 2 * n)
        return K.apply_permutation(t, ins.table, ins.targets, ins.controls, 2 * n)
    if ins.diagonal is not None:
        t = K.apply_diagonal(t, ins.diagonal, rows, rctl, 2 * n)
        return K.apply_diagonal(t, ins.diagonal.conj(), ins.targets, ins.controls, 2 * n)
    raise ValueError(f"unsupported instruction {ins.name!r}")


def apply_channel(t: np.ndarray, channel: Channel, qubits: Sequence[int], n: int) -> np.ndarray:
    """rho -> sum_k K rho K^dagger on ``qubits`` (``qubits[0]`` = most significant factor)."""
    qubits = tuple(qubits)
    rows = tuple(q + n for q in qubits)
    out = np.zeros_like(t)
    for k in channel.kraus:
        tmp = K.apply_unitary(t.copy(), k, rows, (), 2 * n)
        out += K.apply_unitary(tmp, k.conj(), qubits, (), 2 * n)
    return out


def _dephase(t: np.ndarray, q: int, n: int) -> np.ndarray:
    row_axis, col_axis = n - 1 - q, 2 * n - 1 - q
    idx: list = [slice(None)] * (2 * n)
    for r, c in ((0, 1), (1, 0)):
        idx[row_axis] = r
        idx[col_axis] = c
        t[tuple(idx)] = 0
    return t


def _reset(t: np.ndarray, q: int, n: int) -> np.ndarray:
    k0 = np.array([[1, 0], [0, 0]], dtype=complex)
    k1 = np.array([[0, 1], [0, 0]], dtype=complex)
    return apply_channel(t, Channel("reset", (k0, k1)), (q,), n)
