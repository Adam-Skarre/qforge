"""Pauli strings and Hamiltonians (weighted sums of Pauli strings).

Operators are applied to statevectors with bit tricks rather than matrices:
a Pauli string is ``i^{n_Y} X^x Z^z`` for bit masks ``x`` and ``z``, so

    (P psi)[b ^ x] = i^{n_Y} (-1)^{popcount(b & z)} psi[b].

That makes expectation values O(terms * 2^n) with no 2^n x 2^n matrix.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from qforge import _kernels as K

__all__ = ["PauliString", "PauliSum", "qubitwise_commuting_groups"]

# single-qubit products: (a, b) -> (phase, a*b)
_PRODUCT = {
    ("X", "X"): (1, "I"), ("Y", "Y"): (1, "I"), ("Z", "Z"): (1, "I"),
    ("X", "Y"): (1j, "Z"), ("Y", "X"): (-1j, "Z"),
    ("Y", "Z"): (1j, "X"), ("Z", "Y"): (-1j, "X"),
    ("Z", "X"): (1j, "Y"), ("X", "Z"): (-1j, "Y"),
}
_MATRICES = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


@dataclass(frozen=True)
class PauliString:
    """A tensor product of single-qubit Paulis, stored sparsely as ((qubit, 'X'|'Y'|'Z'), ...)."""

    ops: tuple[tuple[int, str], ...] = ()

    def __post_init__(self) -> None:
        ops = tuple(sorted((int(q), p) for q, p in self.ops if p != "I"))
        if len({q for q, _ in ops}) != len(ops):
            raise ValueError("repeated qubit in Pauli string")
        if any(p not in "XYZ" for _, p in ops):
            raise ValueError("Pauli letters must be I, X, Y or Z")
        object.__setattr__(self, "ops", ops)

    @classmethod
    def from_label(cls, label: str) -> PauliString:
        """Qiskit-style dense label: the *rightmost* character acts on qubit 0."""
        return cls(tuple((i, p) for i, p in enumerate(reversed(label.upper())) if p != "I"))

    @classmethod
    def parse(cls, text: str) -> PauliString:
        """Sparse label such as ``"X0 Z3"``; the empty string is the identity."""
        return cls(tuple((int(tok[1:]), tok[0].upper()) for tok in text.split()))

    @property
    def qubits(self) -> tuple[int, ...]:
        return tuple(q for q, _ in self.ops)

    @property
    def weight(self) -> int:
        return len(self.ops)

    def __getitem__(self, qubit: int) -> str:
        return dict(self.ops).get(qubit, "I")

    def masks(self) -> tuple[int, int, int]:
        """(x_mask, z_mask, number of Y factors)."""
        x = z = ny = 0
        for q, p in self.ops:
            if p in "XY":
                x |= 1 << q
            if p in "ZY":
                z |= 1 << q
            ny += p == "Y"
        return x, z, ny

    def compose(self, other: PauliString) -> tuple[complex, PauliString]:
        """self @ other = phase * result."""
        a, b = dict(self.ops), dict(other.ops)
        phase: complex = 1
        out = {}
        for q in sorted(set(a) | set(b)):
            pa, pb = a.get(q, "I"), b.get(q, "I")
            if pa == "I":
                out[q] = pb
            elif pb == "I":
                out[q] = pa
            else:
                ph, p = _PRODUCT[(pa, pb)]
                phase *= ph
                out[q] = p
        return phase, PauliString(tuple(out.items()))

    def commutes(self, other: PauliString) -> bool:
        a, b = dict(self.ops), dict(other.ops)
        anti = sum(1 for q in set(a) & set(b) if a[q] != b[q])
        return anti % 2 == 0

    def qubitwise_commutes(self, other: PauliString) -> bool:
        a, b = dict(self.ops), dict(other.ops)
        return all(a[q] == b[q] for q in set(a) & set(b))

    def to_matrix(self, num_qubits: int) -> np.ndarray:
        m = np.ones((1, 1), dtype=complex)
        for q in reversed(range(num_qubits)):
            m = np.kron(m, _MATRICES[self[q]])
        return m

    def label(self, num_qubits: int) -> str:
        return "".join(self[q] for q in reversed(range(num_qubits)))

    def __str__(self) -> str:
        return " ".join(f"{p}{q}" for q, p in self.ops) or "I"


class PauliSum:
    """A linear combination of Pauli strings with complex coefficients."""

    def __init__(self, terms: Mapping[PauliString, complex] | None = None):
        self.terms: dict[PauliString, complex] = {}
        for p, c in (terms or {}).items():
            self.terms[p] = self.terms.get(p, 0) + complex(c)

    # ---------------------------------------------------------- builders
    @classmethod
    def from_list(cls, items: Iterable[tuple[str, complex]]) -> PauliSum:
        """``[("XZ", 0.5), ("II", -1.0)]`` with Qiskit-ordered dense labels."""
        out = cls()
        for label, c in items:
            out += cls({PauliString.from_label(label): c})
        return out

    @classmethod
    def from_sparse(cls, items: Iterable[tuple[str, complex]]) -> PauliSum:
        """``[("X0 X1", 0.5), ("Z2", 1.0)]``."""
        out = cls()
        for text, c in items:
            out += cls({PauliString.parse(text): c})
        return out

    @classmethod
    def identity(cls, coeff: complex = 1.0) -> PauliSum:
        return cls({PauliString(): coeff})

    # -------------------------------------------------------- algebra
    def __add__(self, other: PauliSum | complex) -> PauliSum:
        if not isinstance(other, PauliSum):
            other = PauliSum.identity(other)
        out = PauliSum(self.terms)
        for p, c in other.terms.items():
            out.terms[p] = out.terms.get(p, 0) + c
        return out

    __radd__ = __add__

    def __neg__(self) -> PauliSum:
        return PauliSum({p: -c for p, c in self.terms.items()})

    def __sub__(self, other: PauliSum | complex) -> PauliSum:
        return self + (-other)

    def __rsub__(self, other: complex) -> PauliSum:
        return (-self) + other

    def __mul__(self, other: PauliSum | complex) -> PauliSum:
        if not isinstance(other, PauliSum):
            return PauliSum({p: c * other for p, c in self.terms.items()})
        out: dict[PauliString, complex] = {}
        for p1, c1 in self.terms.items():
            for p2, c2 in other.terms.items():
                ph, p = p1.compose(p2)
                out[p] = out.get(p, 0) + ph * c1 * c2
        return PauliSum(out)

    def __rmul__(self, other: complex) -> PauliSum:
        return self * other

    __matmul__ = __mul__

    def adjoint(self) -> PauliSum:
        return PauliSum({p: np.conj(c) for p, c in self.terms.items()})

    def simplify(self, atol: float = 1e-12) -> PauliSum:
        return PauliSum({p: c for p, c in self.terms.items() if abs(c) > atol})

    def is_hermitian(self, atol: float = 1e-10) -> bool:
        return all(abs(c.imag) < atol for c in self.simplify(atol).terms.values())

    def real(self) -> PauliSum:
        """Drop (numerically zero) imaginary parts of the coefficients."""
        return PauliSum({p: c.real for p, c in self.terms.items()})

    # -------------------------------------------------------- queries
    @property
    def num_qubits(self) -> int:
        return max((q + 1 for p in self.terms for q in p.qubits), default=1)

    def __len__(self) -> int:
        return len(self.terms)

    def __iter__(self):
        return iter(self.terms.items())

    def to_matrix(self, num_qubits: int | None = None) -> np.ndarray:
        n = self.num_qubits if num_qubits is None else num_qubits
        dim = 1 << n
        idx = np.arange(dim, dtype=np.int64)
        m = np.zeros((dim, dim), dtype=complex)
        for p, c in self.terms.items():
            x, z, ny = p.masks()
            vals = c * (1j ** ny) * (1 - 2 * (K.popcount(idx & z) & 1))
            m[idx ^ x, idx] += vals
        return m

    def apply(self, psi: np.ndarray) -> np.ndarray:
        """H |psi> without building a matrix."""
        psi = np.asarray(psi).ravel()
        idx = np.arange(psi.size, dtype=np.int64)
        out = np.zeros_like(psi, dtype=complex)
        for p, c in self.terms.items():
            x, z, ny = p.masks()
            signs = 1 - 2 * (K.popcount(idx & z) & 1)
            out[idx ^ x] += c * (1j ** ny) * signs * psi
        return out

    def expectation(self, psi: np.ndarray) -> float:
        psi = np.asarray(psi).ravel()
        return float(np.real(np.vdot(psi, self.apply(psi))))

    def ground_state(self, num_qubits: int | None = None) -> tuple[float, np.ndarray]:
        w, v = np.linalg.eigh(self.to_matrix(num_qubits))
        return float(w[0]), v[:, 0]

    def __repr__(self) -> str:
        parts = [f"{c.real:+.6f}·{p}" if abs(c.imag) < 1e-12 else f"({c:.4g})·{p}"
                 for p, c in sorted(self.terms.items(), key=lambda t: (t[0].weight, t[0].ops))]
        return "PauliSum(" + " ".join(parts) + ")"


def qubitwise_commuting_groups(hamiltonian: PauliSum) -> list[list[PauliString]]:
    """Greedy partition into sets measurable with a single basis rotation each."""
    groups: list[list[PauliString]] = []
    for p in sorted(hamiltonian.terms, key=lambda s: -s.weight):
        if p.weight == 0:
            continue
        for g in groups:
            if all(p.qubitwise_commutes(o) for o in g):
                g.append(p)
                break
        else:
            groups.append([p])
    return groups
