"""Standard gate matrices.

Matrix convention: for a k-qubit gate applied to qubits ``(q_0, ..., q_{k-1})``,
``q_0`` is the *most significant* tensor factor of the matrix (the textbook
convention), so ``CX`` below has its control first. The *state* uses the
little-endian convention (qubit 0 is the least significant bit of a basis
index), the same convention as Qiskit.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "I", "X", "Y", "Z", "H", "S", "SDG", "T", "TDG", "SX",
    "CX", "CZ", "SWAP",
    "rx", "ry", "rz", "phase", "u", "rzz", "controlled", "is_unitary",
]

_C = np.complex128

I = np.eye(2, dtype=_C)
X = np.array([[0, 1], [1, 0]], dtype=_C)
Y = np.array([[0, -1j], [1j, 0]], dtype=_C)
Z = np.array([[1, 0], [0, -1]], dtype=_C)
H = np.array([[1, 1], [1, -1]], dtype=_C) / np.sqrt(2)
S = np.array([[1, 0], [0, 1j]], dtype=_C)
SDG = S.conj().T
T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=_C)
TDG = T.conj().T
SX = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=_C)


def rx(theta: float) -> np.ndarray:
    """exp(-i theta X / 2)."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=_C)


def ry(theta: float) -> np.ndarray:
    """exp(-i theta Y / 2)."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=_C)


def rz(theta: float) -> np.ndarray:
    """exp(-i theta Z / 2)."""
    return np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]], dtype=_C)


def phase(lam: float) -> np.ndarray:
    """diag(1, e^{i lam}) — OpenQASM ``u1`` / Qiskit ``p``."""
    return np.array([[1, 0], [0, np.exp(1j * lam)]], dtype=_C)


def u(theta: float, phi: float, lam: float) -> np.ndarray:
    """General single-qubit rotation, identical to OpenQASM 2 ``u3``."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array(
        [[c, -np.exp(1j * lam) * s], [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c]],
        dtype=_C,
    )


def rzz(theta: float) -> np.ndarray:
    """exp(-i theta Z⊗Z / 2)."""
    a, b = np.exp(-0.5j * theta), np.exp(0.5j * theta)
    return np.diag([a, b, b, a]).astype(_C)


def controlled(matrix: np.ndarray, num_controls: int = 1) -> np.ndarray:
    """Dense matrix of ``matrix`` controlled on ``num_controls`` leading qubits."""
    d = matrix.shape[0]
    full = np.eye(d << num_controls, dtype=_C)
    full[-d:, -d:] = matrix
    return full


CX = controlled(X)
CZ = controlled(Z)
SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=_C)


def is_unitary(matrix: np.ndarray, atol: float = 1e-10) -> bool:
    m = np.asarray(matrix)
    return m.ndim == 2 and m.shape[0] == m.shape[1] and np.allclose(
        m.conj().T @ m, np.eye(m.shape[0]), atol=atol
    )
