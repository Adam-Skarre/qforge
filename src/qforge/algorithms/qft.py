"""Quantum Fourier transform."""

from __future__ import annotations

import numpy as np

from qforge.circuit import Circuit

__all__ = ["qft", "inverse_qft", "dft_matrix"]


def qft(num_qubits: int, do_swaps: bool = True, approximation_degree: int = 0) -> Circuit:
    """QFT|x> = 2^{-m/2} sum_y exp(2 pi i x y / 2^m) |y>  (little-endian x, y).

    ``approximation_degree`` drops the smallest controlled rotations
    (Coppersmith's approximate QFT): rotations by pi/2^k with
    k > m - 1 - approximation_degree are skipped.
    """
    m = num_qubits
    qc = Circuit(m, name="QFT")
    for j in reversed(range(m)):
        qc.h(j)
        for k in reversed(range(j)):
            distance = j - k
            if distance >= m - approximation_degree:
                continue
            qc.cp(np.pi / 2 ** distance, k, j)
    if do_swaps:
        for i in range(m // 2):
            qc.swap(i, m - 1 - i)
    return qc


def inverse_qft(num_qubits: int, do_swaps: bool = True) -> Circuit:
    inv = qft(num_qubits, do_swaps).inverse()
    inv.name = "QFT†"
    return inv


def dft_matrix(num_qubits: int) -> np.ndarray:
    """The unitary DFT matrix F[y, x] = exp(2 pi i x y / N) / sqrt(N)."""
    n = 1 << num_qubits
    k = np.arange(n)
    return np.exp(2j * np.pi * np.outer(k, k) / n) / np.sqrt(n)
