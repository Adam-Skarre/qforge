"""Low-level state-update kernels.

States are stored as complex arrays of shape ``(2,) * n + batch``. Qubit ``q``
lives on tensor axis ``n - 1 - q`` (little-endian basis indices). Kernels work
on strided *views* of that tensor, so a gate on k qubits never builds a
``2^n x 2^n`` matrix: single-qubit gates touch the two half-slices of the
state directly and controls simply restrict the view to the subspace where all
control qubits are |1>.

Every kernel is also used, unchanged, by the density-matrix simulator (which
treats an n-qubit density matrix as a 2n-qubit vector) and by
``Circuit.to_matrix`` (which treats the identity as a batch of 2^n states).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

try:  # numpy >= 2.0
    _bitcount = np.bitwise_count
except AttributeError:  # pragma: no cover - fallback for older numpy
    def _bitcount(a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=np.uint64)
        count = np.zeros(a.shape, dtype=np.uint64)
        while np.any(a):
            count += a & np.uint64(1)
            a = a >> np.uint64(1)
        return count


def popcount(a: np.ndarray) -> np.ndarray:
    """Number of set bits of each (non-negative) integer in ``a``."""
    return _bitcount(np.asarray(a, dtype=np.int64)).astype(np.int64)


def _grouped_view(psi: np.ndarray, n: int, special: set[int]) -> tuple[np.ndarray, dict[int, int]]:
    """View of ``psi`` where every run of untouched qubit axes is merged into one axis.

    A gate on k qubits then sees at most 2k+1 axes instead of n, which keeps
    NumPy's strided loops short and fast. The trailing (batch) axes are merged
    into the last run, so the view always has a final axis and fully indexing
    the special axes still yields an array view, never a scalar.
    """
    dims: list[int] = []
    axis_of: dict[int, int] = {}
    run = 1
    for a in range(n):
        if a in special:
            dims.append(run)
            axis_of[a] = len(dims)
            dims.append(2)
            run = 1
        else:
            run *= 2
    dims.append(run * (psi.size >> n))
    return psi.reshape(dims), axis_of


def apply_unitary(
    psi: np.ndarray,
    matrix: np.ndarray,
    targets: Sequence[int],
    controls: Sequence[int],
    n: int,
) -> np.ndarray:
    """Apply ``matrix`` to ``targets`` (controlled on ``controls``) in place.

    ``psi`` has shape ``(2,) * n + batch``; the (possibly new, if ``psi`` was not
    contiguous) array is returned. The matrix need not be unitary (Kraus
    operators reuse this kernel).
    """
    psi = np.ascontiguousarray(psi)
    t_ax = [n - 1 - t for t in targets]
    c_ax = [n - 1 - c for c in controls]
    view, axis_of = _grouped_view(psi, n, set(t_ax) | set(c_ax))
    idx: list = [slice(None)] * view.ndim
    for a in c_ax:
        idx[axis_of[a]] = 1
    k = len(targets)
    if k == 1:
        i0 = list(idx)
        i1 = list(idx)
        i0[axis_of[t_ax[0]]] = 0
        i1[axis_of[t_ax[0]]] = 1
        v0 = view[tuple(i0)]
        v1 = view[tuple(i1)]
        u00, u01, u10, u11 = matrix.ravel()
        if u01 == 0 and u10 == 0:  # diagonal: Z, S, T, RZ, P, ...
            if u00 != 1:
                v0 *= u00
            if u11 != 1:
                v1 *= u11
        elif u00 == 0 and u11 == 0:  # anti-diagonal: X, Y
            tmp = v0.copy()
            if u01 == 1:
                v0[...] = v1
            else:
                np.multiply(v1, u01, out=v0)
            if u10 == 1:
                v1[...] = tmp
            else:
                np.multiply(tmp, u10, out=v1)
        elif not c_ax and view.shape[2] >= 16:
            # dense uncontrolled gate, long contiguous inner runs: batched 2x2 matmul (BLAS)
            view[...] = np.matmul(matrix, view)
        elif not c_ax and view.shape[2] > 1:
            # short inner runs make strided slices slow; contract the gate axis instead
            view[...] = np.moveaxis(np.tensordot(matrix, view, axes=([1], [1])), 0, 1)
        else:
            new0 = u00 * v0
            new0 += u01 * v1
            v1 *= u11
            v1 += u10 * v0
            v0[...] = new0
        return psi

    sub = view[tuple(idx)]
    ctrl_view_axes = sorted(axis_of[a] for a in c_ax)

    def sub_axis(a: int) -> int:
        return a - sum(1 for ca in ctrl_view_axes if ca < a)

    t_axes = [sub_axis(axis_of[a]) for a in t_ax]
    tensor = matrix.reshape((2,) * (2 * k))
    out = np.tensordot(tensor, sub, axes=(list(range(k, 2 * k)), t_axes))
    sub[...] = np.moveaxis(out, list(range(k)), t_axes)
    return psi


def _register_values(index: np.ndarray, qubits: Sequence[int]) -> np.ndarray:
    reg = np.zeros_like(index)
    for m, q in enumerate(qubits):
        reg |= ((index >> q) & 1) << m
    return reg


def apply_permutation(
    psi: np.ndarray,
    table: np.ndarray,
    targets: Sequence[int],
    controls: Sequence[int],
    n: int,
) -> np.ndarray:
    """Basis permutation |x>_targets -> |table[x]>_targets (returns a new array).

    ``x`` is the little-endian value of the target register (``targets[0]`` is
    its least significant bit). Used for reversible classical arithmetic such
    as the modular multipliers in Shor's algorithm.
    """
    shape = psi.shape
    flat = psi.reshape(1 << n, -1)
    index = np.arange(1 << n, dtype=np.int64)
    new_reg = np.asarray(table, dtype=np.int64)[_register_values(index, targets)]
    new_index = index.copy()
    for m, q in enumerate(targets):
        new_index = (new_index & ~(1 << q)) | (((new_reg >> m) & 1) << q)
    if controls:
        cmask = sum(1 << c for c in controls)
        new_index = np.where((index & cmask) == cmask, new_index, index)
    out = np.empty_like(flat)
    out[new_index] = flat
    return out.reshape(shape)


def apply_diagonal(
    psi: np.ndarray,
    diagonal: np.ndarray,
    targets: Sequence[int],
    controls: Sequence[int],
    n: int,
) -> np.ndarray:
    """Multiply amplitudes by ``diagonal[x]`` where x is the target-register value."""
    shape = psi.shape
    flat = psi.reshape(1 << n, -1)
    index = np.arange(1 << n, dtype=np.int64)
    if list(targets) == list(range(n)):
        factors = np.asarray(diagonal)
    else:
        factors = np.asarray(diagonal)[_register_values(index, targets)]
    if controls:
        cmask = sum(1 << c for c in controls)
        factors = np.where((index & cmask) == cmask, factors, 1.0)
    flat *= factors[:, None]
    return flat.reshape(shape)


def marginal_probabilities(probs: np.ndarray, qubits: Sequence[int], n: int) -> np.ndarray:
    """Marginal distribution over ``qubits`` (``qubits[0]`` = least significant bit)."""
    t = probs.reshape((2,) * n)
    keep = [n - 1 - q for q in qubits]
    other = tuple(a for a in range(n) if a not in keep)
    m = t.sum(axis=other) if other else t
    remaining = sorted(keep)
    desired = [n - 1 - q for q in reversed(list(qubits))]
    m = np.transpose(m, [remaining.index(a) for a in desired])
    return np.ascontiguousarray(m).ravel()
