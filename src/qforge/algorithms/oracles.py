"""Query-complexity separations: Deutsch–Jozsa, Bernstein–Vazirani and Simon.

Each oracle acts as |x>|y> -> |x>|y ⊕ f(x)> on an n-qubit input register
(qubits 0..n-1) and an output register after it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from qforge.circuit import Circuit
from qforge.statevector import StatevectorSimulator

__all__ = [
    "boolean_oracle", "deutsch_jozsa", "bernstein_vazirani", "simon_oracle", "simon",
    "gf2_nullspace", "SimonResult",
]


def boolean_oracle(f: Callable[[int], int] | Sequence[int], n: int) -> Circuit:
    """Oracle for an arbitrary f: {0,1}^n -> {0,1} from its truth table (one MCX per 1-entry)."""
    table = [f(x) for x in range(2 ** n)] if callable(f) else list(f)
    qc = Circuit(n + 1, name="Uf")
    for x, fx in enumerate(table):
        if fx & 1:
            zeros = [q for q in range(n) if not (x >> q) & 1]
            for q in zeros:
                qc.x(q)
            qc.mcx(list(range(n)), n)
            for q in zeros:
                qc.x(q)
    return qc


def deutsch_jozsa(oracle: Circuit, n: int) -> str:
    """Decide constant vs. balanced with a single oracle query (deterministic)."""
    qc = Circuit(n + 1, n)
    qc.x(n).h(range(n + 1))
    qc.compose(oracle)
    qc.h(range(n))
    qc.measure(range(n), range(n))
    state = StatevectorSimulator().run(qc, shots=1)
    p_zero = state.final_state.probabilities(list(range(n)))[0]
    return "constant" if p_zero > 0.5 else "balanced"


def _inner_product_oracle(secret: int, n: int) -> Circuit:
    qc = Circuit(n + 1, name=f"f(x)=s·x, s={secret:0{n}b}")
    for q in range(n):
        if (secret >> q) & 1:
            qc.cx(q, n)
    return qc


def bernstein_vazirani(secret: int, n: int) -> int:
    """Recover s from f(x) = s·x mod 2 with one query (classically: n queries)."""
    qc = Circuit(n + 1, n)
    qc.x(n).h(range(n + 1))
    qc.compose(_inner_product_oracle(secret, n))
    qc.h(range(n))
    qc.measure(range(n), range(n))
    return int(StatevectorSimulator().run(qc, shots=1).most_frequent(), 2)


def simon_oracle(secret: int, n: int) -> Circuit:
    """A 2-to-1 function with f(x) = f(x ⊕ s): copy x, then XOR in s controlled on one bit of x."""
    qc = Circuit(2 * n, name=f"Simon(s={secret:0{n}b})")
    for q in range(n):
        qc.cx(q, n + q)
    if secret:
        pivot = (secret & -secret).bit_length() - 1  # lowest set bit of s
        for q in range(n):
            if (secret >> q) & 1:
                qc.cx(pivot, n + q)
    return qc


def gf2_nullspace(rows: Sequence[int], n: int) -> list[int]:
    """Basis of {s : y·s = 0 mod 2 for all y in rows} (vectors as n-bit integers)."""
    mat = [[(r >> q) & 1 for q in range(n)] for r in rows]
    pivots: list[int] = []
    r = 0
    for c in range(n):
        piv = next((i for i in range(r, len(mat)) if mat[i][c]), None)
        if piv is None:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        for i in range(len(mat)):
            if i != r and mat[i][c]:
                mat[i] = [a ^ b for a, b in zip(mat[i], mat[r], strict=True)]
        pivots.append(c)
        r += 1
    free = [c for c in range(n) if c not in pivots]
    basis = []
    for f in free:
        v = [0] * n
        v[f] = 1
        for i, c in enumerate(pivots):
            v[c] = mat[i][f]
        basis.append(sum(b << q for q, b in enumerate(v)))
    return basis


@dataclass
class SimonResult:
    secret: int
    queries: int
    equations: list[int]


def simon(oracle: Circuit, n: int, seed: int | None = None, max_queries: int = 100) -> SimonResult:
    """Find the hidden XOR-mask s in O(n) quantum queries (classically Ω(2^{n/2}))."""
    rng = np.random.default_rng(seed)
    qc = Circuit(2 * n)
    qc.h(range(n))
    qc.compose(oracle)
    qc.h(range(n))
    dist = StatevectorSimulator().statevector(qc).probabilities(list(range(n)))
    equations: list[int] = []
    queries = 0
    while queries < max_queries:
        y = int(rng.choice(dist.size, p=dist / dist.sum()))
        queries += 1
        if y == 0:
            continue
        candidate = equations + [y]
        if len(gf2_nullspace(candidate, n)) < len(gf2_nullspace(equations, n)) or not equations:
            equations = candidate
        null = gf2_nullspace(equations, n)
        if len(null) == 1:
            return SimonResult(null[0], queries, equations)
    null = gf2_nullspace(equations, n)
    return SimonResult(null[0] if len(null) == 1 else 0, queries, equations)
