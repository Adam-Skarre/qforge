"""QAOA for weighted MaxCut.

Two simulation paths that are tested against each other:

* ``qaoa_circuit``   — gate-level circuit (RZZ cost layers, RX mixers), exportable to QASM;
* ``qaoa_statevector`` — the fast path used inside the optimiser: the cost
  unitary is diagonal, so it is a single element-wise phase multiply with the
  precomputed cut value of every bitstring.

Angles are optimised with L-BFGS-B from multiple starts; depth p+1 is warm-started
from depth p with the INTERP heuristic of Zhou et al., PRX 10, 021067 (2020).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from qforge import _kernels as K
from qforge import gates
from qforge.circuit import Circuit
from qforge.pauli import PauliSum

__all__ = [
    "Graph", "random_regular_graph", "cut_values", "brute_force_maxcut", "maxcut_hamiltonian",
    "qaoa_circuit", "qaoa_statevector", "qaoa_expectation", "optimize_qaoa", "interp_schedule",
    "QAOAResult",
]


@dataclass(frozen=True)
class Graph:
    num_nodes: int
    edges: tuple[tuple[int, int, float], ...]

    @classmethod
    def from_edges(cls, n: int, edges) -> Graph:
        es = tuple((int(a), int(b), float(w[0]) if w else 1.0) for a, b, *w in edges)
        return cls(n, es)

    def has_triangle(self) -> bool:
        adj = [set() for _ in range(self.num_nodes)]
        for a, b, _ in self.edges:
            adj[a].add(b)
            adj[b].add(a)
        return any(adj[a] & adj[b] for a, b, _ in self.edges)


def random_regular_graph(n: int, d: int, seed: int | None = None, max_tries: int = 1000) -> Graph:
    """Uniform-ish random d-regular simple graph via the configuration model with rejection."""
    if (n * d) % 2:
        raise ValueError("n * d must be even")
    rng = np.random.default_rng(seed)
    for _ in range(max_tries):
        stubs = rng.permutation(np.repeat(np.arange(n), d))
        pairs = stubs.reshape(-1, 2)
        if np.any(pairs[:, 0] == pairs[:, 1]):
            continue
        edges = {tuple(sorted(map(int, p))) for p in pairs}
        if len(edges) == len(pairs):
            return Graph.from_edges(n, sorted(edges))
    raise RuntimeError("failed to sample a simple regular graph")


def cut_values(graph: Graph) -> np.ndarray:
    """C(x) for all 2^n bitstrings x (bit i of x = side of node i)."""
    idx = np.arange(2 ** graph.num_nodes, dtype=np.int64)
    c = np.zeros(idx.size)
    for a, b, w in graph.edges:
        c += w * (((idx >> a) ^ (idx >> b)) & 1)
    return c


def brute_force_maxcut(graph: Graph) -> tuple[float, list[int]]:
    c = cut_values(graph)
    best = c.max()
    return float(best), [int(i) for i in np.flatnonzero(np.isclose(c, best))]


def maxcut_hamiltonian(graph: Graph) -> PauliSum:
    """C = Σ_(ij) w_ij (1 - Z_i Z_j) / 2 as a Pauli sum."""
    H = PauliSum()
    for a, b, w in graph.edges:
        H += PauliSum.from_sparse([("", w / 2), (f"Z{a} Z{b}", -w / 2)])
    return H


def qaoa_circuit(graph: Graph, gammas, betas, measure: bool = False) -> Circuit:
    n = graph.num_nodes
    qc = Circuit(n, name=f"QAOA(p={len(gammas)})")
    qc.h(range(n))
    for gamma, beta in zip(gammas, betas, strict=True):
        for a, b, w in graph.edges:
            # exp(-i γ w (1 - Z_a Z_b)/2) = e^{-iγw/2} · RZZ(-γ w)
            qc.rzz(-gamma * w, a, b)
            qc.global_phase -= gamma * w / 2
        for q in range(n):
            qc.rx(2 * beta, q)
    if measure:
        qc.measure_all()
    return qc


def qaoa_statevector(graph: Graph, gammas, betas, costs: np.ndarray | None = None) -> np.ndarray:
    n = graph.num_nodes
    costs = cut_values(graph) if costs is None else costs
    psi = np.full(2 ** n, 2 ** (-n / 2), dtype=complex)
    for gamma, beta in zip(gammas, betas, strict=True):
        psi *= np.exp(-1j * gamma * costs)
        rx = gates.rx(2 * beta)
        for q in range(n):
            psi = K.apply_unitary(psi, rx, (q,), (), n)
    return psi.ravel()


def qaoa_expectation(graph: Graph, gammas, betas, costs: np.ndarray | None = None) -> float:
    costs = cut_values(graph) if costs is None else costs
    psi = qaoa_statevector(graph, gammas, betas, costs)
    return float(np.dot(np.abs(psi) ** 2, costs))


@dataclass
class QAOAResult:
    p: int
    gammas: np.ndarray
    betas: np.ndarray
    expectation: float
    max_cut: float
    optimal_probability: float  # probability of sampling a maximum cut

    @property
    def approximation_ratio(self) -> float:
        return self.expectation / self.max_cut


def _result(graph, costs, best, x, p) -> QAOAResult:
    gammas, betas = x[:p], x[p:]
    psi = qaoa_statevector(graph, gammas, betas, costs)
    probs = np.abs(psi) ** 2
    exp = float(np.dot(probs, costs))
    opt = float(probs[np.isclose(costs, best)].sum())
    return QAOAResult(p, np.array(gammas), np.array(betas), exp, best, opt)


def optimize_qaoa(graph: Graph, p: int, restarts: int = 10, seed: int | None = None,
                  initial: np.ndarray | None = None) -> QAOAResult:
    """Maximise <C> over (γ, β) ∈ R^{2p}."""
    rng = np.random.default_rng(seed)
    costs = cut_values(graph)
    best_cut = float(costs.max())

    def neg(x):
        return -qaoa_expectation(graph, x[:p], x[p:], costs)

    starts = [initial] if initial is not None else []
    starts += [np.concatenate([rng.uniform(0, np.pi, p), rng.uniform(0, np.pi / 2, p)])
               for _ in range(restarts if initial is None else max(1, restarts // 4))]
    best = None
    for x0 in starts:
        res = minimize(neg, x0, method="L-BFGS-B")
        if best is None or res.fun < best.fun:
            best = res
    return _result(graph, costs, best_cut, best.x, p)


def interp_schedule(graph: Graph, p_max: int, seed: int | None = None) -> list[QAOAResult]:
    """Optimise p = 1..p_max, warm-starting each depth with INTERP."""
    results = [optimize_qaoa(graph, 1, restarts=20, seed=seed)]
    for p in range(1, p_max):
        prev = results[-1]
        g = _interp(prev.gammas)
        b = _interp(prev.betas)
        results.append(optimize_qaoa(graph, p + 1, restarts=8, seed=seed,
                                     initial=np.concatenate([g, b])))
    return results


def _interp(x: np.ndarray) -> np.ndarray:
    p = len(x)
    padded = np.concatenate([[0.0], x, [0.0]])
    i = np.arange(1, p + 2)
    return (i - 1) / p * padded[i - 1] + (p - i + 1) / p * padded[i]
