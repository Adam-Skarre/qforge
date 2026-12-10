"""Shor's factoring algorithm (quantum order finding + classical post-processing).

Register layout for factoring N with L = ceil(log2 N) bits:

* qubits ``0 .. t-1``      counting register, t = 2L (enough precision to
  recover any order r < N by continued fractions)
* qubits ``t .. t+L-1``    work register, initialised to |1>

Each controlled ``U^(2^k)`` (|y> -> |a^(2^k) y mod N>) is a reversible
classical permutation of the work register, applied as a single controlled
permutation gate. This is the oracle-level model used in textbooks: it is
exact, but it does not decompose modular multiplication into one- and
two-qubit gates (that would need about L + 2 extra ancilla qubits, e.g.
Beauregard's QFT-adder construction).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from qforge.algorithms.qft import inverse_qft
from qforge.circuit import Circuit
from qforge.statevector import StatevectorSimulator

__all__ = [
    "order_finding_circuit", "find_order", "shor_factor", "ShorResult", "OrderFindingAttempt",
    "classical_order", "continued_fraction_candidates",
]


def modular_multiplication_table(multiplier: int, modulus: int, num_bits: int) -> np.ndarray:
    """Permutation |y> -> |multiplier * y mod N> for y < N, identity for y >= N."""
    y = np.arange(2 ** num_bits)
    table = y.copy()
    table[:modulus] = (multiplier * y[:modulus]) % modulus
    return table


def order_finding_circuit(a: int, N: int, num_counting: int | None = None,
                          measure: bool = False) -> Circuit:
    if math.gcd(a, N) != 1:
        raise ValueError("a must be coprime to N")
    L = N.bit_length()
    t = 2 * L if num_counting is None else num_counting
    qc = Circuit(t + L, t if measure else 0, name=f"OrderFinding(a={a}, N={N})")
    work = list(range(t, t + L))
    qc.x(work[0])                       # |1> in the work register
    qc.h(range(t))
    for k in range(t):
        multiplier = pow(a, 2 ** k, N)
        qc.permutation(modular_multiplication_table(multiplier, N, L), work,
                       controls=(k,), name=f"×{multiplier} mod {N}")
    qc.compose(inverse_qft(t), qubits=list(range(t)))
    if measure:
        qc.measure(range(t), range(t))
    return qc


def classical_order(a: int, N: int) -> int:
    """Brute-force multiplicative order (for verification)."""
    r, x = 1, a % N
    while x != 1:
        x = (x * a) % N
        r += 1
    return r


def continued_fraction_candidates(measured: int, num_counting: int, N: int) -> list[int]:
    """Denominators of the convergents of measured / 2^t that are < N."""
    if measured == 0:
        return []
    out = []
    x = Fraction(measured, 2 ** num_counting)
    # walk the convergents of the continued fraction expansion
    h_prev, h, k_prev, k = 0, 1, 1, 0
    while True:
        a_i = math.floor(x)
        h_prev, h = h, a_i * h + h_prev
        k_prev, k = k, a_i * k + k_prev
        if k >= N:
            break
        if k > 0 and k not in out:
            out.append(k)
        frac = x - a_i
        if frac == 0:
            break
        x = 1 / frac
    return out


@dataclass
class OrderFindingAttempt:
    a: int
    measurements: list[int]
    order: int | None
    factors: tuple[int, int] | None
    note: str


@dataclass
class ShorResult:
    N: int
    factors: tuple[int, int] | None
    attempts: list[OrderFindingAttempt] = field(default_factory=list)
    classical_shortcut: str | None = None
    num_qubits: int = 0

    @property
    def success(self) -> bool:
        return self.factors is not None


def find_order(a: int, N: int, shots: int = 8, seed: int | np.random.Generator | None = None,
               num_counting: int | None = None) -> tuple[int | None, list[int], np.ndarray]:
    """Run quantum order finding once and post-process ``shots`` samples.

    Returns (order or None, measured integers, exact distribution of the counting register).
    """
    rng = np.random.default_rng(seed)
    qc = order_finding_circuit(a, N, num_counting)
    t = qc.num_qubits - N.bit_length()
    dist = StatevectorSimulator().statevector(qc).probabilities(list(range(t)))
    samples = [int(s) for s in rng.choice(dist.size, size=shots, p=dist / dist.sum())]
    r = 1
    for m in samples:
        for cand in continued_fraction_candidates(m, t, N):
            if pow(a, cand, N) == 1:
                r = math.lcm(r, cand)
                break
        else:  # no convergent works alone; keep the best denominator for the lcm trick
            cands = continued_fraction_candidates(m, t, N)
            if cands:
                r = math.lcm(r, cands[-1])
    if r > 1 and pow(a, r, N) == 1:
        # strip superfluous factors picked up by the lcm
        for p in sorted({p for p in range(2, r + 1) if r % p == 0}):
            while r % p == 0 and pow(a, r // p, N) == 1:
                r //= p
        return r, samples, dist
    return None, samples, dist


def _perfect_power(N: int) -> tuple[int, int] | None:
    for b in range(2, N.bit_length() + 1):
        root = round(N ** (1 / b))
        for c in (root - 1, root, root + 1):
            if c > 1 and c ** b == N:
                return c, b
    return None


def shor_factor(N: int, seed: int | None = None, max_attempts: int = 10, shots: int = 8,
                a: int | None = None) -> ShorResult:
    """Find a non-trivial factor pair of N.

    Classical reductions (even N, perfect powers) are handled first, exactly as
    in Shor's paper. If a randomly chosen ``a`` shares a factor with N the
    algorithm would get lucky classically; we record that and pick another
    ``a`` so that every reported factorisation actually comes from the
    quantum order-finding subroutine.
    """
    if N < 4:
        raise ValueError("N must be a composite number >= 4")
    rng = np.random.default_rng(seed)
    result = ShorResult(N, None, num_qubits=3 * N.bit_length())
    if N % 2 == 0:
        result.factors, result.classical_shortcut = (2, N // 2), "N is even"
        return result
    pp = _perfect_power(N)
    if pp:
        c, b = pp
        result.factors, result.classical_shortcut = (c, N // c), f"N = {c}^{b}"
        return result

    candidates = [a] if a is not None else []
    for _ in range(max_attempts):
        if candidates:
            base = candidates.pop()
        else:
            base = int(rng.integers(2, N - 1))
            if math.gcd(base, N) != 1:
                continue  # a lucky classical guess; draw again so the quantum part does the work
        r, samples, _ = find_order(base, N, shots=shots, seed=rng)
        if r is None:
            result.attempts.append(OrderFindingAttempt(base, samples, None, None,
                                                       "continued fractions found no valid order"))
            continue
        if r % 2:
            result.attempts.append(OrderFindingAttempt(base, samples, r, None, "order is odd"))
            continue
        y = pow(base, r // 2, N)
        if y == N - 1:
            result.attempts.append(OrderFindingAttempt(base, samples, r, None,
                                                       "a^(r/2) ≡ -1 (mod N)"))
            continue
        p, q = math.gcd(y - 1, N), math.gcd(y + 1, N)
        f = p if 1 < p < N else q
        factors = tuple(sorted((f, N // f)))
        result.attempts.append(OrderFindingAttempt(base, samples, r, factors, "success"))
        result.factors = factors
        return result
    return result
