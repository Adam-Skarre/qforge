"""Quantum circuits: an ordered list of instructions with a fluent builder API."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

import numpy as np

from qforge import gates

__all__ = ["Instruction", "Circuit", "QasmExportError"]


class QasmExportError(ValueError):
    """Raised when a circuit uses an operation with no OpenQASM 2 equivalent."""


@dataclass(frozen=True, eq=False)
class Instruction:
    """One operation in a circuit.

    Exactly one of ``matrix``, ``table`` (basis permutation) or ``diagonal``
    is set for unitary operations. ``measure``/``reset``/``barrier`` carry
    none of them.
    """

    name: str
    targets: tuple[int, ...]
    controls: tuple[int, ...] = ()
    params: tuple[float, ...] = ()
    matrix: np.ndarray | None = None
    table: np.ndarray | None = None
    diagonal: np.ndarray | None = None
    clbits: tuple[int, ...] = ()
    condition: tuple[tuple[int, ...], int] | None = None

    @property
    def qubits(self) -> tuple[int, ...]:
        return self.controls + self.targets

    @property
    def is_unitary(self) -> bool:
        return self.matrix is not None or self.table is not None or self.diagonal is not None

    def inverse(self) -> Instruction:
        if self.matrix is not None and self.name == "u":
            theta, phi, lam = self.params
            return replace(self, matrix=self.matrix.conj().T, params=(-theta, -lam, -phi))
        if self.matrix is not None:
            return replace(self, name=_dagger(self.name), matrix=self.matrix.conj().T,
                           params=tuple(-p for p in self.params) if self.name in _NEGATABLE else self.params)
        if self.table is not None:
            return replace(self, name=_dagger(self.name), table=np.argsort(self.table))
        if self.diagonal is not None:
            return replace(self, name=_dagger(self.name), diagonal=self.diagonal.conj())
        if self.name == "barrier":
            return self
        raise ValueError(f"cannot invert non-unitary instruction {self.name!r}")


_SELF_INVERSE = {"id", "x", "y", "z", "h", "cx", "cy", "cz", "ch", "swap", "ccx", "cswap", "mcx", "mcz"}
_NEGATABLE = {"rx", "ry", "rz", "p", "cp", "crx", "cry", "crz", "rzz", "mcp"}
_DAGGER_PAIRS = {"s": "sdg", "sdg": "s", "t": "tdg", "tdg": "t", "sx": "sxdg", "sxdg": "sx"}


def _dagger(name: str) -> str:
    if name in _SELF_INVERSE or name in _NEGATABLE:
        return name
    if name in _DAGGER_PAIRS:
        return _DAGGER_PAIRS[name]
    return name[:-1] if name.endswith("†") else name + "†"


class Circuit:
    """A quantum circuit on ``num_qubits`` qubits and ``num_clbits`` classical bits.

    Builder methods return ``self`` so calls can be chained::

        bell = Circuit(2).h(0).cx(0, 1)
    """

    def __init__(self, num_qubits: int, num_clbits: int = 0, name: str = "circuit"):
        if num_qubits < 1:
            raise ValueError("a circuit needs at least one qubit")
        self.num_qubits = num_qubits
        self.num_clbits = num_clbits
        self.name = name
        self.global_phase = 0.0
        self.instructions: list[Instruction] = []

    # ------------------------------------------------------------------ core
    def append(self, instruction: Instruction) -> Circuit:
        for q in instruction.qubits:
            if not 0 <= q < self.num_qubits:
                raise IndexError(f"qubit {q} out of range for {self.num_qubits}-qubit circuit")
        if len(set(instruction.qubits)) != len(instruction.qubits):
            raise ValueError(f"{instruction.name}: repeated qubit in {instruction.qubits}")
        for c in instruction.clbits:
            if not 0 <= c < self.num_clbits:
                raise IndexError(f"clbit {c} out of range ({self.num_clbits} clbits)")
        self.instructions.append(instruction)
        return self

    def _gate(self, name, matrix, targets, controls=(), params=()) -> Circuit:
        return self.append(Instruction(name, tuple(targets), tuple(controls),
                                       tuple(float(p) for p in params), matrix=matrix))

    # ------------------------------------------------------- 1-qubit gates
    def id(self, q: int) -> Circuit:
        return self._gate("id", gates.I, (q,))

    def x(self, q: int) -> Circuit:
        return self._gate("x", gates.X, (q,))

    def y(self, q: int) -> Circuit:
        return self._gate("y", gates.Y, (q,))

    def z(self, q: int) -> Circuit:
        return self._gate("z", gates.Z, (q,))

    def h(self, q: int | Iterable[int]) -> Circuit:
        for qq in _as_list(q):
            self._gate("h", gates.H, (qq,))
        return self

    def s(self, q: int) -> Circuit:
        return self._gate("s", gates.S, (q,))

    def sdg(self, q: int) -> Circuit:
        return self._gate("sdg", gates.SDG, (q,))

    def t(self, q: int) -> Circuit:
        return self._gate("t", gates.T, (q,))

    def tdg(self, q: int) -> Circuit:
        return self._gate("tdg", gates.TDG, (q,))

    def sx(self, q: int) -> Circuit:
        return self._gate("sx", gates.SX, (q,))

    def rx(self, theta: float, q: int) -> Circuit:
        return self._gate("rx", gates.rx(theta), (q,), params=(theta,))

    def ry(self, theta: float, q: int) -> Circuit:
        return self._gate("ry", gates.ry(theta), (q,), params=(theta,))

    def rz(self, theta: float, q: int) -> Circuit:
        return self._gate("rz", gates.rz(theta), (q,), params=(theta,))

    def p(self, lam: float, q: int) -> Circuit:
        return self._gate("p", gates.phase(lam), (q,), params=(lam,))

    def u(self, theta: float, phi: float, lam: float, q: int) -> Circuit:
        return self._gate("u", gates.u(theta, phi, lam), (q,), params=(theta, phi, lam))

    # ------------------------------------------------------ multi-qubit gates
    def cx(self, control: int, target: int) -> Circuit:
        return self._gate("cx", gates.X, (target,), (control,))

    def cy(self, control: int, target: int) -> Circuit:
        return self._gate("cy", gates.Y, (target,), (control,))

    def cz(self, control: int, target: int) -> Circuit:
        return self._gate("cz", gates.Z, (target,), (control,))

    def ch(self, control: int, target: int) -> Circuit:
        return self._gate("ch", gates.H, (target,), (control,))

    def cp(self, lam: float, control: int, target: int) -> Circuit:
        return self._gate("cp", gates.phase(lam), (target,), (control,), (lam,))

    def crx(self, theta: float, control: int, target: int) -> Circuit:
        return self._gate("crx", gates.rx(theta), (target,), (control,), (theta,))

    def cry(self, theta: float, control: int, target: int) -> Circuit:
        return self._gate("cry", gates.ry(theta), (target,), (control,), (theta,))

    def crz(self, theta: float, control: int, target: int) -> Circuit:
        return self._gate("crz", gates.rz(theta), (target,), (control,), (theta,))

    def rzz(self, theta: float, a: int, b: int) -> Circuit:
        return self._gate("rzz", gates.rzz(theta), (a, b), params=(theta,))

    def swap(self, a: int, b: int) -> Circuit:
        return self._gate("swap", gates.SWAP, (a, b))

    def ccx(self, c1: int, c2: int, target: int) -> Circuit:
        return self._gate("ccx", gates.X, (target,), (c1, c2))

    def cswap(self, control: int, a: int, b: int) -> Circuit:
        return self._gate("cswap", gates.SWAP, (a, b), (control,))

    def mcx(self, controls: Sequence[int], target: int) -> Circuit:
        """Multi-controlled X (Toffoli generalisation)."""
        name = {0: "x", 1: "cx", 2: "ccx"}.get(len(controls), "mcx")
        return self._gate(name, gates.X, (target,), tuple(controls))

    def mcz(self, controls: Sequence[int], target: int) -> Circuit:
        name = {0: "z", 1: "cz"}.get(len(controls), "mcz")
        return self._gate(name, gates.Z, (target,), tuple(controls))

    def mcp(self, lam: float, controls: Sequence[int], target: int) -> Circuit:
        name = {0: "p", 1: "cp"}.get(len(controls), "mcp")
        return self._gate(name, gates.phase(lam), (target,), tuple(controls), (lam,))

    def unitary(self, matrix: np.ndarray, qubits: Sequence[int],
                controls: Sequence[int] = (), name: str = "U") -> Circuit:
        """Arbitrary unitary on ``qubits`` (``qubits[0]`` = most significant factor)."""
        m = np.asarray(matrix, dtype=np.complex128)
        if m.shape != (1 << len(qubits),) * 2:
            raise ValueError(f"matrix shape {m.shape} does not match {len(qubits)} qubits")
        if not gates.is_unitary(m, atol=1e-8):
            raise ValueError("matrix is not unitary")
        return self._gate(name, m, tuple(qubits), tuple(controls))

    def permutation(self, table: Sequence[int], qubits: Sequence[int],
                    controls: Sequence[int] = (), name: str = "perm") -> Circuit:
        """Reversible classical map |x> -> |table[x]> on a register (little-endian)."""
        t = np.asarray(table, dtype=np.int64)
        if t.shape != (1 << len(qubits),) or not np.array_equal(np.sort(t), np.arange(t.size)):
            raise ValueError("table must be a permutation of range(2**len(qubits))")
        return self.append(Instruction(name, tuple(qubits), tuple(controls), table=t))

    def diagonal(self, phases: Sequence[complex], qubits: Sequence[int],
                 controls: Sequence[int] = (), name: str = "diag") -> Circuit:
        """Diagonal unitary: |x> -> phases[x] |x> on a register (little-endian)."""
        d = np.asarray(phases, dtype=np.complex128)
        if d.shape != (1 << len(qubits),) or not np.allclose(np.abs(d), 1.0):
            raise ValueError("phases must be 2**len(qubits) unit-modulus numbers")
        return self.append(Instruction(name, tuple(qubits), tuple(controls), diagonal=d))

    # ----------------------------------------------------- non-unitary ops
    def measure(self, qubit: int | Sequence[int], clbit: int | Sequence[int]) -> Circuit:
        for q, c in zip(_as_list(qubit), _as_list(clbit), strict=True):
            self.append(Instruction("measure", (q,), clbits=(c,)))
        return self

    def measure_all(self) -> Circuit:
        """Measure every qubit q into clbit q, adding classical bits if needed."""
        self.num_clbits = max(self.num_clbits, self.num_qubits)
        return self.measure(range(self.num_qubits), range(self.num_qubits))

    def reset(self, q: int) -> Circuit:
        return self.append(Instruction("reset", (q,)))

    def barrier(self, *qubits: int) -> Circuit:
        qs = tuple(qubits) if qubits else tuple(range(self.num_qubits))
        return self.append(Instruction("barrier", qs))

    def c_if(self, clbits: int | Sequence[int], value: int) -> Circuit:
        """Condition the most recent instruction on classical bits equal to ``value``.

        ``clbits[0]`` is the least significant bit of ``value``.
        """
        bits = tuple(_as_list(clbits))
        for c in bits:
            if not 0 <= c < self.num_clbits:
                raise IndexError(f"clbit {c} out of range")
        last = self.instructions.pop()
        if not last.is_unitary:
            raise ValueError("only unitary instructions can be classically conditioned")
        self.instructions.append(replace(last, condition=(bits, int(value))))
        return self

    # ------------------------------------------------------- composition
    def compose(self, other: Circuit, qubits: Sequence[int] | None = None,
                controls: Sequence[int] = (), clbits: Sequence[int] | None = None) -> Circuit:
        """Append ``other`` mapped onto ``qubits`` of this circuit.

        With ``controls``, every gate of ``other`` (and its global phase) is
        additionally controlled on those qubits, which is how controlled
        subroutines such as controlled-Grover iterations are built.
        """
        qmap = list(range(other.num_qubits)) if qubits is None else list(qubits)
        cmap = list(range(other.num_clbits)) if clbits is None else list(clbits)
        if len(qmap) != other.num_qubits:
            raise ValueError("qubit mapping has the wrong length")
        controls = tuple(controls)
        for ins in other.instructions:
            if controls and not (ins.is_unitary or ins.name == "barrier"):
                raise ValueError("cannot control a circuit containing measurements or resets")
            if controls and ins.name == "barrier":
                continue
            cond = None
            if ins.condition is not None:
                cond = (tuple(cmap[c] for c in ins.condition[0]), ins.condition[1])
            new = replace(
                ins,
                name=ins.name if not controls else _controlled_name(ins.name, len(controls)),
                targets=tuple(qmap[q] for q in ins.targets),
                controls=controls + tuple(qmap[q] for q in ins.controls),
                clbits=tuple(cmap[c] for c in ins.clbits),
                condition=cond,
            )
            self.append(new)
        if other.global_phase:
            if controls:
                self.mcp(other.global_phase, controls[:-1], controls[-1])
            else:
                self.global_phase += other.global_phase
        return self

    def inverse(self) -> Circuit:
        inv = Circuit(self.num_qubits, self.num_clbits, name=self.name + "†")
        inv.instructions = [ins.inverse() for ins in reversed(self.instructions)]
        inv.global_phase = -self.global_phase
        return inv

    def power(self, k: int) -> Circuit:
        out = Circuit(self.num_qubits, self.num_clbits, name=f"{self.name}^{k}")
        for _ in range(k):
            out.compose(self)
        return out

    def copy(self) -> Circuit:
        c = Circuit(self.num_qubits, self.num_clbits, self.name)
        c.instructions = list(self.instructions)
        c.global_phase = self.global_phase
        return c

    # ------------------------------------------------------------ analysis
    def to_matrix(self) -> np.ndarray:
        """The circuit's unitary (2^n x 2^n), computed by evolving all basis states at once."""
        from qforge.statevector import evolve

        if any(not (i.is_unitary or i.name == "barrier") or i.condition for i in self.instructions):
            raise ValueError("to_matrix() needs a purely unitary circuit")
        n = self.num_qubits
        batch = np.eye(1 << n, dtype=np.complex128).reshape((2,) * n + (1 << n,))
        return evolve(batch, self, n).reshape(1 << n, 1 << n)

    def count_ops(self) -> dict[str, int]:
        return dict(Counter(i.name for i in self.instructions))

    @property
    def size(self) -> int:
        return sum(1 for i in self.instructions if i.name != "barrier")

    def depth(self) -> int:
        level = [0] * self.num_qubits
        for ins in self.instructions:
            if ins.name == "barrier":
                top = max(level[q] for q in ins.qubits)
                for q in ins.qubits:
                    level[q] = top
                continue
            top = max(level[q] for q in ins.qubits) + 1
            for q in ins.qubits:
                level[q] = top
        return max(level)

    @property
    def num_nonlocal_gates(self) -> int:
        return sum(1 for i in self.instructions if i.is_unitary and len(i.qubits) > 1)

    def __len__(self) -> int:
        return len(self.instructions)

    def __repr__(self) -> str:
        return (f"Circuit(name={self.name!r}, qubits={self.num_qubits}, clbits={self.num_clbits}, "
                f"size={self.size}, depth={self.depth()})")

    def __str__(self) -> str:
        return self.draw()

    # ------------------------------------------------------------ drawing
    def draw(self) -> str:
        """Unicode circuit diagram."""
        from qforge.drawing import draw

        return draw(self)

    # ----------------------------------------------------------- export
    def to_qasm(self) -> str:
        """Export as OpenQASM 2.0 using only gates from the standard ``qelib1.inc``."""
        from qforge.qasm import to_qasm

        return to_qasm(self)


def _controlled_name(name: str, extra: int) -> str:
    table = {"x": ["cx", "ccx"], "cx": ["ccx"], "z": ["cz"], "y": ["cy"], "h": ["ch"],
             "p": ["cp"], "rx": ["crx"], "ry": ["cry"], "rz": ["crz"], "swap": ["cswap"]}
    if name in table and extra <= len(table[name]):
        return table[name][extra - 1]
    return "c" * extra + name if len(name) < 6 else "c-" + name


def _as_list(x: int | Iterable[int]) -> list[int]:
    if isinstance(x, (int, np.integer)):
        return [int(x)]
    return [int(v) for v in x]
