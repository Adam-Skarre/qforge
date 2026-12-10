"""Unicode circuit diagrams."""

from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from qforge.circuit import Circuit, Instruction

_X_LIKE = {"x", "cx", "ccx", "mcx"}
_Z_LIKE = {"cz", "mcz"}
_SWAP_LIKE = {"swap", "cswap"}


def format_angle(theta: float) -> str:
    """Pretty-print an angle, as a fraction of π when it is one."""
    if abs(theta) < 1e-12:
        return "0"
    frac = Fraction(theta / np.pi).limit_denominator(64)
    if abs(float(frac) * np.pi - theta) < 1e-9:
        num, den = frac.numerator, frac.denominator
        sign = "-" if num < 0 else ""
        num = abs(num)
        head = "π" if num == 1 else f"{num}π"
        return f"{sign}{head}" if den == 1 else f"{sign}{head}/{den}"
    return f"{theta:.3g}"


def _label(ins: Instruction, q: int) -> str:
    if q in ins.controls:
        return "●"
    name = ins.name
    if name == "measure":
        return "M"
    if name == "reset":
        return "|0⟩"
    if name == "barrier":
        return "░"
    if ins.controls and (name in _X_LIKE or (name.endswith("x") and set(name[:-1]) <= {"c"})):
        text = "⊕"
    elif name in _Z_LIKE:
        text = "●"
    elif name in _SWAP_LIKE:
        text = "×"
    else:
        base = name.upper() if len(name) <= 4 else name
        if ins.params:
            base += "(" + ",".join(format_angle(p) for p in ins.params) + ")"
        text = base
    if ins.condition is not None:
        bits, value = ins.condition
        where = ",".join(f"c{b}" for b in bits)
        text += f"[{where}={value}]"
    return text


def draw(circuit: Circuit) -> str:
    n = circuit.num_qubits
    level = [0] * n
    columns: list[list[Instruction]] = []
    for ins in circuit.instructions:
        lo, hi = min(ins.qubits), max(ins.qubits)
        col = max(level[lo:hi + 1])
        if col == len(columns):
            columns.append([])
        columns[col].append(ins)
        for q in range(lo, hi + 1):
            level[q] = col + 1

    names = [f"q{q}: " for q in range(n)]
    pad = max(len(s) for s in names)
    wires = [s.ljust(pad) for s in names]
    gaps = [" " * pad for _ in range(n - 1)]

    for col in columns:
        cells: dict[int, str] = {}
        cross: set[int] = set()
        links: set[int] = set()
        for ins in col:
            lo, hi = min(ins.qubits), max(ins.qubits)
            for q in ins.qubits:
                cells[q] = _label(ins, q)
            if ins.name != "barrier" and hi > lo:
                for q in range(lo, hi):
                    links.add(q)
                for q in range(lo + 1, hi):
                    if q not in ins.qubits:
                        cross.add(q)
        width = max([len(s) for s in cells.values()] + [1])
        for q in range(n):
            text = cells.get(q, "┼" if q in cross else "")
            wires[q] += "─" + text.center(width, "─") + "─"
        for q in range(n - 1):
            gaps[q] += " " + ("│" if q in links else "").center(width) + " "

    lines: list[str] = []
    for q in range(n):
        lines.append(wires[q] + "─")
        if q < n - 1:
            lines.append(gaps[q].rstrip())
    return "\n".join(lines)
