"""OpenQASM 2.0 export (standard ``qelib1.inc`` gates only)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from qforge.circuit import QasmExportError

if TYPE_CHECKING:
    from qforge.circuit import Circuit, Instruction

# name -> (qasm name, number of controls the instruction must have)
_DIRECT = {
    "id": ("id", 0), "x": ("x", 0), "y": ("y", 0), "z": ("z", 0), "h": ("h", 0),
    "s": ("s", 0), "sdg": ("sdg", 0), "t": ("t", 0), "tdg": ("tdg", 0),
    "rx": ("rx", 0), "ry": ("ry", 0), "rz": ("rz", 0), "p": ("u1", 0), "u": ("u3", 0),
    "cx": ("cx", 1), "cy": ("cy", 1), "cz": ("cz", 1), "ch": ("ch", 1),
    "cp": ("cu1", 1), "crz": ("crz", 1), "ccx": ("ccx", 2),
}


def _q(i: int) -> str:
    return f"q[{i}]"


def _fmt(x: float) -> str:
    return repr(float(x))


def _lines(ins: Instruction) -> list[str]:
    name, ctrl, tgt = ins.name, list(ins.controls), list(ins.targets)
    if ins.condition is not None:
        raise QasmExportError("classically conditioned gates are not exported")
    if name == "measure":
        return [f"measure {_q(tgt[0])} -> c[{ins.clbits[0]}];"]
    if name == "reset":
        return [f"reset {_q(tgt[0])};"]
    if name == "barrier":
        return ["barrier " + ",".join(_q(q) for q in tgt) + ";"]
    if name in _DIRECT and _DIRECT[name][1] == len(ctrl):
        qname = _DIRECT[name][0]
        args = f"({','.join(_fmt(p) for p in ins.params)})" if ins.params else ""
        return [f"{qname}{args} " + ",".join(_q(q) for q in ctrl + tgt) + ";"]
    if name == "sx" and not ctrl:
        return [f"u3(pi/2,-pi/2,pi/2) {_q(tgt[0])};"]  # = SX up to global phase
    if name == "sxdg" and not ctrl:
        return [f"u3(-pi/2,-pi/2,pi/2) {_q(tgt[0])};"]
    if name == "crx" and len(ctrl) == 1:
        return [f"cu3({_fmt(ins.params[0])},-pi/2,pi/2) {_q(ctrl[0])},{_q(tgt[0])};"]
    if name == "cry" and len(ctrl) == 1:
        return [f"cu3({_fmt(ins.params[0])},0,0) {_q(ctrl[0])},{_q(tgt[0])};"]
    if name == "swap" and not ctrl:
        a, b = tgt
        return [f"cx {_q(a)},{_q(b)};", f"cx {_q(b)},{_q(a)};", f"cx {_q(a)},{_q(b)};"]
    if name == "cswap" and len(ctrl) == 1:
        c, (a, b) = ctrl[0], tgt
        return [f"cx {_q(b)},{_q(a)};", f"ccx {_q(c)},{_q(a)},{_q(b)};", f"cx {_q(b)},{_q(a)};"]
    if name == "rzz" and not ctrl:
        a, b = tgt
        return [f"cx {_q(a)},{_q(b)};", f"rz({_fmt(ins.params[0])}) {_q(b)};", f"cx {_q(a)},{_q(b)};"]
    raise QasmExportError(
        f"{name!r} with {len(ctrl)} control(s) has no qelib1.inc equivalent; "
        "decompose it before exporting"
    )


def to_qasm(circuit: Circuit) -> str:
    out = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{circuit.num_qubits}];"]
    if circuit.num_clbits:
        out.append(f"creg c[{circuit.num_clbits}];")
    if circuit.global_phase:
        out.append(f"// global phase: {circuit.global_phase!r}")
    for ins in circuit.instructions:
        out.extend(_lines(ins))
    return "\n".join(out) + "\n"
