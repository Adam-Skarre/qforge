"""Statevector throughput: qforge's strided kernels vs. Qiskit's NumPy ``Statevector``.

Both are pure-Python/NumPy statevector simulators (no compiled Aer backend), so
this compares algorithms, not languages. Run:  python benchmarks/benchmark.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from qforge import Circuit, StatevectorSimulator


def layered_circuit(n: int, layers: int, seed: int = 0) -> Circuit:
    """Alternating layers of random single-qubit rotations and a CNOT brickwork."""
    rng = np.random.default_rng(seed)
    qc = Circuit(n)
    for layer in range(layers):
        for q in range(n):
            qc.u(*rng.uniform(0, np.pi, 3), q)
        for q in range(layer % 2, n - 1, 2):
            qc.cx(q, q + 1)
    return qc


def time_it(fn, repeat: int) -> float:
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def main(max_qubits: int = 22, layers: int = 6) -> list[dict]:
    try:
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Statevector as QiskitSV
    except ImportError:  # pragma: no cover
        QuantumCircuit = None
    rows = []
    for n in range(8, max_qubits + 1, 2):
        qc = layered_circuit(n, layers)
        repeat = 5 if n <= 16 else 2
        ours = time_it(lambda qc=qc: StatevectorSimulator().statevector(qc), repeat)
        row = {"qubits": n, "gates": qc.size, "qforge_s": ours}
        if QuantumCircuit is not None:
            qk = QuantumCircuit.from_qasm_str(qc.to_qasm())
            theirs = time_it(lambda qk=qk: QiskitSV.from_instruction(qk), repeat)
            row["qiskit_s"] = theirs
        rows.append(row)
        extra = ""
        if "qiskit_s" in row:
            extra = f"  qiskit {row['qiskit_s'] * 1e3:9.1f} ms  ({row['qiskit_s'] / ours:4.1f}x)"
        print(f"n={n:2d}  gates={qc.size:4d}  qforge {ours * 1e3:9.1f} ms{extra}", flush=True)
    return rows


if __name__ == "__main__":
    rows = main(int(sys.argv[1]) if len(sys.argv) > 1 else 22)
    out = Path(__file__).with_name("results.json")
    out.write_text(json.dumps(rows, indent=2))
    print(f"wrote {out}")
