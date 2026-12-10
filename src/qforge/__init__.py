"""qforge — quantum algorithms built from first principles.

A dependency-light (NumPy/SciPy) quantum computing toolkit: a statevector and
density-matrix simulator, noise channels, Pauli-operator algebra, and
implementations of the canonical quantum algorithms — from Deutsch–Jozsa to
Shor's factoring, VQE for molecular chemistry, and QAOA.
"""

from qforge.circuit import Circuit, Instruction, QasmExportError
from qforge.density import DensityMatrix, DensityMatrixSimulator, state_fidelity
from qforge.noise import (
    Channel,
    NoiseModel,
    amplitude_damping,
    bit_flip,
    depolarizing,
    phase_damping,
    phase_flip,
)
from qforge.pauli import PauliString, PauliSum
from qforge.statevector import Result, Statevector, StatevectorSimulator

__version__ = "0.1.0"

__all__ = [
    "Circuit", "Instruction", "QasmExportError",
    "Statevector", "StatevectorSimulator", "Result",
    "DensityMatrix", "DensityMatrixSimulator", "state_fidelity",
    "Channel", "NoiseModel", "amplitude_damping", "bit_flip", "depolarizing",
    "phase_damping", "phase_flip",
    "PauliString", "PauliSum",
    "__version__",
]
