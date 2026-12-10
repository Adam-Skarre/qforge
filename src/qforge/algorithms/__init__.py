"""Quantum algorithms implemented on top of the qforge simulator."""

from qforge.algorithms.error_correction import (
    average_logical_infidelity,
    logical_error_rate_bit_flip,
    repetition_decoder,
    repetition_encoder,
    shor_decoder,
    shor_encoder,
)
from qforge.algorithms.grover import (
    diffuser,
    grover_circuit,
    grover_operator,
    grover_search,
    optimal_iterations,
    phase_oracle,
    quantum_counting,
    success_probability,
)
from qforge.algorithms.hamiltonian_simulation import (
    exact_evolution,
    pauli_evolution,
    transverse_field_ising,
    trotter_circuit,
    trotter_error,
)
from qforge.algorithms.oracles import (
    bernstein_vazirani,
    boolean_oracle,
    deutsch_jozsa,
    simon,
    simon_oracle,
)
from qforge.algorithms.phase_estimation import estimate_phase, phase_estimation_circuit
from qforge.algorithms.protocols import ghz, superdense_coding, teleport, teleportation_circuit
from qforge.algorithms.qaoa import (
    Graph,
    brute_force_maxcut,
    interp_schedule,
    optimize_qaoa,
    qaoa_circuit,
    qaoa_expectation,
    random_regular_graph,
)
from qforge.algorithms.qft import dft_matrix, inverse_qft, qft
from qforge.algorithms.shor import find_order, order_finding_circuit, shor_factor
from qforge.algorithms.vqe import (
    VQE,
    estimate_expectation,
    hardware_efficient_ansatz,
    parameter_shift_gradient,
    uccsd_ansatz,
)

__all__ = [
    "estimate_phase",
    "phase_estimation_circuit",
    "ghz",
    "superdense_coding",
    "teleport",
    "teleportation_circuit",
    "dft_matrix",
    "inverse_qft",
    "qft",
    "find_order",
    "order_finding_circuit",
    "shor_factor",
    "average_logical_infidelity",
    "logical_error_rate_bit_flip",
    "repetition_decoder",
    "repetition_encoder",
    "shor_decoder",
    "shor_encoder",
    "diffuser",
    "grover_circuit",
    "grover_operator",
    "grover_search",
    "optimal_iterations",
    "phase_oracle",
    "quantum_counting",
    "success_probability",
    "exact_evolution",
    "pauli_evolution",
    "transverse_field_ising",
    "trotter_circuit",
    "trotter_error",
    "bernstein_vazirani",
    "boolean_oracle",
    "deutsch_jozsa",
    "simon",
    "simon_oracle",
    "Graph",
    "brute_force_maxcut",
    "interp_schedule",
    "optimize_qaoa",
    "qaoa_circuit",
    "qaoa_expectation",
    "random_regular_graph",
    "VQE",
    "estimate_expectation",
    "hardware_efficient_ansatz",
    "parameter_shift_gradient",
    "uccsd_ansatz",
]
