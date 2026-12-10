"""Density-matrix simulator and noise channels."""

import itertools

import numpy as np
import pytest
from conftest import random_circuit

from qforge import (
    Circuit,
    DensityMatrix,
    DensityMatrixSimulator,
    NoiseModel,
    Statevector,
    amplitude_damping,
    bit_flip,
    depolarizing,
    phase_damping,
    phase_flip,
    state_fidelity,
)
from qforge.density import apply_channel

CHANNELS = [bit_flip(0.2), phase_flip(0.3), depolarizing(0.1), depolarizing(0.05, 2),
            amplitude_damping(0.4), phase_damping(0.25)]


@pytest.mark.parametrize("channel", CHANNELS, ids=lambda c: c.name)
def test_channels_are_trace_preserving(channel):
    assert channel.is_trace_preserving()


def test_noiseless_density_matrix_equals_pure_state(rng):
    for _ in range(10):
        qc = random_circuit(4, 30, rng)
        psi = Statevector.from_circuit(qc).data
        rho = DensityMatrixSimulator().evolve(qc)
        assert np.allclose(rho.data, np.outer(psi, psi.conj()))
        assert rho.purity() == pytest.approx(1.0)


def test_kernel_channel_matches_matrix_definition(rng):
    rho0 = DensityMatrixSimulator().evolve(random_circuit(3, 20, rng)).data
    for ch in CHANNELS:
        k = ch.num_qubits
        qubits = (2, 0)[:k]
        t = apply_channel(rho0.copy().reshape((2,) * 6), ch, qubits, 3).reshape(8, 8)
        # reference: embed Kraus operators densely, qubits[0] most significant factor
        ref = np.zeros((8, 8), complex)
        for K in ch.kraus:
            full = np.zeros((8, 8), complex)
            for x in range(8):
                sub = sum(((x >> q) & 1) << (k - 1 - i) for i, q in enumerate(qubits))
                for row in range(2 ** k):
                    y = x
                    for i, q in enumerate(qubits):
                        bit = (row >> (k - 1 - i)) & 1
                        y = (y & ~(1 << q)) | (bit << q)
                    full[y, x] += K[row, sub]
            ref += full @ rho0 @ full.conj().T
        assert np.allclose(t, ref)


def test_depolarizing_drives_to_maximally_mixed():
    rho = DensityMatrix.from_statevector(Statevector.from_circuit(Circuit(1).h(0)))
    t = rho.data.reshape(2, 2)
    for _ in range(200):
        t = apply_channel(t, depolarizing(0.1), (0,), 1)
    assert np.allclose(t, np.eye(2) / 2, atol=1e-6)


def test_amplitude_damping_relaxes_to_ground_state():
    t = DensityMatrix.from_statevector(Statevector.basis(1, 1)).data
    t = apply_channel(t, amplitude_damping(0.3), (0,), 1)
    assert t[1, 1].real == pytest.approx(0.7)


def test_measurement_dephases_and_reset_returns_zero():
    rho = DensityMatrixSimulator().evolve(Circuit(1, 1).h(0).measure(0, 0))
    assert np.allclose(rho.data, np.eye(2) / 2)
    rho = DensityMatrixSimulator().evolve(Circuit(2).h(0).cx(0, 1).reset(0))
    assert rho.probabilities([0])[0] == pytest.approx(1.0)


def test_partial_trace_of_bell_state_is_maximally_mixed():
    rho = DensityMatrixSimulator().evolve(Circuit(2).h(0).cx(0, 1))
    assert np.allclose(rho.partial_trace([0]).data, np.eye(2) / 2)
    sv = Statevector.from_circuit(Circuit(3).x(2).h(0))
    assert np.allclose(DensityMatrix(sv.data).partial_trace([2]).data, [[0, 0], [0, 1]])


def test_noisy_ghz_fidelity_decreases_with_noise():
    from qforge.algorithms import ghz

    ideal = Statevector.from_circuit(ghz(4))
    fids = [state_fidelity(DensityMatrixSimulator(NoiseModel.depolarizing(p)).evolve(ghz(4)), ideal)
            for p in (0.0, 0.001, 0.01, 0.03)]
    assert fids[0] == pytest.approx(1.0)
    assert all(a > b for a, b in itertools.pairwise(fids))


def test_readout_error_flips_bits():
    qc = Circuit(1, 1).measure(0, 0)
    counts = DensityMatrixSimulator(NoiseModel(readout_error=0.1), seed=4).run(qc, shots=20_000)
    assert counts["1"] / 20_000 == pytest.approx(0.1, abs=0.01)
