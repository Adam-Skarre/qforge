import numpy as np
import pytest

from qforge import Circuit

ONE_QUBIT = ["h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx"]
ONE_QUBIT_PARAM = ["rx", "ry", "rz", "p"]
TWO_QUBIT = ["cx", "cy", "cz", "ch", "swap"]
TWO_QUBIT_PARAM = ["cp", "crx", "cry", "crz", "rzz"]


def random_circuit(n: int, depth: int, rng: np.random.Generator, three_qubit: bool = True) -> Circuit:
    """Random circuit drawn from every exportable gate type."""
    qc = Circuit(n)
    for _ in range(depth):
        r = rng.random()
        if r < 0.35 or n == 1:
            getattr(qc, str(rng.choice(ONE_QUBIT)))(int(rng.integers(n)))
        elif r < 0.55:
            gate = str(rng.choice(ONE_QUBIT_PARAM))
            getattr(qc, gate)(float(rng.uniform(-np.pi, np.pi)), int(rng.integers(n)))
        elif r < 0.65:
            qc.u(*rng.uniform(-np.pi, np.pi, 3), int(rng.integers(n)))
        elif r < 0.8:
            a, b = rng.choice(n, 2, replace=False)
            getattr(qc, str(rng.choice(TWO_QUBIT)))(int(a), int(b))
        elif r < 0.92 or n < 3 or not three_qubit:
            a, b = rng.choice(n, 2, replace=False)
            getattr(qc, str(rng.choice(TWO_QUBIT_PARAM)))(float(rng.uniform(-np.pi, np.pi)), int(a), int(b))
        else:
            a, b, c = (int(v) for v in rng.choice(n, 3, replace=False))
            qc.ccx(a, b, c) if rng.random() < 0.5 else qc.cswap(a, b, c)
    return qc


@pytest.fixture
def rng():
    return np.random.default_rng(1234)
