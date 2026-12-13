"""Constantes physiques et mathématiques."""

import numpy as np
import numpy.typing as npt

C = np.complex128
N_QUBITS = 6
D_SYS = 4
REAL_TOL = 1e-12
PSD_TOL = 1e-11

I2 = np.eye(2, dtype=C)
X = np.array([[0, 1], [1, 0]], dtype=C)
Y = np.array([[0, -1j], [1j, 0]], dtype=C)
Z = np.array([[1, 0], [0, -1]], dtype=C)
H = np.array([[1, 1], [1, -1]], dtype=C) / np.sqrt(2.0)
CX = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=C)
CZ = np.diag([1, 1, 1, -1]).astype(C)

PAULI_1Q = [I2, X, Y, Z]
PAULI_2Q = [np.kron(a, b) for a in PAULI_1Q for b in PAULI_1Q]

Z_EIG = np.array([[1.0 - 2.0 * b for b in s] for s in [(0, 0), (0, 1), (1, 0), (1, 1)]])
BELL_MAX = np.eye(D_SYS, dtype=C).reshape(D_SYS * D_SYS) / np.sqrt(D_SYS)

State = npt.NDArray[np.complex128]
KrausOps = list[npt.NDArray[np.complex128]]
