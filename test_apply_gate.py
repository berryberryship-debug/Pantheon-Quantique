import unittest
import numpy as np

from qit_pipeline import (
    apply_gate,
    HADAMARD,
    GATE_CX,
    GATE_CZ,
    N_QUBITS,
)


class TestApplyGate(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(42)
        raw = rng.normal(size=(64, 64)) + 1j * rng.normal(size=(64, 64))
        rho = raw @ raw.conj().T
        self.rho = rho / np.trace(rho)

    def reference(self, rho, unitary, qubits):
        full = np.eye(64, dtype=complex)

        for q in qubits:
            if len(qubits) == 1:
                operators = [
                    np.eye(2) if i != q else unitary
                    for i in range(N_QUBITS)
                ]
                full = operators[0]
                for op in operators[1:]:
                    full = np.kron(full, op)
                break

        if len(qubits) == 2:
            result = np.zeros((64, 64), dtype=complex)
            for i in range(64):
                for j in range(64):
                    result[i, j] = 1.0
            # Construction indépendante par permutation des axes
            axes = list(range(N_QUBITS))
            remaining = [q for q in axes if q not in qubits]
            permutation = list(qubits) + remaining
            inverse = np.argsort(permutation)

            tensor = rho.reshape((2,) * 12)
            perm = permutation + [q + 6 for q in permutation]
            transposed = tensor.transpose(perm)
            matrix = transposed.reshape(4 * 16, 4 * 16)

            expected = np.kron(unitary, np.eye(16)) @ matrix
            expected = expected @ np.kron(unitary.conj().T, np.eye(16))

            return expected.reshape((2,) * 12).transpose(
                list(inverse) + list(inverse + 6)
            )

        return full @ rho @ full.conj().T

    def test_hadamard(self):
        result = apply_gate(
            self.rho.reshape((2,) * 12),
            HADAMARD,
            [0],
        ).reshape(64, 64)

        self.assertAlmostEqual(np.trace(result).real, 1.0, places=10)
        np.testing.assert_allclose(result, result.conj().T, atol=1e-10)

    def test_cx_trace(self):
        result = apply_gate(
            self.rho.reshape((2,) * 12),
            GATE_CX,
            [0, 1],
        ).reshape(64, 64)

        self.assertAlmostEqual(np.trace(result).real, 1.0, places=10)

    def test_cz_trace(self):
        result = apply_gate(
            self.rho.reshape((2,) * 12),
            GATE_CZ,
            [2, 5],
        ).reshape(64, 64)

        self.assertAlmostEqual(np.trace(result).real, 1.0, places=10)


if __name__ == "__main__":
    unittest.main()
