#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
================================================================================
BANC DE TESTS UNITAIRES & AUDIT INDÉPENDANT : Pipeline QIT 6 Qubits
================================================================================
Vérifications indépendantes (sans dépendance externe hors numpy et unittest) :
  1. Contractions tensorielles apply_gate vs produit matriciel Kronecker 64x64
     sur états complexes non diagonaux intriqués (tous qubits et paires).
  2. Complétude Kraus sum K†K = I et reconstruction exacte du multiplicateur
     de Schur sur les régimes limites (gamma -> 0, fort déphasage, c = ±1).
  3. Équivalence entre le circuit cohérent 6Q et la mesure projective explicite
     de Bell à 4 branches avec corrections classiques X^m Z^n.
  4. Identité du Twirl de Pauli et formule de Horodecki.
  5. Invariance complète de la sphère de Bloch logique dans les sous-espaces DFS.
  6. Robustesse des gardes d'entrée (NaN, Inf, bornes physiques, dimensions).

Exécution : python3 test_qit_teleportation_foundation.py -v
"""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
import sys
from types import ModuleType
import unittest

import numpy as np


def load_benchmark_module() -> ModuleType:
    """Charge qit_teleportation_benchmark ou détecte automatiquement le script local."""
    try:
        return importlib.import_module("qit_teleportation_benchmark")
    except ModuleNotFoundError:
        current_file = Path(__file__).resolve()
        for candidate in sorted(current_file.parent.glob("*.py")):
            if candidate == current_file:
                continue
            text = candidate.read_text(encoding="utf-8", errors="ignore")
            if "def run_teleportation_protocol(" in text and "def apply_gate(" in text:
                spec = importlib.util.spec_from_file_location(candidate.stem, candidate)
                if spec is not None and spec.loader is not None:
                    module = importlib.util.module_from_spec(spec)
                    sys.modules[candidate.stem] = module
                    spec.loader.exec_module(module)
                    return module
        raise ModuleNotFoundError(
            "Impossible de localiser 'qit_teleportation_benchmark.py' dans le répertoire courant."
        )


qit = load_benchmark_module()


def random_haar_unitary(rng: np.random.Generator, dim: int) -> np.ndarray:
    """Génère une matrice unitaire distribuée selon la mesure de Haar via décomposition QR."""
    z = rng.normal(size=(dim, dim)) + 1.0j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    diag_r = np.diag(r)
    phases = diag_r / np.where(np.abs(diag_r) > 0.0, np.abs(diag_r), 1.0)
    return (q @ np.diag(phases)).astype(qit.C_DTYPE)


def random_mixed_state(rng: np.random.Generator, dim: int) -> np.ndarray:
    """Génère une matrice densité aléatoire complexe non diagonale (ensemble de Ginibre)."""
    g = rng.normal(size=(dim, dim)) + 1.0j * rng.normal(size=(dim, dim))
    rho = g @ g.conj().T
    return (rho / np.trace(rho)).astype(qit.C_DTYPE)


class TestTensorContractionEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(2026)
        self.rho_mat = random_mixed_state(self.rng, 2 ** qit.N_QUBITS)
        self.rho_tensor = self.rho_mat.reshape((2,) * (2 * qit.N_QUBITS))

    def test_single_qubit_gates_all_positions(self) -> None:
        for q in range(qit.N_QUBITS):
            u1 = random_haar_unitary(self.rng, 2)
            out_t = qit.apply_gate(self.rho_tensor, u1, [q]).reshape(64, 64)
            out_m = qit.apply_gate_matrix_reference(self.rho_mat, u1, [q])
            np.testing.assert_allclose(out_t, out_m, atol=1e-12)

    def test_all_ordered_two_qubit_pairs_including_non_adjacent(self) -> None:
        u2 = random_haar_unitary(self.rng, 4)
        for q0 in range(qit.N_QUBITS):
            for q1 in range(qit.N_QUBITS):
                if q0 == q1:
                    continue
                out_t = qit.apply_gate(self.rho_tensor, u2, [q0, q1]).reshape(64, 64)
                out_m = qit.apply_gate_matrix_reference(self.rho_mat, u2, [q0, q1])
                np.testing.assert_allclose(out_t, out_m, atol=1e-12)

    def test_invalid_qubit_indices_rejected(self) -> None:
        with self.assertRaises(ValueError):
            qit.apply_gate(self.rho_tensor, qit.GATE_CX, [2, 2])
        with self.assertRaises(ValueError):
            qit.apply_gate(self.rho_tensor, qit.HADAMARD, [6])
        with self.assertRaises(ValueError):
            qit.apply_gate(self.rho_tensor, qit.HADAMARD, [-1])


class TestSchurKrausChannel(unittest.TestCase):
    def test_kraus_completeness_and_schur_reconstruction_across_regimes(self) -> None:
        gammas = (0.0, 1e-14, 1e-8, 0.25, 1.0, 10.0, 25.0)
        correlations = (-1.0, -0.75, 0.0, 0.5, 1.0)
        for gamma in gammas:
            for c in correlations:
                schur = qit.compute_dephasing_schur_matrix(gamma, c)
                kraus = qit.schur_to_kraus_operators(schur)

                # 1. Complétude CPTP : sum K_alpha^\dagger K_alpha == I_4
                trace_err = qit.compute_kraus_trace_error(kraus)
                self.assertLess(trace_err, 1e-14, f"Échec complétude pour gamma={gamma}, c={c}")

                # 2. Reconstruction exacte du multiplicateur de Schur : sum |diag(K_alpha)|^2 -> M
                reconstructed = sum(
                    np.outer(np.diag(k), np.diag(k).conj()).real for k in kraus
                )
                np.testing.assert_allclose(
                    reconstructed,
                    schur,
                    atol=1e-13,
                    err_msg=f"Divergence Schur pour gamma={gamma}, c={c}",
                )


class TestTeleportationPhysicsAndBellBranches(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(98765)

    def test_explicit_four_branch_bell_measurement_equivalence(self) -> None:
        """
        Vérifie que le circuit cohérent 6Q donne exactement le même état réduit sur Bob
        que la projection explicite sur les 16 états de Bell bipartites suivie des
        corrections classiques X^m Z^n.
        """
        rho_in = random_mixed_state(self.rng, qit.D_SYS)
        kraus = qit.schur_to_kraus_operators(qit.compute_dephasing_schur_matrix(0.45, -0.35))

        rho_circuit = qit.run_teleportation_protocol(rho_in, kraus)

        # Préparation de l'état 6Q avant mesure de Bell
        rho_full = np.zeros((2,) * 12, dtype=qit.C_DTYPE)
        rho_full[:, :, 0, 0, 0, 0, :, :, 0, 0, 0, 0] = rho_in.reshape(2, 2, 2, 2)
        for a, b in ((2, 4), (3, 5)):
            rho_full = qit.apply_gate(rho_full, qit.HADAMARD, [a])
            rho_full = qit.apply_gate(rho_full, qit.GATE_CX, [a, b])
        rho_full = sum(qit.apply_gate(rho_full, k, [4, 5]) for k in kraus)

        # Base de Bell 1-paire : |beta_{m,n}> = (Z^n X^m (x) I) |Phi+>
        phi_plus = np.array([1.0, 0.0, 0.0, 1.0], dtype=qit.C_DTYPE) / np.sqrt(2.0)
        bell_1pair = {}
        for m in (0, 1):
            for n in (0, 1):
                op = (qit.SIGMA_Z if n else qit.I2) @ (qit.SIGMA_X if m else qit.I2)
                bell_1pair[(m, n)] = np.kron(op, qit.I2) @ phi_plus

        # Réorganisation des axes (0, 1, 2, 3, 4, 5) -> ((0, 2), (1, 3), (4, 5))
        rho_grouped = np.transpose(
            rho_full, (0, 2, 1, 3, 4, 5, 6, 8, 7, 9, 10, 11)
        ).reshape(4, 4, 4, 4, 4, 4)

        rho_postselected = np.zeros((4, 4), dtype=qit.C_DTYPE)
        for m0 in (0, 1):
            for n0 in (0, 1):
                b0 = bell_1pair[(m0, n0)]
                corr0 = (qit.SIGMA_X if m0 else qit.I2) @ (qit.SIGMA_Z if n0 else qit.I2)
                for m1 in (0, 1):
                    for n1 in (0, 1):
                        b1 = bell_1pair[(m1, n1)]
                        corr1 = (qit.SIGMA_X if m1 else qit.I2) @ (qit.SIGMA_Z if n1 else qit.I2)
                        corr_bob = np.kron(corr0, corr1)
                        branch_bob = np.einsum(
                            "a,b,acbdij,c,d->ij",
                            b0.conj(), b1.conj(), rho_grouped, b0, b1,
                            optimize=True,
                        )
                        rho_postselected += corr_bob @ branch_bob @ corr_bob.conj().T

        np.testing.assert_allclose(rho_circuit, rho_postselected, atol=1e-12)

    def test_pauli_twirl_and_horodecki_identity(self) -> None:
        schur = qit.compute_dephasing_schur_matrix(0.7, 0.3)
        kraus = qit.schur_to_kraus_operators(schur)
        noise_chan = qit.make_kraus_channel(kraus)
        twirled_chan = qit.pauli_twirl_channel(noise_chan)

        rho_test = random_mixed_state(self.rng, qit.D_SYS)
        out_tele = qit.run_teleportation_protocol(rho_test, kraus)
        out_twirl = twirled_chan(rho_test)
        np.testing.assert_allclose(out_tele, out_twirl, atol=1e-12)

        j_tele = qit.compute_choi_matrix_from_map(lambda r: qit.run_teleportation_protocol(r, kraus))
        f_ent = qit.entanglement_fidelity(j_tele)
        f_avg = qit.average_fidelity_horodecki(f_ent)
        f_mc, f_sem = qit.vectorized_haar_fidelities(j_tele, self.rng, 4000)
        self.assertLess(abs(f_mc - f_avg), 4.0 * f_sem)

    def test_full_2d_dfs_subspace_preservation(self) -> None:
        gamma = 3.5
        subspaces = (
            (1.0, np.array([0.0, 1.0, 0.0, 0.0], dtype=qit.C_DTYPE), np.array([0.0, 0.0, 1.0, 0.0], dtype=qit.C_DTYPE)),
            (-1.0, np.array([1.0, 0.0, 0.0, 0.0], dtype=qit.C_DTYPE), np.array([0.0, 0.0, 0.0, 1.0], dtype=qit.C_DTYPE)),
        )
        for c_val, ket_0l, ket_1l in subspaces:
            kraus = qit.schur_to_kraus_operators(qit.compute_dephasing_schur_matrix(gamma, c_val))
            chan = qit.make_kraus_channel(kraus)
            for _ in range(25):
                coeffs = self.rng.normal(size=2) + 1.0j * self.rng.normal(size=2)
                coeffs /= np.linalg.norm(coeffs)
                psi_l = coeffs[0] * ket_0l + coeffs[1] * ket_1l
                rho_l = np.outer(psi_l, psi_l.conj())
                np.testing.assert_allclose(chan(rho_l), rho_l, atol=1e-12)


class TestDefensiveGuards(unittest.TestCase):
    def test_parameter_and_shape_validation(self) -> None:
        for bad_gamma in (-1e-6, float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                qit.compute_dephasing_schur_matrix(bad_gamma, 0.0)

        for bad_c in (-1.01, 1.01, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                qit.compute_dephasing_schur_matrix(0.5, bad_c)

        with self.assertRaises(ValueError):
            qit.run_teleportation_protocol(np.eye(2, dtype=qit.C_DTYPE))

        with self.assertRaises(ValueError):
            qit.run_teleportation_protocol(np.eye(4, dtype=qit.C_DTYPE), [])

        with self.assertRaises(ValueError):
            qit.run_teleportation_protocol(np.eye(4, dtype=qit.C_DTYPE), [np.eye(2, dtype=qit.C_DTYPE)])

        with self.assertRaises(FloatingPointError):
            bad_rho = np.eye(4, dtype=qit.C_DTYPE)
            bad_rho[0, 0] = np.nan
            qit.run_teleportation_protocol(bad_rho)

        with self.assertRaises(ValueError):
            qit.run_teleportation_benchmark(qit.BenchmarkConfig(gamma=0.5, correlation=0.5, samples=0), quiet=True)


if __name__ == "__main__":
    unittest.main()
