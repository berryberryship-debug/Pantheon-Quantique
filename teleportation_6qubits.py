#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
================================================================================
QIT PIPELINE BENCHMARK: Bipartite Quantum Teleportation (Strict 6-Qubit Register)
================================================================================

Architecture :
  - Registre quantique fixe à 6 qubits (dim = 64) :
      * [0, 1] : Charlie (état source à téléporter)
      * [2, 3] : Alice (demi-paires de Bell)
      * [4, 5] : Bob (demi-paires de Bell soumises au canal de bruit)
  - Modélisation du bruit : déphasage corrélé résolu exactement via multiplicateur
    de Schur et conversion en opérateurs de Kraus diagonaux.
  - Tenseurs d'ordre 12 (shape (2,)*12) manipulés par contractions locales tensordot/einsum.
  - Caractérisation par dualité de Choi-Jamiołkowski, Twirl de Pauli et Monte-Carlo Haar vectorisé.

Dépendance : numpy >= 1.23
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import math
import sys
from typing import Callable, Final, List, Optional, Sequence, Tuple

import numpy as np
import numpy.typing as npt

# =============================================================================
# 0. CONSTANTES GLOBALES, ALGÈBRE DE PAULI ET INVARIANTS NUMÉRIQUES
# =============================================================================
C_DTYPE: Final = np.complex128
F_DTYPE: Final = np.float64
N_QUBITS: Final[int] = 6
D_SYS: Final[int] = 4  # Dimension de l'espace de Hilbert bipartite (2 qubits)

REAL_TOL: Final[float] = 1e-12
PSD_TOL: Final[float] = 1e-11
TRACE_TOL: Final[float] = 1e-10

# --- Portes mono-qubit ---
I2: Final[npt.NDArray[np.complex128]] = np.eye(2, dtype=C_DTYPE)
SIGMA_X: Final[npt.NDArray[np.complex128]] = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=C_DTYPE)
SIGMA_Y: Final[npt.NDArray[np.complex128]] = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=C_DTYPE)
SIGMA_Z: Final[npt.NDArray[np.complex128]] = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=C_DTYPE)
HADAMARD: Final[npt.NDArray[np.complex128]] = (
    np.array([[1.0, 1.0], [1.0, -1.0]], dtype=C_DTYPE) / np.sqrt(2.0)
)

# --- Portes deux-qubits ---
GATE_CX: Final[npt.NDArray[np.complex128]] = np.array([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
    [0.0, 0.0, 1.0, 0.0],
], dtype=C_DTYPE)
GATE_CZ: Final[npt.NDArray[np.complex128]] = np.diag([1.0, 1.0, 1.0, -1.0]).astype(C_DTYPE)

# --- Base complète des opérateurs de Pauli ---
PAULI_1Q: Final[Tuple[npt.NDArray[np.complex128], ...]] = (I2, SIGMA_X, SIGMA_Y, SIGMA_Z)
PAULI_2Q: Final[Tuple[npt.NDArray[np.complex128], ...]] = tuple(
    np.kron(a, b) for a in PAULI_1Q for b in PAULI_1Q
)

# Valeurs propres de Z pour le calcul de Schur sur |00>, |01>, |10>, |11>
BINARY_SECTORS: Final[Tuple[Tuple[int, int], ...]] = ((0, 0), (0, 1), (1, 0), (1, 1))
Z_EIGENVALUES: Final[npt.NDArray[np.float64]] = np.array([
    [1.0 - 2.0 * b for b in sector] for sector in BINARY_SECTORS
], dtype=F_DTYPE)

# État de Bell maximal vectorisé |Phi+> = (1/sqrt(d)) sum |i>|i>
BELL_STATE_MAX: Final[npt.NDArray[np.complex128]] = (
    np.eye(D_SYS, dtype=C_DTYPE).reshape(D_SYS * D_SYS) / np.sqrt(D_SYS)
)

# Verrouillage mémoire en lecture seule
for _arr in (
    I2, SIGMA_X, SIGMA_Y, SIGMA_Z, HADAMARD, GATE_CX, GATE_CZ,
    *PAULI_2Q, Z_EIGENVALUES, BELL_STATE_MAX
):
    _arr.flags.writeable = False

KrausList = List[npt.NDArray[np.complex128]]


# =============================================================================
# 1. MODÈLES DE CONFIGURATION ET STRUCTURES DE DONNÉES
# =============================================================================
@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    gamma: float
    correlation: float
    seed: int = 20261213
    samples: int = 1000
    tolerance: float = 1e-9


@dataclass(frozen=True, slots=True)
class BenchmarkMetrics:
    gamma: float
    correlation: float
    f_entanglement: float
    f_analytic: float
    f_average: float
    f_monte_carlo: float
    f_monte_carlo_sem: float
    monte_carlo_z_score: float
    classical_threshold: float
    choi_cp_defect: float
    choi_tp_defect: float
    dfs_plus1_fidelity: float
    dfs_minus1_fidelity: float
    checks_passed: int
    checks_total: int


# =============================================================================
# 2. ALGÈBRE QUANTIQUE & CONTRACTION TENSORIELLE
# =============================================================================
def hermitize(matrix: np.ndarray) -> np.ndarray:
    return 0.5 * (matrix + matrix.conj().T)


def apply_gate(
    rho_tensor: np.ndarray,
    unitary: np.ndarray,
    qubit_indices: Sequence[int],
) -> np.ndarray:
    """
    Applique la transformation U rho U† par contraction directe de tenseurs.
    Le tenseur d'état a une forme (2,)*12 correspondant à 6 indices de ligne
    et 6 indices de colonne.
    """
    k = len(qubit_indices)
    u_tensor = unitary.reshape((2,) * (2 * k))
    row_axes = list(qubit_indices)
    col_axes = [q + N_QUBITS for q in qubit_indices]
    inner_axes = list(range(k, 2 * k))

    # Contraction U rho
    contracted = np.tensordot(u_tensor, rho_tensor, axes=(inner_axes, row_axes))
    contracted = np.moveaxis(contracted, list(range(k)), row_axes)

    # Contraction (U rho) U†
    contracted = np.tensordot(u_tensor.conj(), contracted, axes=(inner_axes, col_axes))
    return np.moveaxis(contracted, list(range(k)), col_axes)


def validate_density_matrix(rho: np.ndarray, name: str = "rho") -> np.ndarray:
    arr = np.asarray(rho, dtype=C_DTYPE)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"{name} doit être une matrice carrée 2D; reçu {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise FloatingPointError(f"Valeurs non finies détectées dans {name}.")
    return arr


def validate_kraus_map(kraus_ops: Sequence[np.ndarray], name: str = "kraus") -> KrausList:
    if not kraus_ops:
        raise ValueError(f"L'ensemble d'opérateurs de Kraus '{name}' est vide.")
    validated: KrausList = []
    for idx, k in enumerate(kraus_ops):
        k_arr = np.asarray(k, dtype=C_DTYPE)
        if k_arr.shape != (D_SYS, D_SYS):
            raise ValueError(f"{name}[{idx}] forme {k_arr.shape} invalide ; attendu {(D_SYS, D_SYS)}.")
        if not np.all(np.isfinite(k_arr)):
            raise FloatingPointError(f"{name}[{idx}] contient des valeurs non-finies.")
        validated.append(k_arr)
    return validated


def compute_kraus_trace_error(kraus_ops: Sequence[np.ndarray]) -> float:
    ops = validate_kraus_map(kraus_ops)
    completeness = sum(k.conj().T @ k for k in ops)
    return float(np.linalg.norm(completeness - np.eye(D_SYS, dtype=C_DTYPE)))


# =============================================================================
# 3. MODÉLISATION DU BRUIT GKSL (SCHUR & KRAUS)
# =============================================================================
def validate_physical_parameters(gamma: float, correlation: float) -> float:
    if not np.isfinite(gamma) or gamma < 0.0:
        raise ValueError(f"Le taux de déphasage gamma doit être fini et >= 0 ; reçu {gamma}.")
    if not np.isfinite(correlation) or abs(correlation) > 1.0 + REAL_TOL:
        raise ValueError(f"Le facteur de corrélation spatiale c doit être dans [-1, 1] ; reçu {correlation}.")
    return float(np.clip(correlation, -1.0, 1.0))


def compute_dephasing_schur_matrix(gamma: float, correlation: float) -> np.ndarray:
    c = validate_physical_parameters(gamma, correlation)
    diff = (Z_EIGENVALUES[None, :, :] - Z_EIGENVALUES[:, None, :]) / 2.0
    quad = (diff ** 2).sum(axis=-1) + 2.0 * c * diff[..., 0] * diff[..., 1]
    return np.exp(-2.0 * gamma * quad)


def schur_to_kraus_operators(schur_matrix: np.ndarray) -> KrausList:
    eigvals, eigvecs = np.linalg.eigh(schur_matrix)
    if eigvals.min() < -PSD_TOL:
        raise ValueError(f"Multiplicateur de Schur non PSD : lambda_min = {eigvals.min():.3e}.")
    return [
        np.diag(np.sqrt(np.maximum(lam, 0.0)) * eigvecs[:, idx]).astype(C_DTYPE)
        for idx, lam in enumerate(eigvals)
        if lam > REAL_TOL
    ]


def make_kraus_channel(kraus_ops: Sequence[np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    validated = validate_kraus_map(kraus_ops)

    def channel(rho: np.ndarray) -> np.ndarray:
        return sum(k @ rho @ k.conj().T for k in validated)

    return channel


# =============================================================================
# 4. PROTOCOLE DE TÉLÉPORTATION STRICTEMENT LIMITÉ À 6 QUBITS
# =============================================================================
def run_teleportation_protocol(
    rho_charlie: np.ndarray,
    bob_noise_kraus: Optional[Sequence[np.ndarray]] = None,
) -> np.ndarray:
    """
    Exécute le protocole de téléportation 2 qubits sur un registre tensoriel 6 qubits.
    Évite toute matrice globale 64x64 via une représentation (2,)*12.
    """
    rho_in = validate_density_matrix(rho_charlie, "rho_charlie")
    if rho_in.shape != (D_SYS, D_SYS):
        raise ValueError(f"rho_charlie doit être de dimension {(D_SYS, D_SYS)} ; reçu {rho_in.shape}.")

    # Initialisation de l'état : rho_charlie (x) |0000><0000|
    ancilla_vac = np.zeros((16, 16), dtype=C_DTYPE)
    ancilla_vac[0, 0] = 1.0
    rho_full = np.kron(rho_in, ancilla_vac).reshape((2,) * (2 * N_QUBITS))

    # 1. Paires de Bell Alice-Bob : (2,4) et (3,5)
    for a, b in ((2, 4), (3, 5)):
        rho_full = apply_gate(rho_full, HADAMARD, [a])
        rho_full = apply_gate(rho_full, GATE_CX, [a, b])

    # 2. Canal de bruit CPTP sur le sous-système de Bob [4, 5]
    if bob_noise_kraus is not None:
        validated_noise = validate_kraus_map(bob_noise_kraus, "bob_noise_kraus")
        rho_full = sum(apply_gate(rho_full, k, [4, 5]) for k in validated_noise)

    # 3. Mesure conjointe de Bell Charlie-Alice : (0,2) et (1,3)
    for c, a in ((0, 2), (1, 3)):
        rho_full = apply_gate(rho_full, GATE_CX, [c, a])
        rho_full = apply_gate(rho_full, HADAMARD, [c])

    # 4. Corrections unitaires classiques (CX et CZ) sur Bob [4, 5]
    for c, a, b in ((0, 2, 4), (1, 3, 5)):
        rho_full = apply_gate(rho_full, GATE_CX, [a, b])
        rho_full = apply_gate(rho_full, GATE_CZ, [c, b])

    # 5. Trace partielle sur Charlie et Alice (qubits 0, 1, 2, 3)
    # rho_full est reformaté en (16, 4, 16, 4) où les indices 1 et 3 correspondent à Bob
    return np.einsum("iaib->ab", rho_full.reshape(16, 4, 16, 4))


# =============================================================================
# 5. DUALITÉ DE CHOI, THÉORÈME DU TWIRL ET MONTE-CARLO VECTORISÉ
# =============================================================================
def compute_choi_matrix_from_map(superoperator: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Calcule la matrice de Choi normalisée J = (1/d) sum E(|i><j|) (x) |i><j|."""
    choi_dim = D_SYS * D_SYS
    j_mat = np.zeros((choi_dim, choi_dim), dtype=C_DTYPE)
    for i in range(D_SYS):
        for j in range(D_SYS):
            e_ij = np.zeros((D_SYS, D_SYS), dtype=C_DTYPE)
            e_ij[i, j] = 1.0
            j_mat += np.kron(superoperator(e_ij), e_ij)
    return j_mat / float(D_SYS)


def audit_choi_matrix(choi_matrix: np.ndarray) -> Tuple[float, float]:
    arr = hermitize(np.asarray(choi_matrix, dtype=C_DTYPE))
    min_eigval = float(np.linalg.eigvalsh(arr).min())
    cp_defect = max(0.0, -min_eigval) if min_eigval < -PSD_TOL else 0.0
    partial_trace = np.einsum("aiaj->ij", choi_matrix.reshape(D_SYS, D_SYS, D_SYS, D_SYS))
    tp_defect = float(np.linalg.norm(partial_trace - np.eye(D_SYS, dtype=C_DTYPE) / D_SYS))
    return cp_defect, tp_defect


def pauli_twirl_channel(superoperator: Callable[[np.ndarray], np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    return lambda rho: sum(
        p.conj().T @ superoperator(p @ rho @ p.conj().T) @ p for p in PAULI_2Q
    ) / 16.0


def entanglement_fidelity(choi_matrix: np.ndarray) -> float:
    return float(np.real(BELL_STATE_MAX.conj() @ choi_matrix @ BELL_STATE_MAX))


def average_fidelity_horodecki(f_ent: float) -> float:
    return (D_SYS * f_ent + 1.0) / (D_SYS + 1.0)


def vectorized_haar_fidelities(
    choi_matrix: np.ndarray,
    rng: np.random.Generator,
    sample_count: int,
) -> Tuple[float, float]:
    """Échantillonnage Monte-Carlo vectorisé sur la mesure uniforme de Haar."""
    raw = rng.normal(size=(sample_count, D_SYS)) + 1.0j * rng.normal(size=(sample_count, D_SYS))
    psi = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    j_tensor = choi_matrix.reshape(D_SYS, D_SYS, D_SYS, D_SYS)

    # Contraction tensorielle globale de la fidélité <psi| E(|psi><psi|) |psi>
    fidelities = D_SYS * np.einsum(
        "abcd,na,nb,nc,nd->n",
        j_tensor, psi.conj(), psi, psi, psi.conj(),
        optimize=True,
    ).real

    mean = float(np.mean(fidelities))
    sem = float(np.std(fidelities, ddof=1) / np.sqrt(sample_count)) if sample_count > 1 else 0.0
    return mean, sem


# =============================================================================
# 6. MOTEUR D'AUDIT SCIENTIFIQUE INDUSTRIEL
# =============================================================================
class ScientificAuditor:
    def __init__(self, tolerance: float = 1e-9, quiet: bool = False) -> None:
        self.tolerance = tolerance
        self.quiet = quiet
        self.records: List[Tuple[str, bool, float]] = []

    def verify(self, label: str, residual: float, tol_override: Optional[float] = None) -> None:
        tol = tol_override if tol_override is not None else self.tolerance
        passed = bool(residual < tol)
        self.records.append((label, passed, float(residual)))
        if not self.quiet:
            tag = "PASS" if passed else "FAIL"
            print(f"  [{tag}] {label:<66} résidu = {residual:.2e}")

    @staticmethod
    def catches(exc_type: type, fn: Callable, *args, **kwargs) -> float:
        try:
            fn(*args, **kwargs)
        except exc_type:
            return 0.0
        except Exception:
            return 1.0
        return 1.0

    @property
    def passed_count(self) -> int:
        return sum(1 for _, p, _ in self.records if p)

    @property
    def total_count(self) -> int:
        return len(self.records)

    def is_successful(self) -> bool:
        return self.passed_count == self.total_count


# =============================================================================
# 7. EXÉCUTION DU BENCHMARK INDUSTRIEL
# =============================================================================
def run_teleportation_benchmark(config: BenchmarkConfig, quiet: bool = False) -> Tuple[int, BenchmarkMetrics]:
    auditor = ScientificAuditor(tolerance=config.tolerance, quiet=quiet)
    rng = np.random.default_rng(config.seed)

    if not quiet:
        print("=" * 80)
        print(" PIPELINE DE TÉLÉPORTATION QUANTIQUE BIPARTITE (STRICT 6 QUBITS)")
        print(f" gamma = {config.gamma:.4f} | c = {config.correlation:.4f} | seed = {config.seed} | samples = {config.samples}")
        print("=" * 80)

    # A. Limite unitaire (sans bruit)
    if not quiet:
        print("\nA. Limite Unitaire Idéale (Canal Parfait)")
    psi_bell = np.array([1.0, 0.0, 0.0, 1.0], dtype=C_DTYPE) / np.sqrt(2.0)
    rho_bell_out = run_teleportation_protocol(np.outer(psi_bell, psi_bell.conj()))
    fid_bell = float(np.real(psi_bell.conj() @ rho_bell_out @ psi_bell))
    auditor.verify("Téléportation d'état de Bell : fidélité = 1.0", abs(fid_bell - 1.0))

    psi_rand = rng.normal(size=D_SYS) + 1.0j * rng.normal(size=D_SYS)
    psi_rand /= np.linalg.norm(psi_rand)
    rho_rand_out = run_teleportation_protocol(np.outer(psi_rand, psi_rand.conj()))
    fid_rand = float(np.real(psi_rand.conj() @ rho_rand_out @ psi_rand))
    auditor.verify("Téléportation d'état de Haar aléatoire : fidélité = 1.0", abs(fid_rand - 1.0))

    # B. Modèle physique de déphasage spatialement corrélé
    if not quiet:
        print("\nB. Modélisation GKSL et Opérateurs de Kraus")
    schur_matrix = compute_dephasing_schur_matrix(config.gamma, config.correlation)
    kraus_ops = schur_to_kraus_operators(schur_matrix)
    noise_channel = make_kraus_channel(kraus_ops)
    j_noise = compute_choi_matrix_from_map(noise_channel)
    cp_noise, tp_noise = audit_choi_matrix(j_noise)

    auditor.verify("Multiplicateur de Schur : symétrie & diagonale unitaire",
                   float(np.linalg.norm(schur_matrix - schur_matrix.T) + np.linalg.norm(np.diag(schur_matrix) - 1.0)))
    auditor.verify("Opérateurs de Kraus : préservation de la trace", compute_kraus_trace_error(kraus_ops))
    auditor.verify("Canal de bruit : complètement positif (CP)", cp_noise)
    auditor.verify("Canal de bruit : trace-préservant (TP)", tp_noise)

    # C. Superopérateur effectif de téléportation sur 6 qubits
    if not quiet:
        print("\nC. Superopérateur Effectif de Téléportation")
    j_teleport = compute_choi_matrix_from_map(lambda r: run_teleportation_protocol(r, kraus_ops))
    cp_tele, tp_tele = audit_choi_matrix(j_teleport)
    auditor.verify("Téléportation globale 6Q : complètement positif (CP)", cp_tele)
    auditor.verify("Téléportation globale 6Q : trace-préservant (TP)", tp_tele)

    # D. Twirl de Pauli et fidélités analytiques
    if not quiet:
        print("\nD. Théorème du Twirl de Pauli & Fidélités")
    j_twirl = compute_choi_matrix_from_map(pauli_twirl_channel(noise_channel))
    auditor.verify("Théorème : Choi(téléportation) == Choi(bruit twirlé par Pauli)",
                   float(np.linalg.norm(j_teleport - j_twirl)))

    f_ent = entanglement_fidelity(j_teleport)
    f_analytic = float(schur_matrix.sum() / 16.0)
    auditor.verify("F_e mesuré == Formule exacte (1/16 sum M_xy)", abs(f_ent - f_analytic))

    f_avg = average_fidelity_horodecki(f_ent)
    classical_threshold = 2.0 / (D_SYS + 1.0)  # 0.4000 pour d=4
    if not quiet:
        print(f"      -> F_e = {f_ent:.4f} | F_avg (Horodecki) = {f_avg:.4f} | Seuil classique = {classical_threshold:.4f}")

    # E. Échantillonnage Monte-Carlo Haar vectorisé
    if not quiet:
        print("\nE. Monte-Carlo Vectorisé sur États de Haar")
    f_mc, f_mc_sem = vectorized_haar_fidelities(j_teleport, rng, config.samples)
    z_score = abs(f_mc - f_avg) / max(f_mc_sem, 1e-15)
    if not quiet:
        print(f"      -> F_MC = {f_mc:.4f} ± {f_mc_sem:.4f} | Horodecki = {f_avg:.4f} | z-score = {z_score:.2f}")
    auditor.verify("Accord statistique Monte-Carlo / Formule analytique (z < 4)", z_score, tol_override=4.0)

    # F. Sous-espaces non soumis à la décohérence (DFS)
    if not quiet:
        print("\nF. Sous-Espaces Invariants de Décohérence (DFS)")
    dfs_cases = (
        (1.0, "c = +1 : span{|01>, |10>}", np.array([0.0, 1.0, 1.0, 0.0], dtype=C_DTYPE) / np.sqrt(2.0)),
        (-1.0, "c = -1 : span{|00>, |11>}", np.array([1.0, 0.0, 0.0, 1.0], dtype=C_DTYPE) / np.sqrt(2.0)),
    )
    dfs_fidelities: List[float] = []
    for c_val, label, state_vec in dfs_cases:
        kraus_dfs = schur_to_kraus_operators(compute_dephasing_schur_matrix(config.gamma, c_val))
        rho_in_dfs = np.outer(state_vec, state_vec.conj())
        rho_direct_out = make_kraus_channel(kraus_dfs)(rho_in_dfs)
        fid_direct = float(np.real(state_vec.conj() @ rho_direct_out @ state_vec))
        dfs_fidelities.append(fid_direct)

        rho_tele_out = run_teleportation_protocol(rho_in_dfs, kraus_dfs)
        fid_tele = float(np.real(state_vec.conj() @ rho_tele_out @ state_vec))

        # Décomposition spectrale sur les composantes de Pauli stabilisatrices
        j_dfs = compute_choi_matrix_from_map(make_kraus_channel(kraus_dfs))
        target_paulis = (PAULI_2Q[0], PAULI_2Q[15])  # I(x)I et Z(x)Z
        pauli_weights = [
            float(np.real(
                BELL_STATE_MAX.conj()
                @ np.kron(p, np.eye(D_SYS, dtype=C_DTYPE)).conj().T
                @ j_dfs
                @ np.kron(p, np.eye(D_SYS, dtype=C_DTYPE))
                @ BELL_STATE_MAX
            ))
            for p in target_paulis
        ]
        auditor.verify(f"DFS canal direct sans perte ({label})", abs(fid_direct - 1.0))
        auditor.verify(f"DFS téléportation == p_II + p_ZZ ({label})", abs(fid_tele - sum(pauli_weights)))
        if not quiet:
            print(f"      -> {label} : F_direct = {fid_direct:.4f} | F_teleport = {fid_tele:.4f}")

    # G. Monotonie physique et validations de garde
    if not quiet:
        print("\nG. Monotonie Physique & Assertions Défensives")
    previous_fe = 1.0 + 1e-12
    monotonicity_violation = 0.0
    for g_val in (0.0, 0.25, 0.5, 1.0, 2.0):
        fe_step = float(compute_dephasing_schur_matrix(g_val, config.correlation).sum() / 16.0)
        monotonicity_violation = max(monotonicity_violation, fe_step - previous_fe)
        previous_fe = fe_step
    auditor.verify("Monotonie stricte : F_e décroît avec gamma", monotonicity_violation, tol_override=1e-12)

    # Contrôles de validation des entrées
    auditor.verify("Rejet dimension d != 4 pour Charlie",
                   auditor.catches(ValueError, run_teleportation_protocol, np.eye(2, dtype=C_DTYPE)))
    auditor.verify("Rejet corrélation spatiale |c| > 1",
                   auditor.catches(ValueError, compute_dephasing_schur_matrix, 0.5, 1.5))
    auditor.verify("Rejet coefficient d'atténuation gamma < 0",
                   auditor.catches(ValueError, compute_dephasing_schur_matrix, -0.2, 0.5))
    auditor.verify("Rejet valeur non finie NaN dans gamma",
                   auditor.catches(ValueError, compute_dephasing_schur_matrix, float("nan"), 0.5))
    auditor.verify("Rejet opérateur de Kraus mal dimensionné",
                   auditor.catches(ValueError, run_teleportation_protocol, np.eye(4, dtype=C_DTYPE), [np.eye(2, dtype=C_DTYPE)]))

    metrics = BenchmarkMetrics(
        gamma=config.gamma,
        correlation=config.correlation,
        f_entanglement=f_ent,
        f_analytic=f_analytic,
        f_average=f_avg,
        f_monte_carlo=f_mc,
        f_monte_carlo_sem=f_mc_sem,
        monte_carlo_z_score=z_score,
        classical_threshold=classical_threshold,
        choi_cp_defect=cp_tele,
        choi_tp_defect=tp_tele,
        dfs_plus1_fidelity=dfs_fidelities[0],
        dfs_minus1_fidelity=dfs_fidelities[1],
        checks_passed=auditor.passed_count,
        checks_total=auditor.total_count,
    )

    exit_code = 0 if auditor.is_successful() else 1
    if not quiet:
        print("\n" + "=" * 80)
        print(f" BILAN AUDIT : {auditor.passed_count}/{auditor.total_count} contrôles satisfaits.")
        print("=" * 80)

    return exit_code, metrics


# =============================================================================
# 8. BALAYAGE PARAMÉTRIQUE (SWEEP)
# =============================================================================
def execute_correlation_sweep(gamma: float) -> None:
    print(f"\nBalayage de la corrélation spatiale c in [-1, 1] pour gamma = {gamma:.3f}")
    print("   c        F_e      F_avg    > Seuil classique (0.4000)")
    print("-" * 52)
    for c_val in np.linspace(-1.0, 1.0, 9):
        fe = float(compute_dephasing_schur_matrix(gamma, float(c_val)).sum() / 16.0)
        f_avg = average_fidelity_horodecki(fe)
        quantum_advantage = "OUI" if f_avg > 0.4000 else "NON"
        print(f" {c_val:+.2f}    {fe:.4f}    {f_avg:.4f}    {quantum_advantage}")


# =============================================================================
# 9. INTERFACE LIGNE DE COMMANDE (CLI) ET POINT D'ENTRÉE
# =============================================================================
def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark QIT Industriel : Téléportation 2 Qubits sous Bruit Corrélé (Registre 6 Qubits)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--gamma", type=float, default=0.5, help="Taux de déphasage global (gamma >= 0)")
    parser.add_argument("-c", "--correlation", type=float, default=0.6, help="Facteur de corrélation spatiale c in [-1, 1]")
    parser.add_argument("--seed", type=int, default=20261213, help="Graine aléatoire pour la reproductibilité")
    parser.add_argument("--samples", type=int, default=1000, help="Nombre d'états de Haar pour le Monte-Carlo")
    parser.add_argument("--sweep", action="store_true", help="Générer un tableau récapitulatif en balayant c")
    parser.add_argument("--json", action="store_true", help="Émission exclusive des résultats au format JSON")

    args = parser.parse_args(argv)

    try:
        config = BenchmarkConfig(
            gamma=args.gamma,
            correlation=args.correlation,
            seed=args.seed,
            samples=args.samples,
        )
        exit_code, metrics = run_teleportation_benchmark(config, quiet=args.json)

        if args.json:
            print(json.dumps(asdict(metrics), indent=2))
        elif args.sweep:
            execute_correlation_sweep(args.gamma)

        return exit_code

    except Exception as exc:
        print(f"\n[CRITICAL ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
