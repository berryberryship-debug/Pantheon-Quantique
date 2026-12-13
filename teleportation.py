#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
================================================================================
Benchmark de Téléportation Quantique Bipartite (2 Qubits) sous Bruit de Phase
Spatialement Corrélé (GKSL & Canaux CPTP)
================================================================================

Description Physique :
  Simulation ab initio d'un protocole standard de téléportation quantique pour
  un état à 2 qubits (d = 4, système composite Charlie -> Bob via Alice).
  Le canal subit un bruit d'environnement markovien caractérisé par une équation
  maîtresse de Gorini-Kossakowski-Sudarshan-Lindblad (GKSL) modélisant un
  déphasage local et corrélé (paramètre de corrélation de Pearson c in [-1, 1],
  facteur de couplage gamma = Gamma * Delta_t).

Cadre Théorique & Invariants :
  1. Représentation de Kraus & Dualité de Choi-Jamiołkowski :
     Ordre fixé canonique : J = (Lambda (x) id)(|Phi+><Phi+|), espace H_out (x) H_in.
     Condition CP : lambda_min(J) >= 0.
     Condition TP : Tr_out(J) = I_in / d.
  2. Équivalence Analytique Schur / Lindblad :
     Multiplicateur de Hadamard-Schur M_xy = exp(-2 gamma d^T C d) générant
     les opérateurs de Kraus diagonaux exacts.
  3. Symétrie de Parité & Sous-Espaces Invariants (DFS) :
     Protection passive du sous-espace singulet/antisymétrique {|01>, |10>}
     sous corrélation spatiale totale (c -> 1).
  4. Réduction de Pauli (Twirl) :
     Projection du canal effectif de téléportation sur la base des opérateurs de Bell.

Références :
  - Bennett et al., Phys. Rev. Lett. 70, 1895 (1993).
  - Gorini, Kossakowski, Sudarshan, J. Math. Phys. 17, 821 (1976); Lindblad, CMP 48, 119 (1976).
  - Horodecki, Horodecki, Horodecki, Phys. Rev. A 60, 1888 (1999).
  - Massar & Popescu, Phys. Rev. Lett. 74, 1259 (1995).
  - Lidar, Chuang, Whaley, Phys. Rev. Lett. 81, 2594 (1998) [Decoherence-Free Subspaces].

Dépendances : numpy (>= 1.20) uniquement.
"""

from __future__ import annotations

import argparse
import sys
from functools import lru_cache
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

# =============================================================================
# 0. CONSTANTES, ALGÈBRE DE PAULI ET ÉTATS CANONIQUES
# =============================================================================
C_DTYPE = np.complex128
F_DTYPE = np.float64
D_SYS: int = 4  # Dimension de l'espace de Hilbert (2 qubits)

# Tolérances numériques pour la physique des hautes énergies / QIT
REAL_TOL: float = 1e-12
PSD_TOL: float = 1e-11
TRACE_TOL: float = 1e-10

# Algèbre de Lie su(2) & projecteurs élémentaires
I2 = np.eye(2, dtype=C_DTYPE)
SIGMA_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=C_DTYPE)
SIGMA_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=C_DTYPE)
SIGMA_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=C_DTYPE)
HADAMARD = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=C_DTYPE) / np.sqrt(2.0)
PROJ_0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=C_DTYPE)
PROJ_1 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=C_DTYPE)
SIGMA_MINUS = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=C_DTYPE)  # Opérateur de descente

PAULI_BASIS_1Q = [I2, SIGMA_X, SIGMA_Y, SIGMA_Z]
PAULI_BASIS_2Q = [np.kron(a, b) for a in PAULI_BASIS_1Q for b in PAULI_BASIS_1Q]

# Configurations binaires et signatures d'hélicité Z
BINARY_SECTORS: List[Tuple[int, int]] = [(0, 0), (0, 1), (1, 0), (1, 1)]
PAULI_Z_TENSOR: Dict[Tuple[int, int], np.ndarray] = {
    (0, 0): np.kron(I2, I2),
    (0, 1): np.kron(I2, SIGMA_Z),
    (1, 0): np.kron(SIGMA_Z, I2),
    (1, 1): np.kron(SIGMA_Z, SIGMA_Z),
}
Z_EIGENVALUES = np.array([[1.0 - 2.0 * bit for bit in sector] for sector in BINARY_SECTORS])

# État d'intrication maximale de référence (|Phi+> normalisé)
BELL_STATE_MAX = np.eye(D_SYS, dtype=C_DTYPE).reshape(D_SYS * D_SYS) / np.sqrt(D_SYS)

# Protection d'invariance mémoire (lecture seule stricte)
for _matrix in [
    I2, SIGMA_X, SIGMA_Y, SIGMA_Z, HADAMARD, PROJ_0, PROJ_1, SIGMA_MINUS,
    *PAULI_BASIS_2Q, *PAULI_Z_TENSOR.values(), Z_EIGENVALUES, BELL_STATE_MAX
]:
    _matrix.flags.writeable = False


# =============================================================================
# 1. MOTEUR D'AUDIT, MÉTRIQUES ET VALIDATION NUMÉRIQUE
# =============================================================================
def _ensure_square(matrix: np.ndarray, identifier: str) -> np.ndarray:
    arr = np.asarray(matrix, dtype=C_DTYPE)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Tenseur non carré pour {identifier} : forme {arr.shape}.")
    return arr


def _assert_finite(matrix: np.ndarray, identifier: str) -> None:
    if not np.all(np.isfinite(matrix)):
        raise FloatingPointError(f"Divergence numérique (NaN/Inf) détectée dans {identifier}.")


def hermitize(matrix: np.ndarray) -> np.ndarray:
    """Projection orthogonale sur l'espace des opérateurs autoadjoints : (A + A^dagger)/2."""
    return 0.5 * (matrix + matrix.conj().T)


def get_hermiticity_residual(matrix: np.ndarray) -> float:
    matrix = np.asarray(matrix, dtype=C_DTYPE)
    return float(np.linalg.norm(matrix - matrix.conj().T))


def get_trace_residual(matrix: np.ndarray, target_trace: complex = 1.0) -> float:
    return float(abs(np.trace(matrix) - target_trace))


def get_positivity_residual(matrix: np.ndarray) -> float:
    """Mesure la violation de positivité semi-définie : max(0, -lambda_min)."""
    min_eigval = float(np.min(np.linalg.eigvalsh(hermitize(np.asarray(matrix, dtype=C_DTYPE)))))
    return float(max(0.0, -min_eigval)) if min_eigval < -PSD_TOL else 0.0


def validate_density_operator(
    rho: np.ndarray,
    dimension: Optional[int] = None,
    identifier: str = "rho",
    tolerance: float = TRACE_TOL,
) -> np.ndarray:
    """Valide les axiomes de von Neumann : hermitique, trace unité, spectre >= 0."""
    rho = _ensure_square(rho, identifier)
    _assert_finite(rho, identifier)
    if dimension is not None and rho.shape != (dimension, dimension):
        raise ValueError(f"Incohérence dimensionnelle pour {identifier} : attendu {(dimension, dimension)}, reçu {rho.shape}.")
    if get_hermiticity_residual(rho) > tolerance:
        raise ValueError(f"Violation d'hermiticité pour {identifier} : résidu {get_hermiticity_residual(rho):.3e}.")
    if get_trace_residual(rho) > tolerance:
        raise ValueError(f"Défaut de conservation de trace pour {identifier} : résidu {get_trace_residual(rho):.3e}.")
    if get_positivity_residual(rho) > 0.0:
        raise ValueError(f"Spectre non positif pour {identifier} : résidu {get_positivity_residual(rho):.3e}.")
    return hermitize(rho)


def validate_kraus_map(
    kraus_set: Sequence[np.ndarray],
    dimension: Optional[int] = None,
    identifier: str = "kraus_set",
    allow_empty: bool = False,
) -> List[np.ndarray]:
    """Valide les dimensions et la finitude d'un ensemble d'opérateurs de Kraus."""
    if kraus_set is None:
        raise ValueError(f"{identifier} ne peut être nul.")
    ops = list(kraus_set)
    if len(ops) == 0:
        if allow_empty:
            return []
        raise ValueError(f"{identifier} ne contient aucun opérateur.")
    validated = []
    for idx, k_op in enumerate(ops):
        k_op = np.asarray(k_op, dtype=C_DTYPE)
        if k_op.ndim != 2 or k_op.shape[0] != k_op.shape[1]:
            raise ValueError(f"{identifier}[{idx}] non carré : forme {k_op.shape}.")
        if dimension is not None and k_op.shape != (dimension, dimension):
            raise ValueError(f"{identifier}[{idx}] dimension invalide : {k_op.shape} != {(dimension, dimension)}.")
        _assert_finite(k_op, f"{identifier}[{idx}]")
        validated.append(k_op)
    return validated


# =============================================================================
# 2. PRODUITS TENSORIELS, PORTES LOGIQUES ET CIRCUITS
# =============================================================================
def embed_operator(num_qubits: int, target_ops: Dict[int, np.ndarray]) -> np.ndarray:
    """Construit un opérateur tensoriel global sur un registre à n qubits (big-endian)."""
    if not isinstance(num_qubits, int) or num_qubits < 1:
        raise ValueError(f"Dimension de registre invalide : n={num_qubits}.")
    for q_idx, op in target_ops.items():
        if not (0 <= q_idx < num_qubits):
            raise IndexError(f"Index hors registre : qubit {q_idx} pour n={num_qubits}.")
        if np.asarray(op).shape != (2, 2):
            raise ValueError(f"Opérateur mono-qubit attendu (2x2) pour le qubit {q_idx}.")
    acc = np.array([[1.0]], dtype=C_DTYPE)
    for q_idx in range(num_qubits):
        acc = np.kron(acc, target_ops.get(q_idx, I2))
    return acc


def embed_block_operator(num_qubits: int, block_op: np.ndarray, first_qubit: int) -> np.ndarray:
    """Intègre un opérateur biqubit 4x4 agissant sur les qubits contigus (first, first+1)."""
    if num_qubits < 2 or not (0 <= first_qubit <= num_qubits - 2):
        raise IndexError(f"Insertion de bloc invalide : first={first_qubit}, n={num_qubits}.")
    block_op = np.asarray(block_op, dtype=C_DTYPE)
    if block_op.shape != (4, 4):
        raise ValueError(f"Bloc local 4x4 requis ; forme reçue : {block_op.shape}.")
    dim_pre = 1 << first_qubit
    dim_post = 1 << (num_qubits - first_qubit - 2)
    return np.kron(np.kron(np.eye(dim_pre, dtype=C_DTYPE), block_op), np.eye(dim_post, dtype=C_DTYPE))


def controlled_gate(num_qubits: int, ctrl_qubit: int, tgt_qubit: int, unitary_1q: np.ndarray) -> np.ndarray:
    """Génère l'opérateur unitaire contrôlé : |0><0| (x) I + |1><1| (x) U."""
    if ctrl_qubit == tgt_qubit:
        raise ValueError("Les qubits de contrôle et de cible doivent être disjoints.")
    if not (0 <= ctrl_qubit < num_qubits and 0 <= tgt_qubit < num_qubits):
        raise IndexError(f"Indices quantiques invalides : ctrl={ctrl_qubit}, tgt={tgt_qubit}, n={num_qubits}.")
    return embed_operator(num_qubits, {ctrl_qubit: PROJ_0}) + embed_operator(num_qubits, {ctrl_qubit: PROJ_1, tgt_qubit: unitary_1q})


@lru_cache(maxsize=None)
def get_cached_gate(gate_type: str, num_qubits: int, qubit_a: int, qubit_b: Optional[int] = None) -> np.ndarray:
    """Cache pour matrices unitaires standard de registre."""
    if gate_type == "H":
        u_gate = embed_operator(num_qubits, {qubit_a: HADAMARD})
    elif gate_type in ("CX", "CZ"):
        if qubit_b is None:
            raise ValueError(f"La porte bipartite {gate_type} exige un indice cible explicite.")
        u_gate = controlled_gate(num_qubits, qubit_a, qubit_b, SIGMA_X if gate_type == "CX" else SIGMA_Z)
    else:
        raise ValueError(f"Porte quantique non reconnue : {gate_type}.")
    u_gate.flags.writeable = False
    return u_gate


def evolve_density(rho: np.ndarray, unitary_op: np.ndarray) -> np.ndarray:
    """Évolution unitaire : rho -> U * rho * U^dagger."""
    return unitary_op @ rho @ unitary_op.conj().T


# =============================================================================
# 3. THÉORIE DES SYSTÈMES OUVERTS : LINDBLAD, KRAUS & DÉPHASAGE CORRÉLÉ
# =============================================================================
def generate_liouvillian(lindblad_jumps: Sequence[np.ndarray], dim: int) -> np.ndarray:
    """
    Construit le superopérateur de Liouville L (en représentation vectorisée ligne) :
      L(rho) = sum_k L_k rho L_k^dagger - 1/2 {L_k^dagger L_k, rho}.
    """
    jumps = validate_kraus_map(lindblad_jumps, dimension=dim, identifier="lindblad_jumps", allow_empty=True)
    identity_dim = np.eye(dim, dtype=C_DTYPE)
    super_l = np.zeros((dim * dim, dim * dim), dtype=C_DTYPE)
    for jump in jumps:
        jump_dag_jump = jump.conj().T @ jump
        super_l += (
            np.kron(jump, jump.conj())
            - 0.5 * np.kron(jump_dag_jump, identity_dim)
            - 0.5 * np.kron(identity_dim, jump_dag_jump.T)
        )
    return super_l


def matrix_exponential_taylor(mat: np.ndarray, expansion_order: int = 24) -> np.ndarray:
    """
    Exponentielle de matrice stable par mise à l'échelle et élévation au carré (Scaling & Squaring).
    Garantit une précision analytique pour superopérateurs de dissipation.
    """
    norm_l1 = max(float(np.linalg.norm(mat, 1)), 1e-300)
    squaring_steps = max(0, int(np.ceil(np.log2(norm_l1))) + 1)
    scaled_mat = mat / (2 ** squaring_steps)
    accum = np.eye(mat.shape[0], dtype=C_DTYPE)
    term = np.eye(mat.shape[0], dtype=C_DTYPE)
    for order in range(1, expansion_order):
        term = term @ scaled_mat / order
        accum = accum + term
    for _ in range(squaring_steps):
        accum = accum @ accum
    return accum


def make_lindblad_channel(
    lindblad_jumps: Sequence[np.ndarray],
    evolution_time: float,
    dim: int,
) -> Callable[[np.ndarray], np.ndarray]:
    """Canal CPTP généré par un semigroupe dynamique markovien exp(t * L)."""
    if not np.isfinite(evolution_time) or evolution_time < 0.0:
        raise ValueError(f"Paramètre temporel physique t >= 0 requis ; reçu : {evolution_time}.")
    propagator = matrix_exponential_taylor(evolution_time * generate_liouvillian(lindblad_jumps, dim))

    def dynamic_channel(rho: np.ndarray) -> np.ndarray:
        rho = _ensure_square(rho, "rho")
        if rho.shape != (dim, dim):
            raise ValueError(f"Incompatibilité de dimension : {rho.shape} != {(dim, dim)}.")
        return (propagator @ rho.reshape(-1)).reshape(dim, dim)

    return dynamic_channel


def _validate_coupling_and_correlation(gamma: float, correlation: float) -> float:
    if not np.isfinite(gamma) or gamma < 0.0:
        raise ValueError(f"Paramètre de dissipation gamma >= 0 requis ; reçu : {gamma}.")
    if not np.isfinite(correlation) or abs(correlation) > 1.0 + REAL_TOL:
        raise ValueError(f"Coefficient de corrélation physique c in [-1, 1] requis ; reçu : {correlation}.")
    return float(np.clip(correlation, -1.0, 1.0))


def build_correlated_dephasing_jumps(gamma: float, correlation: float) -> List[np.ndarray]:
    """
    Décomposition spectrale du modèle de déphasage microscopique corrélé :
      L = sqrt(gamma * lambda_k) * sum_i v_{k,i} * Z_i.
    """
    correlation = _validate_coupling_and_correlation(gamma, correlation)
    z1_tensor, z2_tensor = np.kron(SIGMA_Z, I2), np.kron(I2, SIGMA_Z)
    coupling_matrix = np.array([[1.0, correlation], [correlation, 1.0]], dtype=F_DTYPE)
    eigvals, eigvecs = np.linalg.eigh(coupling_matrix)
    return [
        np.sqrt(gamma * eigvals[k]) * (eigvecs[0, k] * z1_tensor + eigvecs[1, k] * z2_tensor)
        for k in range(2) if eigvals[k] > REAL_TOL
    ]


def build_dephasing_schur_multiplier(gamma: float, correlation: float) -> np.ndarray:
    """Multiplicateur de Hadamard-Schur analytique pour l'amortissement des cohérences transverses."""
    correlation = _validate_coupling_and_correlation(gamma, correlation)
    schur_matrix = np.zeros((D_SYS, D_SYS), dtype=F_DTYPE)
    for alpha_idx in range(D_SYS):
        for beta_idx in range(D_SYS):
            diff = (Z_EIGENVALUES[beta_idx] - Z_EIGENVALUES[alpha_idx]) / 2.0
            schur_matrix[alpha_idx, beta_idx] = np.exp(-2.0 * gamma * (diff @ diff + 2.0 * correlation * diff[0] * diff[1]))
    np.fill_diagonal(schur_matrix, 1.0)
    return schur_matrix


def schur_to_kraus_map(schur_matrix: np.ndarray) -> List[np.ndarray]:
    """Théorème de Choi-Schur : factorisation spectrale d'une matrice PSD en opérateurs de Kraus diagonaux."""
    m_arr = np.asarray(schur_matrix, dtype=F_DTYPE)
    if not np.allclose(m_arr, m_arr.T, atol=REAL_TOL):
        raise ValueError("La matrice de Schur doit être rigoureusement symétrique.")
    if not np.allclose(np.diag(m_arr), 1.0, atol=REAL_TOL):
        raise ValueError("La condition de conservation de trace exige M_ii = 1.")
    eigvals, eigvecs = np.linalg.eigh(m_arr)
    if eigvals.min() < -PSD_TOL:
        raise ValueError(f"Violation de complète positivité (Schur non PSD) : lambda_min = {eigvals.min():.3e}.")
    kraus_ops = [
        np.diag(np.sqrt(val) * eigvecs[:, idx]).astype(C_DTYPE)
        for idx, val in enumerate(eigvals) if val > REAL_TOL
    ]
    if not kraus_ops:
        raise ValueError("Échec d'instanciation des opérateurs de Kraus.")
    return kraus_ops


def make_kraus_channel(kraus_set: Sequence[np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    """Transforme une collection d'opérateurs de Kraus en superopérateur évaluable."""
    validated_kraus = validate_kraus_map(kraus_set)
    dim = validated_kraus[0].shape[1]

    def channel(rho: np.ndarray) -> np.ndarray:
        rho = _ensure_square(rho, "rho")
        if rho.shape != (dim, dim):
            raise ValueError(f"Incohérence dimensionnelle : {rho.shape} != {(dim, dim)}.")
        accum = np.zeros_like(rho)
        for k_op in validated_kraus:
            accum += k_op @ rho @ k_op.conj().T
        return accum

    return channel


def compute_kraus_trace_error(kraus_set: Sequence[np.ndarray]) -> float:
    """Calcul de l'écart à l'isométrie (conservation de trace) : ||sum_k K_k^dagger K_k - I||."""
    ops = validate_kraus_map(kraus_set)
    dim = ops[0].shape[1]
    isometric_sum = sum(k.conj().T @ k for k in ops)
    return float(np.linalg.norm(isometric_sum - np.eye(dim, dtype=C_DTYPE)))


# =============================================================================
# 4. FORMALISME DE CHOI-JAMIOŁKOWSKI & RÉDUCTION DE PAULI
# =============================================================================
def compute_choi_matrix(channel: Callable[[np.ndarray], np.ndarray], dim: int = D_SYS) -> np.ndarray:
    """
    État de Choi normalisé sous convention canonique (sortie, référence) :
      J = (1 / d) * sum_{i,j} Lambda(|i><j|) (x) |i><j|.
    """
    choi_dim = dim * dim
    j_mat = np.zeros((choi_dim, choi_dim), dtype=C_DTYPE)
    for i_idx in range(dim):
        for j_idx in range(dim):
            basis_unit = np.zeros((dim, dim), dtype=C_DTYPE)
            basis_unit[i_idx, j_idx] = 1.0
            j_mat += np.kron(channel(basis_unit), basis_unit)
    return j_mat / float(dim)


def audit_choi_cptp(choi_mat: np.ndarray, dim: int = D_SYS) -> Tuple[float, float]:
    """
    Contrôle strict des invariants fondamentaux :
      - Complète Positivité : lambda_min(J) >= 0.
      - Préservation de Trace : Tr_out(J) = I_in / d.
    """
    choi_mat = np.asarray(choi_mat, dtype=C_DTYPE)
    w_min = float(np.linalg.eigvalsh(hermitize(choi_mat)).min())
    cp_defect = max(0.0, -w_min) if w_min < -PSD_TOL else 0.0
    partial_trace_out = np.einsum("aiaj->ij", choi_mat.reshape(dim, dim, dim, dim))
    tp_defect = float(np.linalg.norm(partial_trace_out - np.eye(dim, dtype=C_DTYPE) / dim))
    return cp_defect, tp_defect


def reconstruct_kraus_from_choi(choi_mat: np.ndarray, dim: int = D_SYS, tolerance: float = 1e-13) -> List[np.ndarray]:
    """Inversion spectrale de l'isomorphisme de Choi : J -> {K_k}."""
    eigvals, eigvecs = np.linalg.eigh(hermitize(choi_mat))
    if eigvals.min() < -PSD_TOL:
        raise ValueError(f"Matrice de Choi non PSD (canal non CP) : lambda_min = {eigvals.min():.3e}.")
    return [
        np.sqrt(dim * val) * eigvecs[:, idx].reshape(dim, dim)
        for idx, val in enumerate(eigvals) if val > tolerance
    ]


def compute_pauli_weights(choi_mat: np.ndarray) -> np.ndarray:
    """Projection du canal sur les canaux de Pauli par décomposition dans la base de Bell."""
    return np.array([
        float(np.real((p_op.reshape(-1) / 2.0).conj() @ choi_mat @ (p_op.reshape(-1) / 2.0)))
        for p_op in PAULI_BASIS_2Q
    ])


def apply_pauli_twirling(channel: Callable[[np.ndarray], np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    """Déséquilibre unitaire par twirl de groupe complet : E_twirl(rho) = (1/16) sum_P P^dagger E(P rho P^dagger) P."""
    return lambda rho: sum(p.conj().T @ channel(p @ rho @ p.conj().T) @ p for p in PAULI_BASIS_2Q) / len(PAULI_BASIS_2Q)


def entanglement_fidelity_from_choi(choi_mat: np.ndarray) -> float:
    """F_e = <Phi+| J |Phi+>."""
    return float(np.real(BELL_STATE_MAX.conj() @ choi_mat @ BELL_STATE_MAX))


def average_fidelity_from_entanglement(f_e: float, dim: int = D_SYS) -> float:
    """Relation de Horodecki-Nielsen : F_bar = (d * F_e + 1) / (d + 1)."""
    return (dim * f_e + 1.0) / (dim + 1.0)


# =============================================================================
# 5. PROTOCOLE EXPÉRIMENTAL DE TÉLÉPORTATION (CIRCUITS 6 & 8 QUBITS)
# =============================================================================
def execute_teleportation_circuit(
    input_density: np.ndarray,
    register_size: int,
    noise_kraus_bob: Optional[Sequence[np.ndarray]] = None,
) -> np.ndarray:
    """
    Exécute le circuit quantique complet de téléportation par mesure différée :
      - Registre Charlie : [0, 1] (état source)
      - Registre Alice   : [2, 3] (partie intriquée A)
      - Registre Bob     : [4, 5] (partie intriquée B subissant le bruit d'environnement)
      - Registre Référence (optionnel, n=8) : [6, 7]
    """
    if register_size < 6:
        raise ValueError(f"Le protocole exige au minimum 6 qubits ; reçu : {register_size}.")
    total_dim = 1 << register_size
    rho = np.asarray(input_density, dtype=C_DTYPE)
    if rho.shape != (total_dim, total_dim):
        raise ValueError(f"Forme de densité invalide : {rho.shape} != {(total_dim, total_dim)}.")

    # 1. Établissement des paires EPR intriquées entre Alice et Bob
    for a_qubit, b_qubit in ((2, 4), (3, 5)):
        rho = evolve_density(rho, get_cached_gate("H", register_size, a_qubit))
        rho = evolve_density(rho, get_cached_gate("CX", register_size, a_qubit, b_qubit))

    # 2. Interaction environnementale non-unitaire sur Bob
    if noise_kraus_bob is not None:
        validated_noise = validate_kraus_map(noise_kraus_bob, dimension=4, identifier="noise_kraus_bob")
        rho = sum(evolve_density(rho, embed_block_operator(register_size, k_op, 4)) for k_op in validated_noise)

    # 3. Mesure conjointe dans la base de Bell (Alice + Charlie)
    for c_qubit, a_qubit in ((0, 2), (1, 3)):
        rho = evolve_density(rho, get_cached_gate("CX", register_size, c_qubit, a_qubit))
        rho = evolve_density(rho, get_cached_gate("H", register_size, c_qubit))

    # 4. Opérations unitaires de rétroaction (Corrections classiques Pauli CX & CZ)
    for c_qubit, a_qubit, b_qubit in ((0, 2, 4), (1, 3, 5)):
        rho = evolve_density(rho, get_cached_gate("CX", register_size, a_qubit, b_qubit))
        rho = evolve_density(rho, get_cached_gate("CZ", register_size, c_qubit, b_qubit))

    # 5. Réduction d'état : trace partielle sur les 4 qubits Charlie-Alice
    dim_alice = 1 << 4
    dim_target = total_dim // dim_alice
    reduced_out = np.einsum("iaib->ab", rho.reshape(dim_alice, dim_target, dim_alice, dim_target))
    return validate_density_operator(reduced_out, dimension=dim_target, identifier="rho_sortie_teleportation")


def compute_teleportation_choi_matrix(noise_kraus_bob: Optional[Sequence[np.ndarray]] = None) -> np.ndarray:
    """Caractérise le superopérateur effectif de téléportation par injection de paires de référence (8 qubits)."""
    reg_size = 8
    vac_state = np.zeros(1 << reg_size, dtype=C_DTYPE)
    vac_state[0] = 1.0
    initial_rho = np.outer(vac_state, vac_state.conj())

    # Préparation de l'état d'intrication maximale entre la référence [6, 7] et l'entrée Charlie [0, 1]
    for r_qubit, in_qubit in ((6, 0), (7, 1)):
        initial_rho = evolve_density(initial_rho, get_cached_gate("H", reg_size, r_qubit))
        initial_rho = evolve_density(initial_rho, get_cached_gate("CX", reg_size, r_qubit, in_qubit))

    return execute_teleportation_circuit(initial_rho, reg_size, noise_kraus_bob)


# =============================================================================
# 6. GESTIONNAIRE D'AUDIT SCIENTIFIQUE (PASS/FAIL)
# =============================================================================
class ScientificAuditSession:
    """Gestionnaire de session de test unitaire conforme aux protocoles d'intégration continue."""

    def __init__(self, title: str) -> None:
        self.title = title
        self.test_records: List[Tuple[str, bool, float]] = []

    def evaluate(self, description: str, residual: float, tolerance: float = 1e-9) -> None:
        success = bool(residual < tolerance)
        self.test_records.append((description, success, residual))
        status = "PASS" if success else "FAIL"
        print(f"  [{status}] {description:<66} résidu = {residual:.2e}")

    def assert_raises(self, expected_exception: type, func: Callable, *args, **kwargs) -> float:
        try:
            func(*args, **kwargs)
        except expected_exception:
            return 0.0
        except Exception:
            return 1.0
        return 1.0

    def print_summary(self) -> int:
        total = len(self.test_records)
        passed = sum(1 for _, ok, _ in self.test_records if ok)
        print("\n" + "=" * 80)
        print(f" BILAN DE L'AUDIT SCIENTIFIQUE : {passed}/{total} contrôles satisfaits.")
        print("=" * 80)
        return 0 if passed == total else 1


# =============================================================================
# 7. ROUTINES PRINCIPALES D'EXÉCUTION ET BENCHMARKING
# =============================================================================
def run_scientific_benchmark(gamma: float, correlation: float) -> int:
    audit = ScientificAuditSession("Validation Complète QIT & Systèmes Ouverts")
    rng = np.random.default_rng(20261211)

    print("=" * 80)
    print(f" PROTOCOLE DE BENCHMARK QIT : Déphasage Corrélé (gamma={gamma:.3f}, c={correlation:.3f})")
    print("=" * 80)

    # Section A : Opérations Unitaires & Téléportation Idéale
    print("\nA. Téléportation Non-Bruitée (Limite Balistique)")
    state_bell = np.array([1.0, 0.0, 0.0, 1.0], dtype=C_DTYPE) / np.sqrt(2.0)
    rho_bell = np.outer(state_bell, state_bell.conj())
    rho_in_6q = np.kron(rho_bell, np.zeros((16, 16), dtype=C_DTYPE))
    rho_in_6q[0, 0] = 1.0  # Ancelles dans |0000>
    rho_out_ideal = execute_teleportation_circuit(rho_in_6q, 6, None)
    audit.evaluate("Fidélité d'intrication téléportation idéale (état pur)", abs(float(state_bell.conj() @ rho_out_ideal @ state_bell) - 1.0))

    # Section B : Équivalence Formelle Lindblad vs Multiplicateur de Schur
    print("\nB. Isomorphisme Dynamique : Lindblad GKSL vs Multiplicateur de Schur")
    rho_test_2q = validate_density_operator(
        (lambda a: (a @ a.conj().T) / np.trace(a @ a.conj().T))(rng.normal(size=(D_SYS, D_SYS)) + 1j * rng.normal(size=(D_SYS, D_SYS)))
    )
    jumps_lindblad = build_correlated_dephasing_jumps(gamma, correlation)
    channel_lindblad = make_lindblad_channel(jumps_lindblad, 1.0, D_SYS)
    schur_mat = build_dephasing_schur_multiplier(gamma, correlation)
    channel_schur = make_kraus_channel(schur_to_kraus_map(schur_mat))
    audit.evaluate("Équivalence opérationnelle superopérateurs ||L(rho) - S(rho)||", np.linalg.norm(channel_lindblad(rho_test_2q) - channel_schur(rho_test_2q)))

    # Section C : Invariants Fondamentaux de Choi-Jamiołkowski
    print("\nC. Invariants Axiomatiques de la Matrice de Choi")
    kraus_bob = schur_to_kraus_map(schur_mat)
    j_channel = compute_choi_matrix(channel_schur, D_SYS)
    cp_viol, tp_viol = audit_choi_cptp(j_channel, D_SYS)
    audit.evaluate("Complète positivité du canal (lambda_min >= 0)", cp_viol)
    audit.evaluate("Conservation de trace (Tr_out(J) = I / d)", tp_viol)
    audit.evaluate("Hermiticité de la matrice de Choi", get_hermiticity_residual(j_channel))

    # Section D : Téléportation Réelle sous Bruit & Projection de Pauli
    print("\nD. Téléportation sous Bruit & Réduction de Pauli (Twirl)")
    j_teleport = compute_teleportation_choi_matrix(kraus_bob)
    j_twirled_noise = compute_choi_matrix(apply_pauli_twirling(channel_schur), D_SYS)
    audit.evaluate("Théorème du Twirl : J_teleport == J_pauli_twirl(Bruit)", np.linalg.norm(j_teleport - j_twirled_noise))

    f_e_teleport = entanglement_fidelity_from_choi(j_teleport)
    f_e_analytic = float(schur_mat.sum() / 16.0)
    audit.evaluate("F_e calculé == Formule analytique (1/16 sum M_xy)", abs(f_e_teleport - f_analytic))

    f_bar = average_fidelity_from_entanglement(f_e_teleport, D_SYS)
    seuil_classique = 2.0 / (D_SYS + 1.0)  # Massar-Popescu d=4 : 0.4000
    print(f"      -> F_e = {f_e_teleport:.4f} | F_moy = {f_bar:.4f} | Seuil classique = {seuil_classique:.4f}")

    # Section E : Protection Passive dans le Sous-Espace Invariant (DFS)
    print("\nE. Décohérence dans le Sous-Espace Passif (DFS {|01>, |10>})")
    state_dfs = np.array([0.0, 1.0, 1.0, 0.0], dtype=C_DTYPE) / np.sqrt(2.0)
    schur_c1 = build_dephasing_schur_multiplier(gamma, 1.0)
    kraus_c1 = schur_to_kraus_map(schur_c1)
    fid_dfs_c1 = float(sum(abs(state_dfs.conj() @ k @ state_dfs) ** 2 for k in kraus_c1))
    audit.evaluate("Protection DFS totale pour corrélation unitaire (c = 1)", abs(fid_dfs_c1 - 1.0))

    # Section F : Rejet Sécurisé des Entrées Physiquement Invalides
    print("\nF. Robustesse Numérique & Gestion des Exceptions")
    audit.evaluate("Rejet corrélation non-physique (|c| > 1)", audit.assert_raises(ValueError, build_correlated_dephasing_jumps, 0.5, 1.5))
    audit.evaluate("Rejet registre < 6 qubits", audit.assert_raises(ValueError, execute_teleportation_circuit, np.eye(16), 4))
    audit.evaluate("Rejet canal de Kraus vide", audit.assert_raises(ValueError, make_kraus_channel, []))

    return audit.print_summary()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark QIT & Simulation de Téléportation sous Bruit Corrélé GKSL",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--gamma", type=float, default=0.5, help="Taux de dissipation de phase effectif (gamma >= 0)")
    parser.add_argument("--correlation", "-c", type=float, default=0.6, help="Facteur de corrélation spatiale de Pearson in [-1, 1]")
    args = parser.parse_args(argv)

    try:
        return run_scientific_benchmark(gamma=args.gamma, correlation=args.correlation)
    except Exception as exc:
        print(f"\n[FATAL] Interruption critique lors du calcul : {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
