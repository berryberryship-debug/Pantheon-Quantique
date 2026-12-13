#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
================================================================================
Benchmark de Téléportation Quantique Bipartite (2 Qubits) — Registre Strict 6 Qubits
================================================================================

Description Physique :
  Simulation ab initio d'un protocole standard de téléportation quantique pour
  un état à 2 qubits (d = 4, registre global à exactement 6 qubits) :
    - Qubits [0, 1] : Registre source de Charlie
    - Qubits [2, 3] : Demi-paires EPR d'Alice
    - Qubits [4, 5] : Demi-paires EPR de Bob (soumises au bruit d'environnement)

  Le canal subit un bruit de phase spatialement corrélé modélisé par une équation
  maîtresse GKSL et résolu exactement par multiplicateur de Hadamard-Schur.

Optimisation Numérique :
  Aucun système ancillaire à 8 qubits n'est alloué. La caractérisation du superopérateur
  de téléportation (matrice de Choi-Jamiołkowski effectif) est réalisée par tomographie
  algébrique directe sur les unités matricielles E_ij du registre source (d = 4).

Dépendances : numpy (>= 1.20) uniquement.
"""

from __future__ import annotations

import argparse
import sys
from functools import lru_cache
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# =============================================================================
# 0. CONSTANTES, ALGÈBRE DE PAULI ET PARAMÈTRES GLOBAUX
# =============================================================================
C_DTYPE = np.complex128
F_DTYPE = np.float64
N_QUBITS: int = 6       # Taille stricte du registre quantique
DIM_TOTAL: int = 1 << N_QUBITS  # 64
D_SYS: int = 4          # Dimension du système téléporté (2 qubits)

# Tolérances numériques QIT
REAL_TOL: float = 1e-12
PSD_TOL: float = 1e-11
TRACE_TOL: float = 1e-10

I2 = np.eye(2, dtype=C_DTYPE)
SIGMA_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=C_DTYPE)
SIGMA_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=C_DTYPE)
SIGMA_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=C_DTYPE)
HADAMARD = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=C_DTYPE) / np.sqrt(2.0)
PROJ_0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=C_DTYPE)
PROJ_1 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=C_DTYPE)

PAULI_BASIS_1Q = [I2, SIGMA_X, SIGMA_Y, SIGMA_Z]
PAULI_BASIS_2Q = [np.kron(a, b) for a in PAULI_BASIS_1Q for b in PAULI_BASIS_1Q]

BINARY_SECTORS: List[Tuple[int, int]] = [(0, 0), (0, 1), (1, 0), (1, 1)]
Z_EIGENVALUES = np.array([[1.0 - 2.0 * bit for bit in sector] for sector in BINARY_SECTORS])
BELL_STATE_MAX = np.eye(D_SYS, dtype=C_DTYPE).reshape(D_SYS * D_SYS) / np.sqrt(D_SYS)

# Verrouillage en lecture seule
for _mat in [
    I2, SIGMA_X, SIGMA_Y, SIGMA_Z, HADAMARD, PROJ_0, PROJ_1,
    *PAULI_BASIS_2Q, Z_EIGENVALUES, BELL_STATE_MAX
]:
    _mat.flags.writeable = False


# =============================================================================
# 1. VALIDATION ET UTILITAIRES NUMÉRIQUES
# =============================================================================
def _ensure_square(matrix: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(matrix, dtype=C_DTYPE)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Tenseur non carré pour {name} : {arr.shape}.")
    return arr


def _assert_finite(matrix: np.ndarray, name: str) -> None:
    if not np.all(np.isfinite(matrix)):
        raise FloatingPointError(f"NaN ou infini détecté dans {name}.")


def hermitize(matrix: np.ndarray) -> np.ndarray:
    return 0.5 * (matrix + matrix.conj().T)


def get_hermiticity_residual(matrix: np.ndarray) -> float:
    return float(np.linalg.norm(matrix - matrix.conj().T))


def get_trace_residual(matrix: np.ndarray, expected: complex = 1.0) -> float:
    return float(abs(np.trace(matrix) - expected))


def get_positivity_residual(matrix: np.ndarray) -> float:
    min_eig = float(np.min(np.linalg.eigvalsh(hermitize(np.asarray(matrix, dtype=C_DTYPE)))))
    return float(max(0.0, -min_eig)) if min_eig < -PSD_TOL else 0.0


def validate_density_operator(
    rho: np.ndarray,
    dimension: Optional[int] = None,
    name: str = "rho",
    tolerance: float = TRACE_TOL,
) -> np.ndarray:
    rho = _ensure_square(rho, name)
    _assert_finite(rho, name)
    if dimension is not None and rho.shape != (dimension, dimension):
        raise ValueError(f"Dimension invalide pour {name} : attendu {(dimension, dimension)}, reçu {rho.shape}.")
    if get_hermiticity_residual(rho) > tolerance:
        raise ValueError(f"Violation d'hermiticité pour {name} : résidu {get_hermiticity_residual(rho):.3e}.")
    if get_trace_residual(rho) > tolerance:
        raise ValueError(f"Défaut de trace pour {name} : résidu {get_trace_residual(rho):.3e}.")
    if get_positivity_residual(rho) > 0.0:
        raise ValueError(f"Spectre non positif pour {name} : violation {get_positivity_residual(rho):.3e}.")
    return hermitize(rho)


def validate_kraus_map(
    kraus_set: Sequence[np.ndarray],
    dimension: Optional[int] = None,
    name: str = "kraus_set",
    allow_empty: bool = False,
) -> List[np.ndarray]:
    if kraus_set is None:
        raise ValueError(f"{name} ne peut pas être None.")
    ops = list(kraus_set)
    if len(ops) == 0:
        if allow_empty:
            return []
        raise ValueError(f"{name} est vide.")
    out = []
    for idx, k in enumerate(ops):
        k = np.asarray(k, dtype=C_DTYPE)
        if k.ndim != 2 or k.shape[0] != k.shape[1]:
            raise ValueError(f"{name}[{idx}] non carré : {k.shape}.")
        if dimension is not None and k.shape != (dimension, dimension):
            raise ValueError(f"{name}[{idx}] dimension {(dimension, dimension)} attendue ; reçu {k.shape}.")
        _assert_finite(k, f"{name}[{idx}]")
        out.append(k)
    return out


# =============================================================================
# 2. GÉOMÉTRIE DU CIRCUIT SUR REGISTRE DE 6 QUBITS
# =============================================================================
def embed_operator_6q(ops: Dict[int, np.ndarray]) -> np.ndarray:
    """Construit un opérateur global 64x64 sur le registre fixe de 6 qubits."""
    for q, op in ops.items():
        if not (0 <= q < N_QUBITS):
            raise IndexError(f"Qubit {q} hors du registre à {N_QUBITS} qubits.")
        if np.asarray(op).shape != (2, 2):
            raise ValueError(f"Opérateur mono-qubit 2x2 requis pour qubit {q}.")
    acc = np.array([[1.0]], dtype=C_DTYPE)
    for q in range(N_QUBITS):
        acc = np.kron(acc, ops.get(q, I2))
    return acc


def embed_block_operator_6q(block_4x4: np.ndarray, first_qubit: int) -> np.ndarray:
    """Intègre un opérateur 4x4 agissant sur les qubits contigus (first, first+1)."""
    if not (0 <= first_qubit <= N_QUBITS - 2):
        raise IndexError(f"Insertion hors bornes : first={first_qubit}.")
    block_4x4 = np.asarray(block_4x4, dtype=C_DTYPE)
    if block_4x4.shape != (4, 4):
        raise ValueError("Opérateur 4x4 requis.")
    pre = 1 << first_qubit
    post = 1 << (N_QUBITS - first_qubit - 2)
    return np.kron(np.kron(np.eye(pre, dtype=C_DTYPE), block_4x4), np.eye(post, dtype=C_DTYPE))


def controlled_gate_6q(ctrl: int, tgt: int, unitary_1q: np.ndarray) -> np.ndarray:
    if ctrl == tgt:
        raise ValueError("Contrôle et cible doivent différer.")
    return embed_operator_6q({ctrl: PROJ_0}) + embed_operator_6q({ctrl: PROJ_1, tgt: unitary_1q})


@lru_cache(maxsize=None)
def get_cached_gate_6q(gate_type: str, a: int, b: Optional[int] = None) -> np.ndarray:
    if gate_type == "H":
        g = embed_operator_6q({a: HADAMARD})
    elif gate_type in ("CX", "CZ"):
        if b is None:
            raise ValueError(f"Porte {gate_type} nécessite une cible.")
        g = controlled_gate_6q(a, b, SIGMA_X if gate_type == "CX" else SIGMA_Z)
    else:
        raise ValueError(f"Porte non reconnue : {gate_type}")
    g.flags.writeable = False
    return g


def evolve_6q(rho: np.ndarray, u_op: np.ndarray) -> np.ndarray:
    return u_op @ rho @ u_op.conj().T


# =============================================================================
# 3. MODÈLE PHYSIQUE : DÉPHASAGE CORRÉLÉ ET KRAUS
# =============================================================================
def _check_gamma_c(gamma: float, correlation: float) -> float:
    if not np.isfinite(gamma) or gamma < 0.0:
        raise ValueError(f"gamma >= 0 requis ; reçu {gamma}.")
    if not np.isfinite(correlation) or abs(correlation) > 1.0 + REAL_TOL:
        raise ValueError(f"c in [-1, 1] requis ; reçu {correlation}.")
    return float(np.clip(correlation, -1.0, 1.0))


def build_dephasing_schur_multiplier(gamma: float, correlation: float) -> np.ndarray:
    c = _check_gamma_c(gamma, correlation)
    m = np.zeros((D_SYS, D_SYS), dtype=F_DTYPE)
    for x in range(D_SYS):
        for y in range(D_SYS):
            diff = (Z_EIGENVALUES[y] - Z_EIGENVALUES[x]) / 2.0
            m[x, y] = np.exp(-2.0 * gamma * (diff @ diff + 2.0 * c * diff[0] * diff[1]))
    np.fill_diagonal(m, 1.0)
    return m


def schur_to_kraus_map(schur_matrix: np.ndarray) -> List[np.ndarray]:
    m = np.asarray(schur_matrix, dtype=F_DTYPE)
    eigvals, eigvecs = np.linalg.eigh(m)
    if eigvals.min() < -PSD_TOL:
        raise ValueError(f"Schur non PSD : lambda_min = {eigvals.min():.3e}.")
    return [
        np.diag(np.sqrt(val) * eigvecs[:, idx]).astype(C_DTYPE)
        for idx, val in enumerate(eigvals) if val > REAL_TOL
    ]


def make_kraus_channel(kraus_set: Sequence[np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    ks = validate_kraus_map(kraus_set, dimension=D_SYS)

    def channel(rho: np.ndarray) -> np.ndarray:
        out = np.zeros_like(rho, dtype=C_DTYPE)
        for k in ks:
            out += k @ rho @ k.conj().T
        return out

    return channel


def compute_kraus_trace_error(kraus_set: Sequence[np.ndarray]) -> float:
    ops = validate_kraus_map(kraus_set, dimension=D_SYS)
    return float(np.linalg.norm(sum(k.conj().T @ k for k in ops) - np.eye(D_SYS, dtype=C_DTYPE)))


# =============================================================================
# 4. PROTOCOLE DE TÉLÉPORTATION STRICTEMENT LIMITÉ À 6 QUBITS
# =============================================================================
def run_teleportation_channel_6q(
    rho_charlie: np.ndarray,
    noise_kraus_bob: Optional[Sequence[np.ndarray]] = None,
) -> np.ndarray:
    """
    Applique le protocole complet sur 6 qubits :
      Entrée : rho_charlie (4x4) sur les qubits [0, 1].
      Les qubits [2, 3, 4, 5] sont initialisés dans |0000>.
    """
    rho_charlie = _ensure_square(rho_charlie, "rho_charlie")
    if rho_charlie.shape != (D_SYS, D_SYS):
        raise ValueError(f"rho_charlie doit être 4x4 ; reçu {rho_charlie.shape}.")

    # Registre global : rho_charlie (x) |0000><0000|
    ancilla_vac = np.zeros((16, 16), dtype=C_DTYPE)
    ancilla_vac[0, 0] = 1.0
    rho = np.kron(rho_charlie, ancilla_vac)

    # 1. Paires EPR Alice [2,3] - Bob [4,5]
    for a, b in ((2, 4), (3, 5)):
        rho = evolve_6q(rho, get_cached_gate_6q("H", a))
        rho = evolve_6q(rho, get_cached_gate_6q("CX", a, b))

    # 2. Bruit CPTP sur Bob [4,5]
    if noise_kraus_bob is not None:
        validated_noise = validate_kraus_map(noise_kraus_bob, dimension=4, name="noise_kraus_bob")
        rho = sum(evolve_6q(rho, embed_block_operator_6q(k, 4)) for k in validated_noise)

    # 3. Mesure de Bell Charlie [0,1] - Alice [2,3]
    for c, a in ((0, 2), (1, 3)):
        rho = evolve_6q(rho, get_cached_gate_6q("CX", c, a))
        rho = evolve_6q(rho, get_cached_gate_6q("H", c))

    # 4. Corrections unitaires classiques sur Bob [4,5]
    for c, a, b in ((0, 2, 4), (1, 3, 5)):
        rho = evolve_6q(rho, get_cached_gate_6q("CX", a, b))
        rho = evolve_6q(rho, get_cached_gate_6q("CZ", c, b))

    # 5. Réduction : trace partielle sur Charlie et Alice (qubits 0..3)
    # rho a la structure (dim_alice, dim_bob, dim_alice, dim_bob) avec dim=16
    rho_out = np.einsum("iaib->ab", rho.reshape(16, 4, 16, 4))
    return rho_out


def compute_teleportation_choi_6q(noise_kraus_bob: Optional[Sequence[np.ndarray]] = None) -> np.ndarray:
    """
    Reconstruit la matrice de Choi du protocole de téléportation sans dépasser 6 qubits :
      J = (1 / d) * sum_{i,j} E_teleport(|i><j|) (x) |i><j|
    """
    choi_dim = D_SYS * D_SYS
    j_mat = np.zeros((choi_dim, choi_dim), dtype=C_DTYPE)
    for i in range(D_SYS):
        for j in range(D_SYS):
            e_ij = np.zeros((D_SYS, D_SYS), dtype=C_DTYPE)
            e_ij[i, j] = 1.0
            out_ij = run_teleportation_channel_6q(e_ij, noise_kraus_bob)
            j_mat += np.kron(out_ij, e_ij)
    return j_mat / float(D_SYS)


# =============================================================================
# 5. DUALITÉ DE CHOI ET FORMALISME DE PAULI
# =============================================================================
def compute_choi_matrix_standard(channel: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Choi direct d'un superopérateur 4x4."""
    j_mat = np.zeros((16, 16), dtype=C_DTYPE)
    for i in range(D_SYS):
        for j in range(D_SYS):
            e_ij = np.zeros((D_SYS, D_SYS), dtype=C_DTYPE)
            e_ij[i, j] = 1.0
            j_mat += np.kron(channel(e_ij), e_ij)
    return j_mat / float(D_SYS)


def audit_choi_cptp(choi_mat: np.ndarray) -> Tuple[float, float]:
    choi_mat = np.asarray(choi_mat, dtype=C_DTYPE)
    w_min = float(np.linalg.eigvalsh(hermitize(choi_mat)).min())
    cp_viol = max(0.0, -w_min) if w_min < -PSD_TOL else 0.0
    partial_trace = np.einsum("aiaj->ij", choi_mat.reshape(D_SYS, D_SYS, D_SYS, D_SYS))
    tp_err = float(np.linalg.norm(partial_trace - np.eye(D_SYS, dtype=C_DTYPE) / D_SYS))
    return cp_viol, tp_err


def pauli_twirl_channel(channel: Callable[[np.ndarray], np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    return lambda rho: sum(p.conj().T @ channel(p @ rho @ p.conj().T) @ p for p in PAULI_BASIS_2Q) / 16.0


def entanglement_fidelity(choi_mat: np.ndarray) -> float:
    return float(np.real(BELL_STATE_MAX.conj() @ choi_mat @ BELL_STATE_MAX))


def average_fidelity_horodecki(f_e: float) -> float:
    return (D_SYS * f_e + 1.0) / (D_SYS + 1.0)


# =============================================================================
# 6. SUITE D'AUDIT SCIENTIFIQUE
# =============================================================================
class ScientificAuditSession:
    def __init__(self) -> None:
        self.records: List[Tuple[str, bool, float]] = []

    def check(self, desc: str, residual: float, tol: float = 1e-9) -> None:
        ok = bool(residual < tol)
        self.records.append((desc, ok, residual))
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {desc:<64} résidu = {residual:.2e}")

    def assert_raises(self, exc: type, fn: Callable, *args, **kwargs) -> float:
        try:
            fn(*args, **kwargs)
        except exc:
            return 0.0
        except Exception:
            return 1.0
        return 1.0

    def summarize(self) -> int:
        total = len(self.records)
        passed = sum(1 for _, ok, _ in self.records if ok)
        print("\n" + "=" * 80)
        print(f" BILAN DE L'AUDIT (STRICT 6 QUBITS) : {passed}/{total} contrôles satisfaits.")
        print("=" * 80)
        return 0 if passed == total else 1


def run_benchmark_6qubits(gamma: float, correlation: float) -> int:
    audit = ScientificAuditSession()
    rng = np.random.default_rng(20261211)

    print("=" * 80)
    print(f" BENCHMARK TÉLÉPORTATION QUANTIQUE (REGISTRE 6 QUBITS, DIM=64)")
    print(f" Paramètres : gamma = {gamma:.3f}, corrélation c = {correlation:.3f}")
    print("=" * 80)

    # A. Téléportation balistique (sans bruit)
    print("\nA. Téléportation Non-Bruitée (Limite Unitaire)")
    psi_bell = np.array([1.0, 0.0, 0.0, 1.0], dtype=C_DTYPE) / np.sqrt(2.0)
    rho_bell = np.outer(psi_bell, psi_bell.conj())
    rho_out_ideal = run_teleportation_channel_6q(rho_bell, noise_kraus_bob=None)
    fid_ideal = float(np.real(psi_bell.conj() @ rho_out_ideal @ psi_bell))
    audit.check("Fidélité de transmission état de Bell (F = 1.0)", abs(fid_ideal - 1.0))

    # B. Construction du canal physique et validation CPTP
    print("\nB. Canal de Bruit Corrélé sur Bob")
    schur_mat = build_dephasing_schur_multiplier(gamma, correlation)
    kraus_bob = schur_to_kraus_map(schur_mat)
    channel_bob = make_kraus_channel(kraus_bob)
    j_noise = compute_choi_matrix_standard(channel_bob)
    cp_viol, tp_viol = audit_choi_cptp(j_noise)
    audit.check("Opérateurs de Kraus de Bob : TP", compute_kraus_trace_error(kraus_bob))
    audit.check("Matrice de Choi du bruit : CP", cp_viol)
    audit.check("Matrice de Choi du bruit : TP", tp_viol)

    # C. Matrice de Choi du protocole de téléportation 6 qubits
    print("\nC. Superopérateur Effectif de Téléportation (Tomographie 6 Qubits)")
    j_teleport = compute_teleportation_choi_6q(kraus_bob)
    cp_tele, tp_tele = audit_choi_cptp(j_teleport)
    audit.check("Canal effectif de téléportation : CP", cp_tele)
    audit.check("Canal effectif de téléportation : TP", tp_tele)

    # D. Théorème du Twirl de Pauli & Fidélités
    print("\nD. Équivalence Théorique du Twirl & Fidélités Analytiques")
    j_twirl = compute_choi_matrix_standard(pauli_twirl_channel(channel_bob))
    audit.check("Choi(téléportation 6q) == Choi(Pauli Twirl Bruit)", np.linalg.norm(j_teleport - j_twirl))

    f_e_tele = entanglement_fidelity(j_teleport)
    f_e_analytic = float(schur_mat.sum() / 16.0)
    audit.check("F_e mesuré == Formule exacte (1/16 sum M_xy)", abs(f_e_tele - f_e_analytic))

    f_bar = average_fidelity_horodecki(f_e_tele)
    seuil_classique = 2.0 / (D_SYS + 1.0)  # Massar-Popescu d=4 : 0.4000
    print(f"      -> F_e = {f_e_tele:.4f} | F_moy = {f_bar:.4f} | Seuil classique = {seuil_classique:.4f}")

    # E. Sous-Espace Invariant de Décohérence (DFS)
    print("\nE. Protection DFS (Secteur Invariant {|01>, |10>})")
    schur_c1 = build_dephasing_schur_multiplier(gamma, 1.0)
    kraus_c1 = schur_to_kraus_map(schur_c1)
    state_dfs = np.array([0.0, 1.0, 1.0, 0.0], dtype=C_DTYPE) / np.sqrt(2.0)
    rho_dfs = np.outer(state_dfs, state_dfs.conj())
    rho_dfs_out = run_teleportation_channel_6q(rho_dfs, noise_kraus_bob=kraus_c1)
    fid_dfs = float(np.real(state_dfs.conj() @ rho_dfs_out @ state_dfs))
    audit.check("Transmission DFS sans décohérence à corrélation c = 1", abs(fid_dfs - 1.0))

    # F. Tests de garde et robustesse
    print("\nF. Robustesse et Rejet d'Entrées Invalides")
    audit.check("Rejet dimension d!=4 pour Charlie", audit.assert_raises(ValueError, run_teleportation_channel_6q, np.eye(2)))
    audit.check("Rejet corrélation non-physique c=2.0", audit.assert_raises(ValueError, build_dephasing_schur_multiplier, 0.5, 2.0))

    return audit.summarize()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark QIT de Téléportation (Registre Strict 6 Qubits)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--gamma", type=float, default=0.5, help="Taux de déphasage effectif")
    parser.add_argument("--correlation", "-c", type=float, default=0.6, help="Facteur de corrélation spatiale")
    args = parser.parse_args(argv)

    try:
        return run_benchmark_6qubits(gamma=args.gamma, correlation=args.correlation)
    except Exception as exc:
        print(f"\n[FATAL] Erreur d'exécution : {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
