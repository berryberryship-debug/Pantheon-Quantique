#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
PANTHEON QUANTIQUE
Prototype 01 — Immersion de phase pré-transfert (IPPT) [Version Harmonisée & Révisée]

Objet :
Étudier formellement et numériquement si la compensation préalable d'un décalage
de phase unitaire au point de réception B permet de restaurer la fidélité de
transmission d'un état de qubit soumis à un canal de déphasage CPTP.

Modèle CPTP :
    E(rho) = U_z(delta) * [(1 - p) rho + p Z rho Z] * U_z+(delta)
    avec eta = 1 - 2p in [0, 1] et delta = phi_err - phi_prep.

Conventions :
    - Qubits big-endian.
    - Choi normalisé : J = (Lambda (x) id)(|Phi+><Phi+|), ordre (sortie, référence).
    - Fidélité d'intrication : F_e = <Phi+| J |Phi+>.
    - Fidélité moyenne SU(2) : F_bar = (2 F_e + 1) / 3.
    - Seuil classique d=2 (Massar-Popescu 1995) : 2/3.

Dépendance : numpy uniquement.
"""

from __future__ import annotations

import argparse
import math
import sys
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

# =============================================================================
# 0. CONSTANTES ET OPÉRATEURS FONDAMENTAUX
# =============================================================================
C = np.complex128
D = 2

REAL_TOL = 1e-12
PSD_TOL = 1e-11
TRACE_TOL = 1e-10

I2 = np.eye(2, dtype=C)
X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=C)
Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=C)
Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=C)
H = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=C) / np.sqrt(2.0)
P0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=C)
P1 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=C)

PAULI1 = [I2, X, Y, Z]
PHI_PLUS = np.eye(D, dtype=C).reshape(D * D) / np.sqrt(D)

for _mat in [I2, X, Y, Z, H, P0, P1, *PAULI1, PHI_PLUS]:
    _mat.flags.writeable = False

NOM = "IPPT — Immersion de phase pré-transfert (Harmonisé)"
VERSION = "0.2.1"


# =============================================================================
# 1. VALIDATION NUMÉRIQUE ROBUSTE
# =============================================================================
def _as_square_matrix(matrix: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(matrix, dtype=C)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"{name} doit être une matrice carrée ; reçu : {arr.shape}.")
    return arr


def _check_finite(matrix: np.ndarray, name: str) -> None:
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} contient des NaN ou des infinis.")


def _check_angle(val: float, name: str) -> float:
    if not np.isfinite(val):
        raise ValueError(f"{name} doit être un nombre fini ; reçu : {val}.")
    return float(val)


def hermitize(matrix: np.ndarray) -> np.ndarray:
    return 0.5 * (matrix + matrix.conj().T)


def hermiticity_error(matrix: np.ndarray) -> float:
    return float(np.linalg.norm(matrix - matrix.conj().T))


def trace_error(matrix: np.ndarray, expected: complex = 1.0) -> float:
    return float(abs(np.trace(matrix) - expected))


def positivity_error(matrix: np.ndarray) -> float:
    """Violation de positivité : max(0, -lambda_min)."""
    val = float(max(0.0, -np.min(np.linalg.eigvalsh(hermitize(np.asarray(matrix, dtype=C))))))
    return val if val > PSD_TOL else 0.0


def validate_density_matrix(
    rho: np.ndarray,
    dim: Optional[int] = D,
    name: str = "rho",
    atol: float = TRACE_TOL,
) -> np.ndarray:
    rho = _as_square_matrix(rho, name)
    _check_finite(rho, name)
    if dim is not None and rho.shape != (dim, dim):
        raise ValueError(f"{name} doit avoir la forme {(dim, dim)} ; reçu : {rho.shape}.")
    if hermiticity_error(rho) > atol:
        raise ValueError(f"{name} non hermitienne (erreur {hermiticity_error(rho):.3e}).")
    if trace_error(rho) > atol:
        raise ValueError(f"{name} trace != 1 (erreur {trace_error(rho):.3e}).")
    if positivity_error(rho) > 0.0:
        raise ValueError(f"{name} non positive (violation {positivity_error(rho):.3e}).")
    return hermitize(rho)


def validate_kraus(
    kraus: Sequence[np.ndarray],
    dim: Optional[int] = D,
    name: str = "kraus",
) -> List[np.ndarray]:
    if kraus is None or len(kraus) == 0:
        raise ValueError(f"{name} ne peut pas être vide ou None.")
    out = []
    for i, op in enumerate(kraus):
        op = np.asarray(op, dtype=C)
        if op.ndim != 2 or op.shape != (dim, dim):
            raise ValueError(f"{name}[{i}] doit avoir la forme {(dim, dim)} ; reçu : {op.shape}.")
        _check_finite(op, f"{name}[{i}]")
        out.append(op)
    return out


# =============================================================================
# 2. CANAUX DE KRAUS ET DUALITÉ DE CHOI
# =============================================================================
def densite_qubit(bloch: np.ndarray) -> np.ndarray:
    r = np.asarray(bloch, dtype=np.float64).reshape(-1)
    if r.shape != (3,):
        raise ValueError(f"Le vecteur de Bloch doit être de dimension 3 ; reçu : {r.shape}.")
    _check_finite(r, "bloch")
    norm_sq = float(np.sum(r ** 2))
    if norm_sq > 1.0 + REAL_TOL:
        raise ValueError(f"Vecteur de Bloch hors de la sphère unité (norme = {np.sqrt(norm_sq):.4f}).")
    r = np.clip(r, -1.0, 1.0)
    rho = 0.5 * (I2 + r[0] * X + r[1] * Y + r[2] * Z)
    return validate_density_matrix(rho, dim=D)


def etat_bloch_aleatoire(rng: np.random.Generator) -> np.ndarray:
    z = float(rng.uniform(-1.0, 1.0))
    phi = float(rng.uniform(0.0, 2.0 * math.pi))
    rayon = math.sqrt(max(0.0, 1.0 - z * z))
    return np.array([rayon * math.cos(phi), rayon * math.sin(phi), z], dtype=np.float64)


def u_z_gate(angle: float) -> np.ndarray:
    _check_angle(angle, "angle")
    half = angle / 2.0
    return np.array([[np.exp(-1.0j * half), 0.0], [0.0, np.exp(1.0j * half)]], dtype=C)


def ippt_kraus_channel(delta_phase: float, coherence: float) -> List[np.ndarray]:
    _check_angle(delta_phase, "delta_phase")
    if not np.isfinite(coherence) or not (0.0 <= coherence <= 1.0):
        raise ValueError(f"La cohérence doit être dans [0, 1] ; reçu : {coherence}.")
    p = 0.5 * (1.0 - coherence)
    u_rot = u_z_gate(delta_phase)
    k0 = np.sqrt(1.0 - p) * u_rot
    k1 = np.sqrt(p) * (u_rot @ Z)
    return [k0, k1]


def kraus_channel(kraus: Sequence[np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    ks = validate_kraus(kraus, dim=D)

    def channel(rho: np.ndarray) -> np.ndarray:
        rho = _as_square_matrix(rho, "rho")
        out = np.zeros_like(rho)
        for k in ks:
            out += k @ rho @ k.conj().T
        return out

    return channel


def kraus_tp_error(kraus: Sequence[np.ndarray]) -> float:
    ks = validate_kraus(kraus, dim=D)
    sum_dag = sum(k.conj().T @ k for k in ks)
    return float(np.linalg.norm(sum_dag - I2))


def choi_state(channel: Callable[[np.ndarray], np.ndarray], d: int = D) -> np.ndarray:
    """Matrice de Choi J = (1/d) sum_ij Lambda(E_ij) (x) E_ij."""
    j_mat = np.zeros((d * d, d * d), dtype=C)
    for i in range(d):
        for j in range(d):
            e_mat = np.zeros((d, d), dtype=C)
            e_mat[i, j] = 1.0
            j_mat += np.kron(channel(e_mat), e_mat)
    return j_mat / float(d)


def validate_cptp(channel: Callable[[np.ndarray], np.ndarray], d: int = D) -> Tuple[float, float]:
    """
    Validation CPTP centralisée via la matrice de Choi.
    Retourne (violation_cp, erreur_tp).
    """
    j_mat = choi_state(channel, d=d)
    w_min = float(np.linalg.eigvalsh(hermitize(j_mat)).min())
    cp_violation = float(max(0.0, -w_min))
    if cp_violation <= PSD_TOL:
        cp_violation = 0.0

    ptr = np.einsum("aiaj->ij", j_mat.reshape(d, d, d, d))
    tp_error = float(np.linalg.norm(ptr - np.eye(d, dtype=C) / d))
    return cp_violation, tp_error


def entanglement_fidelity(j_mat: np.ndarray) -> float:
    return float(np.real(PHI_PLUS.conj() @ j_mat @ PHI_PLUS))


def average_fidelity_horodecki(f_e: float, d: int = D) -> float:
    return (d * f_e + 1.0) / (d + 1.0)


def fidelite_etat_pur(rho_source: np.ndarray, rho_recu: np.ndarray) -> float:
    val = np.real(np.trace(rho_source @ rho_recu))
    return float(np.clip(val, 0.0, 1.0))


# =============================================================================
# 3. MOTEUR DE SIMULATION
# =============================================================================
def simuler_condition_exacte(
    phase_erreur: float,
    phase_preparee: float,
    coherence: float,
    nombre_etats: int,
    graine: int,
) -> dict:
    _check_angle(phase_erreur, "phase_erreur")
    _check_angle(phase_preparee, "phase_preparee")
    if not np.isfinite(coherence) or not (0.0 <= coherence <= 1.0):
        raise ValueError(f"Coherence invalide : {coherence}")
    if nombre_etats < 1:
        raise ValueError(f"nombre_etats doit être >= 1 ; reçu : {nombre_etats}")

    rng = np.random.default_rng(graine)
    delta = phase_erreur - phase_preparee

    kraus_ops = ippt_kraus_channel(delta, coherence)
    canal = kraus_channel(kraus_ops)
    j_canal = choi_state(canal, d=D)

    cp_violation, tp_err = validate_cptp(canal, d=D)
    f_e = entanglement_fidelity(j_canal)
    f_bar_analytique = average_fidelity_horodecki(f_e, d=D)

    fidelites_mc: List[float] = []
    for _ in range(nombre_etats):
        bloch = etat_bloch_aleatoire(rng)
        rho_src = densite_qubit(bloch)
        rho_out = canal(rho_src)
        fidelites_mc.append(fidelite_etat_pur(rho_src, rho_out))

    f_bar_mc = float(np.mean(fidelites_mc))
    erreur_standard = (
        float(np.std(fidelites_mc, ddof=1) / np.sqrt(nombre_etats))
        if nombre_etats > 1
        else 0.0
    )

    return {
        "phase_residuelle_deg": math.degrees(delta),
        "f_e": f_e,
        "fidelite_theorique": f_bar_analytique,
        "fidelite_mc": f_bar_mc,
        "erreur_standard_mc": erreur_standard,
        "ecart_theorie_mc": abs(f_bar_mc - f_bar_analytique),
        "cp_violation": cp_violation,
        "tp_error": tp_err,
    }


def afficher_resultat(nom: str, res: dict) -> None:
    print(f"\n{nom}")
    print("-" * 68)
    print(f"Phase résiduelle (delta)     : {res['phase_residuelle_deg']:10.4f} degrés")
    print(f"Fidélité d'intrication (F_e) : {res['f_e']:10.6f}")
    print(f"Fidélité théorique (Horodecki): {res['fidelite_theorique']:10.6f}")
    print(f"Fidélité simulée (Monte Carlo): {res['fidelite_mc']:10.6f} ± {res['erreur_standard_mc']:.6f}")
    print(f"Écart |MC - Théorie|          : {res['ecart_theorie_mc']:10.6e}")
    print(f"Validation CPTP (CP viol, TP err): [{res['cp_violation']:.2e}, {res['tp_error']:.2e}]")


# =============================================================================
# 4. SUITE DE VÉRIFICATIONS CROISÉES
# =============================================================================
class TestRunner:
    def __init__(self) -> None:
        self.results: List[bool] = []

    def check(self, name: str, err: float, tol: float = 1e-9) -> None:
        ok = bool(err < tol)
        self.results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<62} résidu = {err:.2e}")

    def raises(self, exc: type, fn: Callable, *args, **kwargs) -> float:
        try:
            fn(*args, **kwargs)
        except exc:
            return 0.0
        return 1.0


def verifier_modele_complet() -> int:
    t = TestRunner()
    print("\n" + "=" * 80)
    print(" SUITE DE VÉRIFICATIONS CROISÉES IPPT-01")
    print("=" * 80)

    # 1. Préservation de l'identité
    k_id = ippt_kraus_channel(delta_phase=0.0, coherence=1.0)
    t.check("Canal idéal (delta=0, eta=1) : TP", kraus_tp_error(k_id))
    j_id = choi_state(kraus_channel(k_id), d=2)
    t.check("Canal idéal : F_e = 1.0", abs(entanglement_fidelity(j_id) - 1.0))
    t.check("Canal idéal : F_bar = 1.0", abs(average_fidelity_horodecki(1.0, d=2) - 1.0))

    # 2. CPTP centralisé sur grille
    for delta in [0.0, math.pi / 4.0, math.pi / 2.0, math.pi]:
        for eta in [1.0, 0.7, 0.2, 0.0]:
            k_test = ippt_kraus_channel(delta, eta)
            cp_v, tp_e = validate_cptp(kraus_channel(k_test), d=2)
            t.check(f"Canal (delta={math.degrees(delta):.0f}°, eta={eta:.1f}) : CPTP", cp_v + tp_e)

    # 3. Horodecki vs formule SU(2)
    for delta in [0.1, 0.8, 1.5]:
        eta = 0.85
        k_ops = ippt_kraus_channel(delta, eta)
        j_mat = choi_state(kraus_channel(k_ops), d=2)
        f_e = entanglement_fidelity(j_mat)
        f_horodecki = average_fidelity_horodecki(f_e, d=2)
        f_directe = 2.0 / 3.0 + (eta * math.cos(delta)) / 3.0
        t.check(f"Horodecki vs Formule analytique (delta={delta:.2f})", abs(f_horodecki - f_directe))

    # 4. Déphasage complet (eta = 0)
    k_deph = ippt_kraus_channel(delta_phase=math.pi / 3.0, coherence=0.0)
    j_deph = choi_state(kraus_channel(k_deph), d=2)
    f_e_deph = entanglement_fidelity(j_deph)
    t.check("Déphasage total (eta=0) : F_e = 0.5", abs(f_e_deph - 0.5))
    t.check("Déphasage total (eta=0) : F_bar = 2/3 (seuil classique exact)",
            abs(average_fidelity_horodecki(f_e_deph, d=2) - (2.0 / 3.0)))

    # 5. Gestion des cas limites et exceptions
    t.check("samples = 1 (pas de division par zéro/NaN)",
            0.0 if not np.isnan(simuler_condition_exacte(0.1, 0.0, 0.9, 1, 42)["erreur_standard_mc"]) else 1.0)
    t.check("Rejet phase NaN", t.raises(ValueError, u_z_gate, float("nan")))
    t.check("Rejet phase infinie", t.raises(ValueError, u_z_gate, float("inf")))
    t.check("Rejet cohérence hors [0, 1]", t.raises(ValueError, ippt_kraus_channel, 0.0, 1.2))

    print("\n" + "=" * 80)
    print(f" Résumé des vérifications : {sum(t.results)}/{len(t.results)} validées.")
    print("=" * 80)
    return 0 if all(t.results) else 1


# =============================================================================
# 5. POINT D'ENTRÉE PRINCIPAL
# =============================================================================
def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=f"{NOM} v{VERSION}")
    parser.add_argument("--phase-error-deg", type=float, default=30.0,
                        help="Décalage unitaire de phase du canal (degrés).")
    parser.add_argument("--prepared-phase-deg", type=float, default=None,
                        help="Compensation préparée en B (défaut : compensation exacte).")
    parser.add_argument("--coherence", type=float, default=0.95,
                        help="Facteur de cohérence transversale eta in [0, 1].")
    parser.add_argument("--samples", type=int, default=10000,
                        help="Nombre d'états purs de Haar simulés.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Graine reproductible du générateur aléatoire.")
    parser.add_argument("--test", action="store_true",
                        help="Exécute la suite complète de vérifications croisées PASS/FAIL.")

    args = parser.parse_args(argv)

    if args.test:
        return verifier_modele_complet()

    if args.samples < 1:
        parser.error("--samples doit être supérieur à zéro.")
    if not np.isfinite(args.coherence) or not (0.0 <= args.coherence <= 1.0):
        parser.error("--coherence doit être compris entre 0 et 1.")

    phase_err_rad = math.radians(_check_angle(args.phase_error_deg, "phase-error-deg"))
    phase_prep_rad = (
        phase_err_rad
        if args.prepared_phase_deg is None
        else math.radians(_check_angle(args.prepared_phase_deg, "prepared-phase-deg"))
    )

    print("=" * 68)
    print(f" {NOM}")
    print(f" Version : {VERSION}")
    print("=" * 68)

    cond_a = simuler_condition_exacte(phase_err_rad, 0.0, args.coherence, args.samples, args.seed)
    cond_b = simuler_condition_exacte(phase_err_rad, phase_prep_rad, args.coherence, args.samples, args.seed)

    afficher_resultat("CONDITION A — Sans compensation préparée", cond_a)
    afficher_resultat("CONDITION B — Avec compensation préparée en B", cond_b)

    gain_fe = cond_b["f_e"] - cond_a["f_e"]
    gain_fmoy = cond_b["fidelite_theorique"] - cond_a["fidelite_theorique"]

    print("\nANALYSE COMPARATIVE")
    print("-" * 68)
    print(f"Seuil classique de référence (d=2)        : {2.0 / 3.0:.6f}")
    print(f"Gain sur la fidélité d'intrication Delta(F_e) : {gain_fe:+.6f}")
    print(f"Gain sur la fidélité moyenne Delta(F_bar)     : {gain_fmoy:+.6f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
