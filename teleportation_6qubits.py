#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Benchmark de téléportation quantique bipartite (2 qubits)
Registre strict de 6 qubits.

Registre :
  [0,1] Charlie (source à téléporter)
  [2,3] Alice  (moitié EPR)
  [4,5] Bob    (moitié EPR + bruit de déphasage corrélé)

Bruit :
  Déphasage spatialement corrélé (modèle GKSL).
  Résolu exactement via un multiplicateur de Schur (Hadamard-like),
  puis converti en opérateurs de Kraus diagonaux.

Opérateurs de Pauli (rôle central) :
  - PAULI_1Q  = {I, X, Y, Z}
  - PAULI_2Q  = {I⊗I, I⊗X, …, Z⊗Z}  (16 opérateurs)
  - Twirl de Pauli : moyenne sur les conjugaisons P ρ P†
  - Fidélité d’intrication F_e = <Φ⁺| J |Φ⁺>
  - DFS : sous-espaces protégés par I et ZZ (c = ±1)

Améliorations v2
  1. Monte-Carlo vectorisé (plus de boucle Python lente).
  2. Opérateurs de Pauli explicitement documentés et utilisés partout.
  3. Alignement strict avec le paquet src/qteleport.
  4. Contrôles supplémentaires (CP/TP, monotonie, rejets).
  5. CLI complète : --gamma, -c, --seed, --samples, --sweep, --json.

Dépendance : numpy >= 1.23
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import numpy.typing as npt

# =============================================================================
# 0. Constantes & Opérateurs de Pauli
# =============================================================================
C = np.complex128
N_QUBITS = 6
D_SYS = 4                     # dimension du système bipartite (2 qubits)
REAL_TOL = 1e-12
PSD_TOL = 1e-11

# --- Portes élémentaires 1 qubit ---
I2 = np.eye(2, dtype=C)
X  = np.array([[0, 1], [1, 0]], dtype=C)
Y  = np.array([[0, -1j], [1j, 0]], dtype=C)
Z  = np.array([[1, 0], [0, -1]], dtype=C)
H  = np.array([[1, 1], [1, -1]], dtype=C) / np.sqrt(2.0)

# --- Portes 2 qubits ---
CX = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 1],
    [0, 0, 1, 0],
], dtype=C)
CZ = np.diag([1, 1, 1, -1]).astype(C)

# --- Famille complète des opérateurs de Pauli ---
PAULI_1Q: List[npt.NDArray[np.complex128]] = [I2, X, Y, Z]
PAULI_2Q: List[npt.NDArray[np.complex128]] = [
    np.kron(a, b) for a in PAULI_1Q for b in PAULI_1Q
]
# Index utile : PAULI_2Q[0] = I⊗I, PAULI_2Q[15] = Z⊗Z

# Valeurs propres de Z⊗Z pour les secteurs computationnels |00>,|01>,|10>,|11>
Z_EIG = np.array([
    [1.0 - 2.0 * b for b in s]
    for s in [(0, 0), (0, 1), (1, 0), (1, 1)]
])

# État de Bell maximisé |Φ⁺⟩ = ( |00⟩ + |11⟩ ) / √2  (forme vectorisée pour Choi)
BELL_MAX = np.eye(D_SYS, dtype=C).reshape(D_SYS * D_SYS) / np.sqrt(D_SYS)

State = npt.NDArray[np.complex128]
KrausOps = List[npt.NDArray[np.complex128]]


# =============================================================================
# 1. Utilitaires
# =============================================================================
def hermitize(m: np.ndarray) -> np.ndarray:
    """Rend une matrice hermitienne (partie réelle des valeurs propres)."""
    return 0.5 * (m + m.conj().T)


def apply_gate(
    rho: np.ndarray,
    u: np.ndarray,
    qubits: Sequence[int],
) -> np.ndarray:
    """
    Applique U ρ U† par contraction de tenseurs.
    Aucune matrice 64×64 n’est jamais construite.
    """
    k = len(qubits)
    ut = u.reshape((2,) * (2 * k))
    rows = list(qubits)
    cols = [q + N_QUBITS for q in qubits]
    inner = list(range(k, 2 * k))

    out = np.tensordot(ut, rho, axes=(inner, rows))
    out = np.moveaxis(out, list(range(k)), rows)
    out = np.tensordot(ut.conj(), out, axes=(inner, cols))
    return np.moveaxis(out, list(range(k)), cols)


def validate_kraus(ks: Sequence[np.ndarray], name: str = "kraus") -> KrausOps:
    """Valide une liste d’opérateurs de Kraus (forme + finitude)."""
    ops = [np.asarray(k, dtype=C) for k in ks]
    if not ops:
        raise ValueError(f"{name} est vide.")
    for i, k in enumerate(ops):
        if k.shape != (D_SYS, D_SYS):
            raise ValueError(f"{name}[{i}] : forme {k.shape}, attendu {(D_SYS, D_SYS)}.")
        if not np.all(np.isfinite(k)):
            raise FloatingPointError(f"{name}[{i}] contient NaN/inf.")
    return ops


def kraus_trace_error(ks: Sequence[np.ndarray]) -> float:
    """Erreur de trace-préservation : ||∑ K†K − I||."""
    ops = validate_kraus(ks)
    return float(np.linalg.norm(sum(k.conj().T @ k for k in ops) - np.eye(D_SYS)))


# =============================================================================
# 2. Modèle de bruit (déphasage corrélé)
# =============================================================================
def check_params(gamma: float, c: float) -> None:
    if not np.isfinite(gamma) or gamma < 0.0:
        raise ValueError(f"gamma >= 0 requis ; reçu {gamma}.")
    if not np.isfinite(c) or abs(c) > 1.0 + REAL_TOL:
        raise ValueError(f"c ∈ [-1, 1] requis ; reçu {c}.")


def dephasing_schur(gamma: float, c: float) -> np.ndarray:
    """
    Matrice de Schur du canal de déphasage spatialement corrélé.

    M_xy = exp( −2γ ( |d|² + 2 c d₀ d₁ ) )
    où d = (z_y − z_x)/2 et z sont les valeurs propres de Z sur chaque qubit.
    """
    check_params(gamma, c)
    c = float(np.clip(c, -1.0, 1.0))
    d = (Z_EIG[None, :, :] - Z_EIG[:, None, :]) / 2.0   # shape (4,4,2)
    q = (d ** 2).sum(axis=-1) + 2.0 * c * d[..., 0] * d[..., 1]
    return np.exp(-2.0 * gamma * q)


def schur_to_kraus(m: np.ndarray) -> KrausOps:
    """Diagonalisation → opérateurs de Kraus diagonaux (forme de Kraus exacte)."""
    w, v = np.linalg.eigh(m)
    if w.min() < -PSD_TOL:
        raise ValueError(f"Matrice de Schur non PSD : λ_min = {w.min():.3e}.")
    return [
        np.diag(np.sqrt(lam) * v[:, i]).astype(C)
        for i, lam in enumerate(w)
        if lam > REAL_TOL
    ]


def kraus_channel(ks: Sequence[np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    """Construit le superopérateur ρ ↦ ∑ K ρ K†."""
    ops = validate_kraus(ks)
    return lambda rho: sum(k @ rho @ k.conj().T for k in ops)


# =============================================================================
# 3. Protocole de téléportation (6 qubits, mesure différée)
# =============================================================================
def teleport(
    rho_in: np.ndarray,
    noise: Optional[Sequence[np.ndarray]] = None,
) -> np.ndarray:
    """
    Protocole complet de téléportation bipartite.

    1. Préparation de deux paires EPR (Alice-Bob)
    2. Application du bruit sur la moitié de Bob
    3. Mesure de Bell (Charlie + Alice)
    4. Corrections unitaires (X / Z) sur Bob
    """
    rho_in = np.asarray(rho_in, dtype=C)
    if rho_in.shape != (D_SYS, D_SYS):
        raise ValueError(f"rho_in doit être 4×4 ; reçu {rho_in.shape}.")
    if not np.all(np.isfinite(rho_in)):
        raise FloatingPointError("rho_in contient NaN/inf.")

    # État initial : ρ_in ⊗ |00…0⟩⟨00…0|
    vac = np.zeros((16, 16), dtype=C)
    vac[0, 0] = 1.0
    rho = np.kron(rho_in, vac).reshape((2,) * (2 * N_QUBITS))

    # Création des paires EPR
    for a, b in ((2, 4), (3, 5)):
        rho = apply_gate(rho, H, [a])
        rho = apply_gate(rho, CX, [a, b])

    # Bruit CPTP sur Bob (qubits 4 et 5)
    if noise is not None:
        ks = validate_kraus(noise, "noise")
        rho = sum(apply_gate(rho, k, [4, 5]) for k in ks)

    # Mesure de Bell (Charlie + Alice)
    for c, a in ((0, 2), (1, 3)):
        rho = apply_gate(rho, CX, [c, a])
        rho = apply_gate(rho, H, [c])

    # Corrections différées (X et Z de Pauli)
    for c, a, b in ((0, 2, 4), (1, 3, 5)):
        rho = apply_gate(rho, CX, [a, b])   # correction X
        rho = apply_gate(rho, CZ, [c, b])   # correction Z

    # Trace partielle → état de sortie 4×4
    return np.einsum("iaib->ab", rho.reshape(16, 4, 16, 4))


def choi_from_map(fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """
    Matrice de Choi du superopérateur fn.
    Convention : J = (1/d) ∑_{ij} fn(|i⟩⟨j|) ⊗ |i⟩⟨j|
    (trace 1 si fn est trace-préservant).
    """
    j = np.zeros((D_SYS ** 2, D_SYS ** 2), dtype=C)
    for a in range(D_SYS):
        for b in range(D_SYS):
            e = np.zeros((D_SYS, D_SYS), dtype=C)
            e[a, b] = 1.0
            j += np.kron(fn(e), e)
    return j / D_SYS


def audit_choi(j: np.ndarray) -> Tuple[float, float]:
    """Retourne (violation CP, violation TP)."""
    wmin = float(np.linalg.eigvalsh(hermitize(j)).min())
    cp = max(0.0, -wmin) if wmin < -PSD_TOL else 0.0
    ptr = np.einsum("aiaj->ij", j.reshape(D_SYS, D_SYS, D_SYS, D_SYS))
    tp = float(np.linalg.norm(ptr - np.eye(D_SYS) / D_SYS))
    return cp, tp


def pauli_twirl(fn: Callable[[np.ndarray], np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    """
    Twirl de Pauli : moyenne sur les 16 conjugaisons P ρ P†.
    Rend le canal diagonal dans la base de Pauli (utile pour les fidélités).
    """
    return lambda r: sum(
        p.conj().T @ fn(p @ r @ p.conj().T) @ p for p in PAULI_2Q
    ) / 16.0


def entanglement_fidelity(j: np.ndarray) -> float:
    """F_e = ⟨Φ⁺| J |Φ⁺⟩ (fidélité d’intrication)."""
    return float(np.real(BELL_MAX.conj() @ j @ BELL_MAX))


def horodecki(fe: float) -> float:
    """Formule de Horodecki : F_avg = (d F_e + 1) / (d + 1)."""
    return (D_SYS * fe + 1.0) / (D_SYS + 1.0)


def vectorized_haar_fidelities(
    choi_matrix: np.ndarray,
    rng: np.random.Generator,
    samples: int,
) -> Tuple[float, float]:
    """
    Monte-Carlo vectorisé des fidélités sur états de Haar.
    Beaucoup plus rapide qu’une boucle Python pure.
    """
    # États de Haar (normalisation L2)
    v = rng.normal(size=(samples, D_SYS)) + 1j * rng.normal(size=(samples, D_SYS))
    psi = v / np.linalg.norm(v, axis=1, keepdims=True)

    # Reshape Choi → tenseur 4 indices
    J = choi_matrix.reshape(D_SYS, D_SYS, D_SYS, D_SYS)

    # F = d * ∑ J[x,y,z,w] ψ*_x ψ_y ψ_z ψ*_w
    fids = D_SYS * np.einsum(
        "abcd,na,nb,nc,nd->n",
        J, psi.conj(), psi, psi, psi.conj(),
    ).real

    mean = float(fids.mean())
    sem = float(fids.std(ddof=1) / np.sqrt(samples))
    return mean, sem


# =============================================================================
# 4. Audit / Benchmark
# =============================================================================
class Audit:
    def __init__(self, quiet: bool = False) -> None:
        self.records: List[Tuple[str, bool, float]] = []
        self.quiet = quiet

    def check(self, desc: str, residual: float, tol: float = 1e-9) -> None:
        ok = bool(residual < tol)
        self.records.append((desc, ok, float(residual)))
        if not self.quiet:
            status = "PASS" if ok else "FAIL"
            print(f"  [{status}] {desc:<62} résidu = {residual:.2e}")

    @staticmethod
    def raises(exc: type, fn: Callable, *a, **k) -> float:
        try:
            fn(*a, **k)
        except exc:
            return 0.0
        except Exception:
            return 1.0
        return 1.0

    def summary(self) -> int:
        ok = sum(1 for _, o, _ in self.records if o)
        if not self.quiet:
            print("\n" + "=" * 80)
            print(f" BILAN : {ok}/{len(self.records)} contrôles satisfaits.")
            print("=" * 80)
        return 0 if ok == len(self.records) else 1


def run_benchmark(
    gamma: float,
    c: float,
    seed: int,
    samples: int,
    quiet: bool = False,
) -> Tuple[int, Dict]:
    au = Audit(quiet)
    rng = np.random.default_rng(seed)
    say = (lambda *a, **k: None) if quiet else print

    say("=" * 80)
    say(f" TÉLÉPORTATION 2 QUBITS — REGISTRE 6 QUBITS")
    say(f" gamma = {gamma:.3f}  |  c = {c:.3f}  |  seed = {seed}  |  samples = {samples}")
    say("=" * 80)

    # ------------------------------------------------------------------ A
    say("\nA. Limite unitaire (sans bruit)")
    bell = np.array([1, 0, 0, 1], dtype=C) / np.sqrt(2.0)
    out = teleport(np.outer(bell, bell.conj()))
    au.check("Fidélité état de Bell = 1", abs(np.real(bell.conj() @ out @ bell) - 1.0))

    # État de Haar aléatoire
    v = rng.normal(size=D_SYS) + 1j * rng.normal(size=D_SYS)
    psi = (v / np.linalg.norm(v)).astype(C)
    out = teleport(np.outer(psi, psi.conj()))
    au.check("Fidélité état de Haar aléatoire = 1", abs(np.real(psi.conj() @ out @ psi) - 1.0))

    # ------------------------------------------------------------------ B
    say("\nB. Canal de bruit corrélé (opérateurs de Kraus via Schur)")
    m = dephasing_schur(gamma, c)
    ks = schur_to_kraus(m)
    chan = kraus_channel(ks)
    jn = choi_from_map(chan)
    cp, tp = audit_choi(jn)

    au.check("Schur : symétrique + diag = 1", np.linalg.norm(m - m.T) + np.linalg.norm(np.diag(m) - 1))
    au.check("Kraus : trace-préservant", kraus_trace_error(ks))
    au.check("Choi du bruit : CP", cp)
    au.check("Choi du bruit : TP", tp)

    # ------------------------------------------------------------------ C
    say("\nC. Superopérateur effectif de téléportation")
    jt = choi_from_map(lambda r: teleport(r, ks))
    cp, tp = audit_choi(jt)
    au.check("Téléportation : CP", cp)
    au.check("Téléportation : TP", tp)

    # ------------------------------------------------------------------ D — Pauli au centre
    say("\nD. Twirl de Pauli & fidélités (rôle central des opérateurs de Pauli)")
    jw = choi_from_map(pauli_twirl(chan))
    au.check("Choi(téléportation) == Choi(bruit twirlé par Pauli)", np.linalg.norm(jt - jw))

    fe = entanglement_fidelity(jt)
    # Relation exacte : F_e = (1/16) ∑_{x,y} M_xy
    au.check("F_e == (1/16) ∑ M_xy", abs(fe - m.sum() / 16.0))

    fbar = horodecki(fe)
    seuil = 2.0 / (D_SYS + 1.0)
    say(f"      → F_e = {fe:.4f}  |  F_avg (Horodecki) = {fbar:.4f}  |  seuil classique = {seuil:.4f}")

    # ------------------------------------------------------------------ E
    say("\nE. Monte-Carlo vectorisé sur états de Haar")
    mean, sem = vectorized_haar_fidelities(jt, rng, samples)
    z = abs(mean - fbar) / max(sem, 1e-15)
    say(f"      → F_MC = {mean:.4f} ± {sem:.4f}  |  F_Horodecki = {fbar:.4f}  |  z = {z:.2f}")
    au.check("Accord MC / Horodecki (z < 4)", z, tol=4.0)

    # ------------------------------------------------------------------ F — DFS via Pauli I et ZZ
    say("\nF. Sous-espaces sans décohérence (DFS) — protection par I et ZZ")
    say("      (le DFS protège la transmission directe, pas la téléportation :")
    say("       le bruit agit sur toute la moitié EPR de Bob)")

    for cc, label, vec in (
        (1.0, "c = +1, span{|01⟩,|10⟩}", [0, 1, 1, 0]),
        (-1.0, "c = −1, span{|00⟩,|11⟩}", [1, 0, 0, 1]),
    ):
        kk = schur_to_kraus(dephasing_schur(gamma, cc))
        v = np.array(vec, dtype=C) / np.sqrt(2.0)
        r = np.outer(v, v.conj())

        f_dir = float(np.real(v.conj() @ kraus_channel(kk)(r) @ v))
        f_tel = float(np.real(v.conj() @ teleport(r, kk) @ v))

        # Projection sur les stabilisateurs Pauli I⊗I et Z⊗Z
        jk = choi_from_map(kraus_channel(kk))
        w = [
            BELL_MAX.conj()
            @ np.kron(p, np.eye(D_SYS)).conj().T
            @ jk
            @ np.kron(p, np.eye(D_SYS))
            @ BELL_MAX
            for p in (PAULI_2Q[0], PAULI_2Q[15])   # I et ZZ
        ]
        au.check(f"DFS direct F=1 ({label})", abs(f_dir - 1.0))
        au.check(f"DFS téléportation = p_II + p_ZZ ({label})", abs(f_tel - float(np.real(sum(w)))))
        say(f"      → {label} : F_direct = {f_dir:.4f}  |  F_téléportation = {f_tel:.4f}")

    # ------------------------------------------------------------------ G
    say("\nG. Monotonie & garde-fous")
    f_prev = 1.0 + 1e-12
    mono = 0.0
    for g in (0.0, 0.25, 0.5, 1.0, 2.0):
        f_g = dephasing_schur(g, c).sum() / 16.0
        mono = max(mono, f_g - f_prev)
        f_prev = f_g
    au.check("F_e décroît avec gamma", mono, tol=1e-12)

    au.check("Rejet dimension ≠ 4", au.raises(ValueError, teleport, np.eye(2)))
    au.check("Rejet |c| > 1", au.raises(ValueError, dephasing_schur, 0.5, 2.0))
    au.check("Rejet gamma < 0", au.raises(ValueError, dephasing_schur, -0.1, 0.5))
    au.check("Rejet gamma NaN", au.raises(ValueError, dephasing_schur, float("nan"), 0.5))
    au.check("Rejet Kraus mauvaise forme", au.raises(ValueError, teleport, np.eye(4), [np.eye(2)]))

    summary = {
        "gamma": gamma,
        "c": c,
        "F_e": fe,
        "F_avg": fbar,
        "F_MC": mean,
        "F_MC_sem": sem,
        "classical_threshold": seuil,
        "checks_passed": sum(1 for _, o, _ in au.records if o),
        "checks_total": len(au.records),
    }
    return au.summary(), summary


def sweep(gamma: float) -> None:
    print(f"\n Balayage de la corrélation spatiale (gamma = {gamma:.3f})")
    print("   c      F_e      F_avg    > seuil classique (0.4)")
    for c_val in np.linspace(-1.0, 1.0, 9):
        fe = dephasing_schur(gamma, float(c_val)).sum() / 16.0
        fb = horodecki(fe)
        print(f" {c_val:+.2f}   {fe:.4f}   {fb:.4f}   {'oui' if fb > 0.4 else 'non'}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Benchmark de téléportation quantique (6 qubits) — Pauli au centre",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--gamma", type=float, default=0.5, help="taux de déphasage")
    ap.add_argument("-c", "--correlation", type=float, default=0.6, help="corrélation spatiale")
    ap.add_argument("--seed", type=int, default=20261213, help="graine aléatoire")
    ap.add_argument("--samples", type=int, default=1000, help="états de Haar (Monte-Carlo)")
    ap.add_argument("--sweep", action="store_true", help="tableau F_e en fonction de c")
    ap.add_argument("--json", action="store_true", help="sortie JSON seule")
    args = ap.parse_args(argv)

    try:
        code, res = run_benchmark(
            args.gamma, args.correlation, args.seed, args.samples, quiet=args.json
        )
        if args.json:
            print(json.dumps(res, indent=2))
        elif args.sweep:
            sweep(args.gamma)
        return code
    except Exception as exc:
        print(f"\n[FATAL] {type(exc).__name__} : {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
