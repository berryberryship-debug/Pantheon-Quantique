#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Benchmark de téléportation quantique bipartite (2 qubits) — registre strict de 6 qubits.

Registre : [0,1] Charlie (source) | [2,3] Alice | [4,5] Bob (bruité).
Bruit    : déphasage spatialement corrélé (GKSL), résolu exactement par un
           multiplicateur de Schur de type Hadamard, converti en opérateurs de Kraus.

Améliorations par rapport à la version initiale
  1. Les portes sont appliquées par contraction de tenseurs (aucune matrice 64x64
     n'est construite) : même physique, nettement plus rapide.
  2. Test indépendant : fidélité moyenne sur états de Haar (Monte-Carlo, avec score z)
     comparée à la formule de Horodecki F = (d F_e + 1)/(d + 1). Le générateur
     aléatoire, auparavant inutilisé, sert enfin.
  3. Contrôles supplémentaires : cas c = -1 (autre DFS), monotonie en gamma,
     tolérance de Choi relative, rejet d'entrées invalides élargi.
  4. Interface : --seed, --samples, --sweep (tableau F_e en fonction de c), --json.
  5. Validation de c plus stricte (pas de troncature silencieuse hors de [-1, 1]).

Dépendances : numpy >= 1.20.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# -----------------------------------------------------------------------------
# 0. Constantes
# -----------------------------------------------------------------------------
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

# Valeurs propres de Z pour les secteurs |q1 q2> = 00, 01, 10, 11
Z_EIG = np.array([[1.0 - 2.0 * b for b in s] for s in [(0, 0), (0, 1), (1, 0), (1, 1)]])
BELL_MAX = np.eye(D_SYS, dtype=C).reshape(D_SYS * D_SYS) / np.sqrt(D_SYS)


# -----------------------------------------------------------------------------
# 1. Utilitaires
# -----------------------------------------------------------------------------
def hermitize(m: np.ndarray) -> np.ndarray:
    return 0.5 * (m + m.conj().T)


def apply_gate(rho: np.ndarray, u: np.ndarray, qubits: Sequence[int]) -> np.ndarray:
    """rho (tenseur (2,)*12) -> U rho U^dagger, U agissant sur `qubits`."""
    k = len(qubits)
    ut = u.reshape((2,) * (2 * k))
    rows = list(qubits)
    cols = [q + N_QUBITS for q in qubits]
    inner = list(range(k, 2 * k))
    out = np.tensordot(ut, rho, axes=(inner, rows))
    out = np.moveaxis(out, list(range(k)), rows)
    out = np.tensordot(ut.conj(), out, axes=(inner, cols))
    return np.moveaxis(out, list(range(k)), cols)


def validate_kraus(ks: Sequence[np.ndarray], name: str = "kraus") -> List[np.ndarray]:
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
    ops = validate_kraus(ks)
    return float(np.linalg.norm(sum(k.conj().T @ k for k in ops) - np.eye(D_SYS)))


# -----------------------------------------------------------------------------
# 2. Modèle de bruit
# -----------------------------------------------------------------------------
def check_params(gamma: float, c: float) -> None:
    if not np.isfinite(gamma) or gamma < 0.0:
        raise ValueError(f"gamma >= 0 requis ; reçu {gamma}.")
    if not np.isfinite(c) or abs(c) > 1.0 + REAL_TOL:
        raise ValueError(f"c dans [-1, 1] requis ; reçu {c}.")


def dephasing_schur(gamma: float, c: float) -> np.ndarray:
    """M_xy = exp(-2 gamma (|d|^2 + 2 c d0 d1)), d = (z_y - z_x)/2."""
    check_params(gamma, c)
    c = float(np.clip(c, -1.0, 1.0))
    d = (Z_EIG[None, :, :] - Z_EIG[:, None, :]) / 2.0        # d[x, y, :]
    q = (d ** 2).sum(-1) + 2.0 * c * d[..., 0] * d[..., 1]
    return np.exp(-2.0 * gamma * q)


def schur_to_kraus(m: np.ndarray) -> List[np.ndarray]:
    w, v = np.linalg.eigh(m)
    if w.min() < -PSD_TOL:
        raise ValueError(f"Schur non PSD : lambda_min = {w.min():.3e}.")
    return [np.diag(np.sqrt(l) * v[:, i]).astype(C) for i, l in enumerate(w) if l > REAL_TOL]


def kraus_channel(ks: Sequence[np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    ops = validate_kraus(ks)
    return lambda rho: sum(k @ rho @ k.conj().T for k in ops)


# -----------------------------------------------------------------------------
# 3. Protocole de téléportation (6 qubits, mesure différée)
# -----------------------------------------------------------------------------
def teleport(rho_in: np.ndarray, noise: Optional[Sequence[np.ndarray]] = None) -> np.ndarray:
    rho_in = np.asarray(rho_in, dtype=C)
    if rho_in.shape != (D_SYS, D_SYS):
        raise ValueError(f"rho_in doit être 4x4 ; reçu {rho_in.shape}.")
    if not np.all(np.isfinite(rho_in)):
        raise FloatingPointError("rho_in contient NaN/inf.")

    vac = np.zeros((16, 16), dtype=C)
    vac[0, 0] = 1.0
    rho = np.kron(rho_in, vac).reshape((2,) * (2 * N_QUBITS))

    for a, b in ((2, 4), (3, 5)):                       # paires EPR
        rho = apply_gate(rho, H, [a])
        rho = apply_gate(rho, CX, [a, b])

    if noise is not None:                               # bruit CPTP sur Bob
        ks = validate_kraus(noise, "noise")
        rho = sum(apply_gate(rho, k, [4, 5]) for k in ks)

    for c, a in ((0, 2), (1, 3)):                       # mesure de Bell
        rho = apply_gate(rho, CX, [c, a])
        rho = apply_gate(rho, H, [c])

    for c, a, b in ((0, 2, 4), (1, 3, 5)):              # corrections (différées)
        rho = apply_gate(rho, CX, [a, b])
        rho = apply_gate(rho, CZ, [c, b])

    return np.einsum("iaib->ab", rho.reshape(16, 4, 16, 4))


def choi_from_map(fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """J = (1/d) sum_ij fn(|i><j|) (x) |i><j|  (tr J = 1 si fn est TP)."""
    j = np.zeros((D_SYS ** 2, D_SYS ** 2), dtype=C)
    for a in range(D_SYS):
        for b in range(D_SYS):
            e = np.zeros((D_SYS, D_SYS), dtype=C)
            e[a, b] = 1.0
            j += np.kron(fn(e), e)
    return j / D_SYS


def audit_choi(j: np.ndarray) -> Tuple[float, float]:
    wmin = float(np.linalg.eigvalsh(hermitize(j)).min())
    cp = max(0.0, -wmin) if wmin < -PSD_TOL else 0.0
    ptr = np.einsum("aiaj->ij", j.reshape(D_SYS, D_SYS, D_SYS, D_SYS))
    tp = float(np.linalg.norm(ptr - np.eye(D_SYS) / D_SYS))
    return cp, tp


def pauli_twirl(fn: Callable[[np.ndarray], np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    return lambda r: sum(p.conj().T @ fn(p @ r @ p.conj().T) @ p for p in PAULI_2Q) / 16.0


def entanglement_fidelity(j: np.ndarray) -> float:
    return float(np.real(BELL_MAX.conj() @ j @ BELL_MAX))


def horodecki(fe: float) -> float:
    return (D_SYS * fe + 1.0) / (D_SYS + 1.0)


def haar_state(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=D_SYS) + 1j * rng.normal(size=D_SYS)
    return (v / np.linalg.norm(v)).astype(C)


# -----------------------------------------------------------------------------
# 4. Audit
# -----------------------------------------------------------------------------
class Audit:
    def __init__(self, quiet: bool = False) -> None:
        self.records: List[Tuple[str, bool, float]] = []
        self.quiet = quiet

    def check(self, desc: str, residual: float, tol: float = 1e-9) -> None:
        ok = bool(residual < tol)
        self.records.append((desc, ok, float(residual)))
        if not self.quiet:
            print(f"  [{'PASS' if ok else 'FAIL'}] {desc:<62} résidu = {residual:.2e}")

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


def run_benchmark(gamma: float, c: float, seed: int, samples: int, quiet: bool = False) -> Tuple[int, Dict]:
    au = Audit(quiet)
    rng = np.random.default_rng(seed)
    say = (lambda *a: None) if quiet else print
    say("=" * 80)
    say(f" TÉLÉPORTATION 2 QUBITS, REGISTRE 6 QUBITS | gamma = {gamma:.3f}, c = {c:.3f}, seed = {seed}")
    say("=" * 80)

    say("\nA. Limite unitaire (sans bruit)")
    bell = np.array([1, 0, 0, 1], dtype=C) / np.sqrt(2.0)
    out = teleport(np.outer(bell, bell.conj()))
    au.check("Fidélité état de Bell = 1", abs(np.real(bell.conj() @ out @ bell) - 1.0))
    psi = haar_state(rng)
    out = teleport(np.outer(psi, psi.conj()))
    au.check("Fidélité état de Haar aléatoire = 1", abs(np.real(psi.conj() @ out @ psi) - 1.0))

    say("\nB. Canal de bruit corrélé sur Bob")
    m = dephasing_schur(gamma, c)
    ks = schur_to_kraus(m)
    chan = kraus_channel(ks)
    jn = choi_from_map(chan)
    cp, tp = audit_choi(jn)
    au.check("Schur : symétrique, diagonale = 1", np.linalg.norm(m - m.T) + np.linalg.norm(np.diag(m) - 1))
    au.check("Kraus : TP", kraus_trace_error(ks))
    au.check("Choi du bruit : CP", cp)
    au.check("Choi du bruit : TP", tp)

    say("\nC. Superopérateur effectif de téléportation")
    jt = choi_from_map(lambda r: teleport(r, ks))
    cp, tp = audit_choi(jt)
    au.check("Téléportation : CP", cp)
    au.check("Téléportation : TP", tp)

    say("\nD. Twirl de Pauli et fidélités")
    jw = choi_from_map(pauli_twirl(chan))
    au.check("Choi(téléportation) == Choi(bruit twirlé)", np.linalg.norm(jt - jw))
    fe = entanglement_fidelity(jt)
    au.check("F_e mesuré == (1/16) sum M_xy", abs(fe - m.sum() / 16.0))
    fbar = horodecki(fe)
    seuil = 2.0 / (D_SYS + 1.0)
    say(f"      -> F_e = {fe:.4f} | F_moy = {fbar:.4f} | seuil classique = {seuil:.4f}")

    say("\nE. Vérification indépendante : fidélité moyenne sur états de Haar (Monte-Carlo)")
    fids = np.empty(samples)
    for s in range(samples):
        p = haar_state(rng)
        fids[s] = np.real(p.conj() @ teleport(np.outer(p, p.conj()), ks) @ p)
    mean, sem = float(fids.mean()), float(fids.std(ddof=1) / np.sqrt(samples))
    z = abs(mean - fbar) / max(sem, 1e-15)
    say(f"      -> F_MC = {mean:.4f} ± {sem:.4f} | F_Horodecki = {fbar:.4f} | z = {z:.2f}")
    au.check("Accord Monte-Carlo / Horodecki (z < 4)", z, tol=4.0)

    say("\nF. Sous-espaces sans décohérence (DFS) : canal direct vs téléportation")
    say("      (le DFS protège la transmission directe, pas la téléportation :")
    say("       le bruit sur la demi-paire EPR de Bob touche tout l'espace de Bob)")
    for cc, label, vec in ((1.0, "c = +1, {|01>,|10>}", [0, 1, 1, 0]),
                           (-1.0, "c = -1, {|00>,|11>}", [1, 0, 0, 1])):
        kk = schur_to_kraus(dephasing_schur(gamma, cc))
        v = np.array(vec, dtype=C) / np.sqrt(2.0)
        r = np.outer(v, v.conj())
        f_dir = float(np.real(v.conj() @ kraus_channel(kk)(r) @ v))
        f_tel = float(np.real(v.conj() @ teleport(r, kk) @ v))
        jk = choi_from_map(kraus_channel(kk))
        w = [BELL_MAX.conj() @ np.kron(p, np.eye(D_SYS)).conj().T @ jk @ np.kron(p, np.eye(D_SYS)) @ BELL_MAX
             for p in (PAULI_2Q[0], PAULI_2Q[15])]            # I et Z1Z2 : fixent l'état à une phase près
        au.check(f"DFS, canal direct : F = 1 ({label})", abs(f_dir - 1.0))
        au.check(f"DFS, téléportation : F = p_II + p_ZZ ({label})", abs(f_tel - float(np.real(sum(w)))))
        say(f"      -> {label} : F_direct = {f_dir:.4f} | F_téléportation = {f_tel:.4f}")

    say("\nG. Monotonie et garde-fous")
    f_prev = 1.0 + 1e-12
    mono = 0.0
    for g in (0.0, 0.25, 0.5, 1.0, 2.0):
        f_g = dephasing_schur(g, c).sum() / 16.0
        mono = max(mono, f_g - f_prev)
        f_prev = f_g
    au.check("F_e décroît avec gamma", mono, tol=1e-12)
    au.check("Rejet dimension != 4", au.raises(ValueError, teleport, np.eye(2)))
    au.check("Rejet |c| > 1", au.raises(ValueError, dephasing_schur, 0.5, 2.0))
    au.check("Rejet gamma < 0", au.raises(ValueError, dephasing_schur, -0.1, 0.5))
    au.check("Rejet gamma NaN", au.raises(ValueError, dephasing_schur, float("nan"), 0.5))
    au.check("Rejet Kraus de mauvaise forme", au.raises(ValueError, teleport, np.eye(4), [np.eye(2)]))

    summary = {"gamma": gamma, "c": c, "F_e": fe, "F_avg": fbar, "F_MC": mean,
               "F_MC_sem": sem, "classical_threshold": seuil,
               "checks_passed": sum(1 for _, o, _ in au.records if o), "checks_total": len(au.records)}
    return au.summary(), summary


def sweep(gamma: float) -> None:
    print(f"\n Balayage de la corrélation (gamma = {gamma:.3f})")
    print("   c      F_e      F_moy    > seuil classique (0.4)")
    for c in np.linspace(-1.0, 1.0, 9):
        fe = dephasing_schur(gamma, float(c)).sum() / 16.0
        fb = horodecki(fe)
        print(f" {c:+.2f}   {fe:.4f}   {fb:.4f}   {'oui' if fb > 0.4 else 'non'}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark de téléportation (6 qubits)",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--gamma", type=float, default=0.5, help="taux de déphasage")
    ap.add_argument("--correlation", "-c", type=float, default=0.6, help="corrélation spatiale")
    ap.add_argument("--seed", type=int, default=20261211, help="graine aléatoire")
    ap.add_argument("--samples", type=int, default=300, help="états de Haar (Monte-Carlo)")
    ap.add_argument("--sweep", action="store_true", help="tableau F_e en fonction de c")
    ap.add_argument("--json", action="store_true", help="sortie JSON seule")
    a = ap.parse_args(argv)
    try:
        code, res = run_benchmark(a.gamma, a.correlation, a.seed, a.samples, quiet=a.json)
        if a.json:
            print(json.dumps(res, indent=2))
        elif a.sweep:
            sweep(a.gamma)
        return code
    except Exception as exc:
        print(f"\n[FATAL] {type(exc).__name__} : {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
