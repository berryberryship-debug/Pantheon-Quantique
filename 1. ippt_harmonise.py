#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PANTHEON QUANTIQUE — IPPT-01
Compensation de phase sur un canal de qubit.

Modèle :
    E(rho) = sum_k K_k rho K_k†
    K0 = sqrt(1-p) U_z(delta)
    K1 = sqrt(p) U_z(delta) Z
    eta = 1 - 2p, delta = phase_erreur - phase_preparee.

Ce modèle teste une compensation de phase connue. Il ne simule pas
à lui seul un protocole de téléportation ni une immersion relationnelle.
Dépendance : NumPy.
"""

from __future__ import annotations

import argparse
import math
import sys
from typing import Callable, Sequence

import numpy as np

C = np.complex128
D = 2
REAL_TOL = 1e-12
PSD_TOL = 1e-11
TRACE_TOL = 1e-10
HERMITICITY_TOL = 1e-10
TEST_TOL = 1e-9

I2 = np.eye(2, dtype=C)
X = np.array([[0, 1], [1, 0]], dtype=C)
Y = np.array([[0, -1j], [1j, 0]], dtype=C)
Z = np.array([[1, 0], [0, -1]], dtype=C)
PHI_PLUS = np.eye(2, dtype=C).reshape(4) / np.sqrt(2.0)

for _m in (I2, X, Y, Z, PHI_PLUS):
    _m.flags.writeable = False


def finite_scalar(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} doit être fini.")
    return value


def hermitize(matrix: np.ndarray) -> np.ndarray:
    return 0.5 * (matrix + matrix.conj().T)


def validate_density(rho: np.ndarray, dim: int = 2) -> np.ndarray:
    rho = np.asarray(rho, dtype=C)
    if rho.shape != (dim, dim):
        raise ValueError(f"Dimension attendue : {(dim, dim)}, reçu : {rho.shape}.")
    if not np.all(np.isfinite(rho)):
        raise ValueError("La matrice contient NaN ou infini.")
    herr = float(np.linalg.norm(rho - rho.conj().T))
    terr = float(abs(np.trace(rho) - 1.0))
    mineig = float(np.linalg.eigvalsh(hermitize(rho)).min())
    if herr > HERMITICITY_TOL:
        raise ValueError(f"Matrice non hermitienne : {herr:.3e}.")
    if terr > TRACE_TOL:
        raise ValueError(f"Trace incorrecte : {terr:.3e}.")
    if mineig < -PSD_TOL:
        raise ValueError(f"Matrice non positive : lambda_min={mineig:.3e}.")
    return hermitize(rho)


def density_from_bloch(r: np.ndarray) -> np.ndarray:
    r = np.asarray(r, dtype=np.float64)
    if r.shape != (3,) or not np.all(np.isfinite(r)):
        raise ValueError("Le vecteur de Bloch doit contenir trois valeurs finies.")
    if float(np.dot(r, r)) > 1.0 + REAL_TOL:
        raise ValueError("Le vecteur de Bloch est hors de la sphère unité.")
    return validate_density((I2 + r[0] * X + r[1] * Y + r[2] * Z) / 2.0)


def random_pure_bloch(rng: np.random.Generator) -> np.ndarray:
    z = float(rng.uniform(-1.0, 1.0))
    phi = float(rng.uniform(0.0, 2.0 * math.pi))
    radius = math.sqrt(max(0.0, 1.0 - z * z))
    return np.array([radius * math.cos(phi), radius * math.sin(phi), z])


def uz(angle: float) -> np.ndarray:
    angle = finite_scalar(angle, "angle")
    return np.diag([np.exp(-0.5j * angle), np.exp(0.5j * angle)]).astype(C)


def ippt_kraus(delta: float, coherence: float) -> list[np.ndarray]:
    delta = finite_scalar(delta, "delta")
    coherence = finite_scalar(coherence, "coherence")
    if not 0.0 <= coherence <= 1.0:
        raise ValueError("coherence doit appartenir à [0, 1].")
    p = (1.0 - coherence) / 2.0
    u = uz(delta)
    return [math.sqrt(1.0 - p) * u, math.sqrt(p) * (u @ Z)]


def apply_kraus(rho: np.ndarray, kraus: Sequence[np.ndarray]) -> np.ndarray:
    rho = np.asarray(rho, dtype=C)
    out = np.zeros_like(rho, dtype=C)
    for k in kraus:
        out += k @ rho @ k.conj().T
    return out


def channel_from_kraus(kraus: Sequence[np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    ops = [np.asarray(k, dtype=C) for k in kraus]
    if not ops or any(k.shape != (2, 2) for k in ops):
        raise ValueError("Liste d'opérateurs de Kraus invalide.")
    return lambda rho: apply_kraus(rho, ops)


def choi_state(channel: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Choi normalisé, ordre des facteurs (sortie, référence)."""
    j = np.zeros((4, 4), dtype=C)
    for i in range(2):
        for k in range(2):
            e = np.zeros((2, 2), dtype=C)
            e[i, k] = 1.0
            j += np.kron(channel(e), e)
    return j / 2.0


def validate_cptp(channel: Callable[[np.ndarray], np.ndarray]) -> dict:
    j = choi_state(channel)
    herm_error = float(np.linalg.norm(j - j.conj().T))
    eig_min = float(np.linalg.eigvalsh(hermitize(j)).min())
    cp_violation = max(0.0, -eig_min)
    # Tr_sortie(J) = I_reference / 2.
    tensor = j.reshape(2, 2, 2, 2)
    ptr = np.einsum("aiaj->ij", tensor)
    tp_error = float(np.linalg.norm(ptr - I2 / 2.0))
    passed = (
        herm_error <= HERMITICITY_TOL
        and cp_violation <= PSD_TOL
        and tp_error <= TRACE_TOL
    )
    return {
        "hermiticity_error": herm_error,
        "choi_min_eigenvalue": eig_min,
        "cp_violation": cp_violation,
        "tp_error": tp_error,
        "pass": passed,
    }


def entanglement_fidelity(j: np.ndarray) -> float:
    return float(np.real(PHI_PLUS.conj() @ j @ PHI_PLUS))


def average_fidelity_from_choi(j: np.ndarray) -> float:
    fe = entanglement_fidelity(j)
    return (2.0 * fe + 1.0) / 3.0


def state_fidelity_pure(rho_source: np.ndarray, rho_output: np.ndarray) -> float:
    return float(np.real(np.trace(rho_source @ rho_output)))


def simulate(phase_error: float, phase_prepared: float,
             coherence: float, samples: int, seed: int) -> dict:
    if samples < 1:
        raise ValueError("samples doit être supérieur ou égal à 1.")
    delta = finite_scalar(phase_error, "phase_error") - finite_scalar(
        phase_prepared, "phase_prepared"
    )
    kraus = ippt_kraus(delta, coherence)
    channel = channel_from_kraus(kraus)
    j = choi_state(channel)
    cptp = validate_cptp(channel)
    fe = entanglement_fidelity(j)
    f_exact = average_fidelity_from_choi(j)

    rng = np.random.default_rng(seed)
    values = []
    for _ in range(samples):
        rho = density_from_bloch(random_pure_bloch(rng))
        values.append(state_fidelity_pure(rho, channel(rho)))
    mc = float(np.mean(values))
    se = float(np.std(values, ddof=1) / math.sqrt(samples)) if samples > 1 else 0.0

    direct = 2.0 / 3.0 + coherence * math.cos(delta) / 3.0
    return {
        "delta_deg": math.degrees(delta),
        "F_e": fe,
        "F_exact": f_exact,
        "F_formula": direct,
        "F_MC": mc,
        "MC_standard_error": se,
        "MC_exact_difference": abs(mc - f_exact),
        "CPTP": cptp,
    }


def run_tests() -> int:
    checks: list[tuple[str, bool, float]] = []

    def add(name: str, error: float, tol: float = TEST_TOL) -> None:
        checks.append((name, error < tol, error))

    ideal = channel_from_kraus(ippt_kraus(0.0, 1.0))
    ji = choi_state(ideal)
    add("Canal identité : fidélité moyenne = 1", abs(average_fidelity_from_choi(ji) - 1.0))
    add("Canal identité : CPTP", 0.0 if validate_cptp(ideal)["pass"] else 1.0)

    for delta in (0.0, math.pi / 4, math.pi / 2, math.pi):
        for eta in (1.0, 0.7, 0.2, 0.0):
            ch = channel_from_kraus(ippt_kraus(delta, eta))
            report = validate_cptp(ch)
            add(f"CPTP delta={delta:.3f}, eta={eta:.1f}",
                0.0 if report["pass"] else max(
                    report["hermiticity_error"], report["cp_violation"], report["tp_error"]
                ))

    for delta in (0.1, 0.8, 1.5):
        eta = 0.85
        ch = channel_from_kraus(ippt_kraus(delta, eta))
        f = average_fidelity_from_choi(choi_state(ch))
        expected = 2.0 / 3.0 + eta * math.cos(delta) / 3.0
        add(f"Formule analytique delta={delta}", abs(f - expected))

    one = simulate(0.1, 0.0, 0.9, 1, 42)
    add("samples=1 : erreur standard finie",
        0.0 if math.isfinite(one["MC_standard_error"]) else 1.0)

    try:
        uz(float("nan"))
        err = 1.0
    except ValueError:
        err = 0.0
    add("Rejet de NaN", err)

    print("\nIPPT-01 — TESTS")
    for name, ok, error in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name:<48} {error:.3e}")
    passed = sum(ok for _, ok, _ in checks)
    print(f"\nBILAN : {passed}/{len(checks)} PASS")
    return 0 if passed == len(checks) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="IPPT-01 — canal de phase CPTP")
    parser.add_argument("--phase-error-deg", type=float, default=30.0)
    parser.add_argument("--prepared-phase-deg", type=float, default=None)
    parser.add_argument("--coherence", type=float, default=0.95)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args(argv)

    if args.test:
        return run_tests()
    if not 0.0 <= args.coherence <= 1.0 or not math.isfinite(args.coherence):
        parser.error("--coherence doit appartenir à [0,1].")
    if args.samples < 1:
        parser.error("--samples doit être >= 1.")
    phase_error = math.radians(finite_scalar(args.phase_error_deg, "phase-error-deg"))
    phase_prepared = (
        phase_error if args.prepared_phase_deg is None
        else math.radians(finite_scalar(args.prepared_phase_deg, "prepared-phase-deg"))
    )

    a = simulate(phase_error, 0.0, args.coherence, args.samples, args.seed)
    b = simulate(phase_error, phase_prepared, args.coherence, args.samples, args.seed)

    print("PANTHEON QUANTIQUE — IPPT-01 v0.3.0")
    for label, result in (("A — sans compensation", a), ("B — compensation préparée", b)):
        print(f"\n{label}")
        print(f"  Phase résiduelle : {result['delta_deg']:.6f} deg")
        print(f"  Fidélité exacte  : {result['F_exact']:.9f}")
        print(f"  Fidélité Monte Carlo : {result['F_MC']:.9f} ± {result['MC_standard_error']:.3e}")
        print(f"  CPTP : {'PASS' if result['CPTP']['pass'] else 'FAIL'}")
    print(f"\nGain exact de fidélité : {b['F_exact'] - a['F_exact']:+.9f}")
    print("Portée : compensation de phase sur un canal de qubit, pas téléportation complète.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
