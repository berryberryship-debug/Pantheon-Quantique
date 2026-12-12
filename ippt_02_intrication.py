#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PANTHEON QUANTIQUE — IPPT-02
Téléportation d'un qubit avec ressource EPR préparée avant la mesure.

Expérience :
  A  : qubit source inconnu.
  A'B: paire de Bell préparée avant le protocole.
  Une erreur de phase et un déphasage peuvent affecter le qubit B
  de la paire partagée. Une compensation locale en B est ensuite testée.

Comparaisons :
  E0 : ressource EPR idéale.
  E1 : ressource bruitée, sans compensation de phase.
  E2 : même ressource bruitée, avec compensation de phase connue.

Ce modèle simule le protocole standard de téléportation. La paire EPR
est une ressource standard du protocole, pas une preuve d'un effet
supplémentaire d'« immersion relationnelle ».
Dépendance : NumPy.
"""

from __future__ import annotations

import argparse
import math
import sys
from typing import Callable

import numpy as np

C = np.complex128
I2 = np.eye(2, dtype=C)
X = np.array([[0, 1], [1, 0]], dtype=C)
Y = np.array([[0, -1j], [1j, 0]], dtype=C)
Z = np.array([[1, 0], [0, -1]], dtype=C)
PHI = np.eye(2, dtype=C).reshape(4) / np.sqrt(2.0)

# Les quatre opérateurs associés aux états de Bell (I ⊗ P)|Phi+>.
PAULI_CORRECTIONS = (I2, Z, X, X @ Z)

PSD_TOL = 1e-10
TRACE_TOL = 1e-10
HERMITICITY_TOL = 1e-10
TEST_TOL = 2e-9


def finite(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} doit être fini.")
    return value


def uz(angle: float) -> np.ndarray:
    angle = finite(angle, "angle")
    return np.diag([np.exp(-0.5j * angle), np.exp(0.5j * angle)]).astype(C)


def validate_density(rho: np.ndarray, dim: int) -> np.ndarray:
    rho = np.asarray(rho, dtype=C)
    if rho.shape != (dim, dim):
        raise ValueError(f"Forme attendue {(dim, dim)}, reçu {rho.shape}.")
    if not np.all(np.isfinite(rho)):
        raise ValueError("NaN ou infini dans la matrice densité.")
    herm = float(np.linalg.norm(rho - rho.conj().T))
    tr = float(abs(np.trace(rho) - 1.0))
    eigmin = float(np.linalg.eigvalsh((rho + rho.conj().T) / 2).min())
    if herm > HERMITICITY_TOL or tr > TRACE_TOL or eigmin < -PSD_TOL:
        raise ValueError(
            f"État invalide : herm={herm:.2e}, trace={tr:.2e}, lambda_min={eigmin:.2e}"
        )
    return (rho + rho.conj().T) / 2


def pure_state_density(vector: np.ndarray) -> np.ndarray:
    v = np.asarray(vector, dtype=C).reshape(-1)
    if v.shape != (2,) or not np.all(np.isfinite(v)):
        raise ValueError("Le vecteur d'état doit avoir deux amplitudes finies.")
    norm = float(np.vdot(v, v).real)
    if norm <= 0.0:
        raise ValueError("Vecteur nul.")
    v = v / math.sqrt(norm)
    return np.outer(v, v.conj())


def random_pure_state(rng: np.random.Generator) -> np.ndarray:
    z = float(rng.uniform(-1.0, 1.0))
    phi = float(rng.uniform(0.0, 2.0 * math.pi))
    return np.array(
        [math.sqrt((1.0 + z) / 2.0), np.exp(1j * phi) * math.sqrt((1.0 - z) / 2.0)],
        dtype=C,
    )


def bell_density() -> np.ndarray:
    return np.outer(PHI, PHI.conj())


def resource_after_noise(
    phase_error: float,
    coherence: float,
    phase_prepared: float = 0.0,
) -> np.ndarray:
    """
    Prépare |Phi+>_{A'B}, applique le bruit sur B, puis la compensation
    locale U_z(-phase_prepared) sur B.
    """
    phase_error = finite(phase_error, "phase_error")
    phase_prepared = finite(phase_prepared, "phase_prepared")
    coherence = finite(coherence, "coherence")
    if not 0.0 <= coherence <= 1.0:
        raise ValueError("coherence doit appartenir à [0,1].")

    p = (1.0 - coherence) / 2.0
    noise_kraus = (
        math.sqrt(1.0 - p) * uz(phase_error),
        math.sqrt(p) * (uz(phase_error) @ Z),
    )
    compensation = uz(-phase_prepared)
    local_ops = tuple(compensation @ k for k in noise_kraus)

    rho = bell_density()
    out = np.zeros((4, 4), dtype=C)
    for k in local_ops:
        full = np.kron(I2, k)
        out += full @ rho @ full.conj().T
    return validate_density(out, 4)


def bell_vectors() -> tuple[np.ndarray, ...]:
    # |Bell_P> = (I ⊗ P)|Phi+>, ordre des qubits A,A'.
    return tuple(np.kron(I2, p) @ PHI for p in PAULI_CORRECTIONS)


def teleport_channel(resource: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """
    Canal induit par mesure de Bell sur A,A' et correction de Pauli sur B.
    L'entrée est une matrice 2x2, la sortie une matrice 2x2.
    """
    resource = validate_density(resource, 4)
    bells = bell_vectors()

    # Chaque contraction (bra Bell ⊗ I_B) transforme l'espace A,A',B
    # de dimension 8 en l'espace B de dimension 2.
    contractions = [
        np.kron(bra.conj().reshape(1, 4), I2)
        for bra in bells
    ]

    def channel(rho_a: np.ndarray) -> np.ndarray:
        rho_a = np.asarray(rho_a, dtype=C)
        if rho_a.shape != (2, 2):
            raise ValueError("L'état source doit être une matrice 2x2.")
        total = np.zeros((2, 2), dtype=C)
        global_state = np.kron(rho_a, resource)

        for contraction, correction in zip(contractions, PAULI_CORRECTIONS):
            conditional = contraction @ global_state @ contraction.conj().T
            total += correction @ conditional @ correction.conj().T

        return total

    return channel


def choi_state(channel: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Choi normalisé J=(Lambda tensor id)(Phi+), ordre (sortie, référence)."""
    j = np.zeros((4, 4), dtype=C)
    for i in range(2):
        for k in range(2):
            e = np.zeros((2, 2), dtype=C)
            e[i, k] = 1.0
            j += np.kron(channel(e), e)
    return j / 2.0


def cptp_report(channel: Callable[[np.ndarray], np.ndarray]) -> dict:
    j = choi_state(channel)
    herm = float(np.linalg.norm(j - j.conj().T))
    eigmin = float(np.linalg.eigvalsh((j + j.conj().T) / 2).min())
    ptr = np.einsum("aiaj->ij", j.reshape(2, 2, 2, 2))
    tp = float(np.linalg.norm(ptr - I2 / 2.0))
    cp_violation = max(0.0, -eigmin)
    ok = herm <= HERMITICITY_TOL and cp_violation <= PSD_TOL and tp <= TRACE_TOL
    return {
        "pass": ok,
        "choi_hermiticity_error": herm,
        "choi_min_eigenvalue": eigmin,
        "cp_violation": cp_violation,
        "tp_error": tp,
    }


def entanglement_fidelity(j: np.ndarray) -> float:
    return float(np.real(PHI.conj() @ j @ PHI))


def average_fidelity(j: np.ndarray) -> float:
    return (2.0 * entanglement_fidelity(j) + 1.0) / 3.0


def evaluate_resource(resource: np.ndarray, samples: int, seed: int) -> dict:
    channel = teleport_channel(resource)
    j = choi_state(channel)
    exact = average_fidelity(j)
    report = cptp_report(channel)

    rng = np.random.default_rng(seed)
    values = []
    for _ in range(samples):
        psi = random_pure_state(rng)
        rho = pure_state_density(psi)
        out = channel(rho)
        values.append(float(np.real(np.trace(rho @ out))))

    mc = float(np.mean(values))
    stderr = float(np.std(values, ddof=1) / math.sqrt(samples)) if samples > 1 else 0.0
    return {
        "F_e": entanglement_fidelity(j),
        "F_average_exact": exact,
        "F_average_MC": mc,
        "MC_standard_error": stderr,
        "CPTP": report,
    }


def run_tests() -> int:
    checks: list[tuple[str, bool, float]] = []

    def add(name: str, error: float, tol: float = TEST_TOL) -> None:
        checks.append((name, error <= tol, error))

    ideal_resource = bell_density()
    ideal_channel = teleport_channel(ideal_resource)
    ideal_report = cptp_report(ideal_channel)
    ideal_choi = choi_state(ideal_channel)
    add("Ressource EPR idéale : fidélité moyenne = 1",
        abs(average_fidelity(ideal_choi) - 1.0))
    add("Téléportation idéale : canal CPTP",
        0.0 if ideal_report["pass"] else 1.0)

    # Vérifie que le canal idéal restitue plusieurs états tests.
    test_states = (
        np.array([1.0, 0.0], dtype=C),
        np.array([0.0, 1.0], dtype=C),
        np.array([1.0, 1.0j], dtype=C) / math.sqrt(2.0),
        np.array([1.0, 1.0], dtype=C) / math.sqrt(2.0),
    )
    for index, psi in enumerate(test_states):
        rho = pure_state_density(psi)
        out = ideal_channel(rho)
        add(f"Canal idéal : restitution état {index + 1}",
            float(np.linalg.norm(out - rho)))

    for eta in (1.0, 0.8, 0.3, 0.0):
        for phi in (0.0, math.pi / 5, math.pi / 2):
            resource = resource_after_noise(phi, eta, phase_prepared=phi)
            channel = teleport_channel(resource)
            report = cptp_report(channel)
            add(f"CPTP ressource compensée eta={eta}, phi={phi:.3f}",
                0.0 if report["pass"] else max(
                    report["choi_hermiticity_error"],
                    report["cp_violation"],
                    report["tp_error"],
                ))

    # Compensation exacte d'une phase unitaire : équivalence à la ressource
    # déphasée sans rotation résiduelle.
    eta = 0.73
    phi = 0.61
    compensated = resource_after_noise(phi, eta, phase_prepared=phi)
    dephased_only = resource_after_noise(0.0, eta, phase_prepared=0.0)
    add("Compensation exacte retire la rotation unitaire",
        float(np.linalg.norm(compensated - dephased_only)))

    print("\nIPPT-02 — TESTS")
    for name, ok, error in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name:<58} {error:.3e}")
    passed = sum(ok for _, ok, _ in checks)
    print(f"\nBILAN : {passed}/{len(checks)} PASS")
    return 0 if passed == len(checks) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="IPPT-02 — téléportation avec ressource EPR préparée")
    parser.add_argument("--phase-error-deg", type=float, default=30.0)
    parser.add_argument("--prepared-phase-deg", type=float, default=0.0)
    parser.add_argument("--coherence", type=float, default=0.95)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args(argv)

    if args.test:
        return run_tests()
    if args.samples < 1:
        parser.error("--samples doit être >= 1.")
    if not math.isfinite(args.coherence) or not 0.0 <= args.coherence <= 1.0:
        parser.error("--coherence doit appartenir à [0,1].")

    phase = math.radians(finite(args.phase_error_deg, "phase-error-deg"))
    prepared = math.radians(finite(args.prepared_phase_deg, "prepared-phase-deg"))

    resource_ideal = bell_density()
    resource_no_comp = resource_after_noise(phase, args.coherence, 0.0)
    resource_comp = resource_after_noise(phase, args.coherence, prepared)

    results = (
        ("E0 — Paire EPR idéale", evaluate_resource(resource_ideal, args.samples, args.seed)),
        ("E1 — Ressource bruitée, sans compensation", evaluate_resource(resource_no_comp, args.samples, args.seed)),
        ("E2 — Ressource bruitée, phase compensée", evaluate_resource(resource_comp, args.samples, args.seed)),
    )

    print("PANTHEON QUANTIQUE — IPPT-02 v0.1.0")
    print("A : source | A'-B : paire EPR préparée avant la mesure de Bell")
    for label, result in results:
        print(f"\n{label}")
        print(f"  Fidélité moyenne exacte : {result['F_average_exact']:.9f}")
        print(f"  Fidélité Monte Carlo    : {result['F_average_MC']:.9f} ± {result['MC_standard_error']:.3e}")
        print(f"  Fidélité d'intrication  : {result['F_e']:.9f}")
        print(f"  Canal CPTP              : {'PASS' if result['CPTP']['pass'] else 'FAIL'}")

    f0 = results[0][1]["F_average_exact"]
    f1 = results[1][1]["F_average_exact"]
    f2 = results[2][1]["F_average_exact"]
    print("\nCOMPARAISON")
    print(f"  Perte due au bruit (E0-E1)       : {f0 - f1:+.9f}")
    print(f"  Gain de compensation (E2-E1)     : {f2 - f1:+.9f}")
    print(f"  Écart à la référence idéale (E0-E2): {f0 - f2:+.9f}")
    print("\nLimite : la paire EPR est la ressource standard de téléportation.")
    print("Ce calcul ne démontre pas un avantage supplémentaire d'immersion relationnelle.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
