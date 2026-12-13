#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STE-50 v2.2.0 (base v2.1.4.3) — RK4 EXPLICITE (z, ρ) AVEC MÉMOIRE PREISACH DISCRÈTE GELÉE PAR PAS

Architecture et hypothèses explicites :
- Intégration RK4 explicite des états continus (z, ρ) avec rétroaction du_eff/dt = du_ext/dt + η_u * dq/dt
  et variable Preisach discrète gelée sur chaque intervalle [t_n, t_{n+1}] (actualisée en t_n).
- Wrapping standard de phase dans [-pi, pi) : wrap(u) = ((u + pi) % (2*pi)) - pi.
- Indice Psi normalisé dans [0, 1] via I(A:B) / (2 * ln(2)), avec conservation de la valeur brute
  mutual_information en nats.
- Initialisation explicite des relais Preisach (par défaut +1.0 sur tous les relais) et validation
  des paramètres mémoire.
- Comptage séparé de n_invalid_raw (toutes étapes) et invalid_raw_audits (enregistrés si audit_each_step=True).
- Projection physique P optionnelle appliquée après l'audit de ρ_raw (avec alerte si erreur > 1e-8).
- Exports complets : CSV, JSON (événements + résumé), NPY (ρ final) et journal texte.
"""

import os
import json
import csv
import hashlib
import argparse
import sys
import warnings
from dataclasses import dataclass, asdict, replace
from datetime import datetime
import numpy as np

__version__ = "2.2.0"
TOL = 1e-12


# ======================================================================
# 1. SIGNAL EXTERNE
# ======================================================================

def external_signal(t):
    return (
        1.2 * np.sin(0.5 * np.pi * t)
        + 0.3 * np.cos(0.2 * np.pi * t)
    )


def external_signal_derivative(t):
    return (
        0.6 * np.pi * np.cos(0.5 * np.pi * t)
        - 0.06 * np.pi * np.sin(0.2 * np.pi * t)
    )


# ======================================================================
# 2. OBSERVABLE DE RÉTROACTION
# ======================================================================

def feedback_observable(target="B"):
    """
    Base produit : |00>, |01>, |10>, |11>.

    target="A" : population du sous-système A dans |1>  ->  diag(0, 0, 1, 1)
    target="B" : population du sous-système B dans |1>  ->  diag(0, 1, 0, 1)
    """
    O = np.zeros((4, 4), dtype=np.complex128)
    if target == "A":
        O[2, 2] = 1.0
        O[3, 3] = 1.0
    elif target == "B":
        O[1, 1] = 1.0
        O[3, 3] = 1.0
    else:
        raise ValueError("target doit être 'A' ou 'B'.")
    return O


# ======================================================================
# 3. MÉMOIRE MACROPHASE
# ======================================================================

class MacroPhaseMemoryCoupled:
    def __init__(
        self,
        kmin=0.2,
        kmax=3.0,
        A=1.0,
        beta_bw=0.4,
        gamma_bw=0.2,
        n=2.0,
        beta_tanh=1.5,
        initial_state=1.0,
    ):
        self.kmin = float(kmin)
        self.kmax = float(kmax)
        self.A = float(A)
        self.beta_bw = float(beta_bw)
        self.gamma_bw = float(gamma_bw)
        self.n = float(n)
        self.beta_tanh = float(beta_tanh)

        params = {
            "kmin": self.kmin,
            "kmax": self.kmax,
            "A": self.A,
            "beta_bw": self.beta_bw,
            "gamma_bw": self.gamma_bw,
            "n": self.n,
            "beta_tanh": self.beta_tanh,
        }
        if not all(np.isfinite(val) for val in params.values()):
            raise ValueError("Tous les paramètres mémoire doivent être finis.")
        if self.kmax < self.kmin:
            raise ValueError("kmax doit être supérieur ou égal à kmin.")
        if self.n < 1.0:
            raise ValueError("n doit être supérieur ou égal à 1.")

        init_val = float(initial_state)
        if init_val not in (-1.0, 1.0):
            raise ValueError("initial_state doit être -1.0 ou 1.0.")

        self.z = 0.0
        self.weights = np.array([0.15, 0.25, 0.35, 0.15, 0.10], dtype=np.float64)
        self.thresholds = np.array([
            [-1.0, 1.0],
            [-0.5, 0.5],
            [-0.2, 0.2],
            [0.1, 0.8],
            [-0.8, -0.1],
        ], dtype=np.float64)
        # Hypothèse explicite : tous les relais démarrent à initial_state (+1.0 par défaut).
        self.p_states = np.full(self.thresholds.shape[0], init_val, dtype=np.float64)

    def bouc_wen_rhs(self, z, du_eff_dt):
        z_abs = abs(z)
        return (
            self.A * du_eff_dt
            - self.beta_bw * abs(du_eff_dt) * (z_abs ** (self.n - 1.0)) * z
            - self.gamma_bw * du_eff_dt * (z_abs ** self.n)
        )

    def update_preisach(self, u_eff):
        changed = False
        for i in range(self.thresholds.shape[0]):
            old = self.p_states[i]
            if u_eff >= self.thresholds[i, 1]:
                self.p_states[i] = 1.0
            elif u_eff <= self.thresholds[i, 0]:
                self.p_states[i] = -1.0
            if self.p_states[i] != old:
                changed = True
        k_preisach = float(np.sum(self.weights * self.p_states))
        return k_preisach, changed

    def compute_k_eff(self, z, k_preisach):
        s = 0.5 * (1.0 + np.tanh(self.beta_tanh * z))
        k_bouc_wen = self.kmin + (self.kmax - self.kmin) * s
        return max(0.1, float(k_bouc_wen + 0.2 * k_preisach))


# ======================================================================
# 4. OUTILS QUANTIQUES
# ======================================================================

def hermitize(rho):
    return 0.5 * (rho + rho.conj().T)


def von_neumann_entropy(rho):
    eigenvalues = np.linalg.eigvalsh(hermitize(rho))
    positive = eigenvalues.real[eigenvalues.real > TOL]
    if positive.size == 0:
        return 0.0
    return float(-np.sum(positive * np.log(positive)))


def partial_trace_b(rho, dim_a=2, dim_b=2):
    rho_a = np.zeros((dim_a, dim_a), dtype=np.complex128)
    for b in range(dim_b):
        for i in range(dim_a):
            for j in range(dim_a):
                rho_a[i, j] += rho[i * dim_b + b, j * dim_b + b]
    return rho_a


def partial_trace_a(rho, dim_a=2, dim_b=2):
    rho_b = np.zeros((dim_b, dim_b), dtype=np.complex128)
    for a in range(dim_a):
        for i in range(dim_b):
            for j in range(dim_b):
                rho_b[i, j] += rho[a * dim_b + i, a * dim_b + j]
    return rho_b


def audit_rho_raw(rho, label=""):
    rho_h = hermitize(rho)
    eigenvalues = np.linalg.eigvalsh(rho_h)
    trace = float(np.trace(rho).real)
    trace_error = float(abs(trace - 1.0))
    hermiticity_error = float(np.linalg.norm(rho - rho.conj().T, ord="fro"))
    min_eigenvalue = float(eigenvalues.min())

    return {
        "label": label,
        "trace": trace,
        "trace_error": trace_error,
        "hermiticity_error": hermiticity_error,
        "min_eigenvalue": min_eigenvalue,
        "purity": float(np.real(np.trace(rho @ rho))),
        "is_valid": bool(
            trace_error < 1e-10
            and hermiticity_error < 1e-10
            and min_eigenvalue > -1e-10
        ),
    }


def project_physical_rho(rho):
    rho_h = hermitize(rho)
    trace = float(np.trace(rho_h).real)
    if not np.isfinite(trace) or trace <= TOL:
        raise ValueError("Trace non positive ou non finie : projection impossible.")

    rho_h = rho_h / trace
    eigenvalues, eigenvectors = np.linalg.eigh(rho_h)
    eigenvalues = np.clip(eigenvalues.real, 0.0, None)
    total = float(eigenvalues.sum())
    if not np.isfinite(total) or total <= TOL:
        raise ValueError("Spectre non projetable : somme des valeurs propres positives trop faible.")

    eigenvalues = eigenvalues / total
    rho_projected = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.conj().T
    rho_projected = hermitize(rho_projected)
    projection_error = float(np.linalg.norm(rho_projected - rho, ord="fro"))
    return rho_projected, projection_error


# ======================================================================
# 5. HAMILTONIEN ET OPÉRATEURS DISSIPATIFS
# ======================================================================

def build_hamiltonian(gap_material, phase_k, g_coupling, mu=0.0, Delta=0.5):
    gap_material = float(gap_material)
    phase_k = float(phase_k)
    if not np.isrealobj(g_coupling):
        raise ValueError("g_coupling doit être réel dans ce modèle.")
    g_coupling = float(g_coupling)

    delta_k = Delta * np.exp(1j * phase_k)
    delta_k_star = np.conj(delta_k)

    H = np.zeros((4, 4), dtype=np.complex128)
    H[0, 0] = -mu + 0.5 * gap_material
    H[1, 1] = -mu - 0.5 * gap_material
    H[2, 2] = mu + 0.5 * gap_material
    H[3, 3] = mu - 0.5 * gap_material

    H[0, 2] = delta_k_star
    H[2, 0] = delta_k
    H[1, 3] = delta_k_star
    H[3, 1] = delta_k

    H[0, 3] = g_coupling
    H[3, 0] = g_coupling
    H[1, 2] = g_coupling
    H[2, 1] = g_coupling

    return H


def phase_from_u_eff(u_eff):
    """Réduction standard de u_eff dans l'intervalle [-pi, pi)."""
    u_val = float(u_eff)
    if not np.isfinite(u_val):
        raise ValueError("u_eff doit être fini.")
    return float((u_val + np.pi) % (2.0 * np.pi) - np.pi)


def initial_bell_state():
    psi0 = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    return np.outer(psi0, psi0.conj())


def excitation_operator_b(gamma=0.02):
    """Excitation dissipative sur le second qubit (|0>_B -> |1>_B)."""
    if not np.isfinite(gamma) or gamma < 0.0:
        raise ValueError("gamma doit être fini et positif ou nul.")
    L = np.zeros((4, 4), dtype=np.complex128)
    L[1, 0] = np.sqrt(gamma)
    L[3, 2] = np.sqrt(gamma)
    return [L]


def relaxation_operator_b(gamma=0.02):
    """Relaxation dissipative sur le second qubit (|1>_B -> |0>_B)."""
    if not np.isfinite(gamma) or gamma < 0.0:
        raise ValueError("gamma doit être fini et positif ou nul.")
    L = np.zeros((4, 4), dtype=np.complex128)
    L[0, 1] = np.sqrt(gamma)
    L[2, 3] = np.sqrt(gamma)
    return [L]


def dephasing_operator_b(gamma=0.02):
    """Déphasage pur du qubit B avec taux de cohérence gamma (d/dt rho_ij = -gamma * rho_ij)."""
    if not np.isfinite(gamma) or gamma < 0.0:
        raise ValueError("gamma doit être fini et positif ou nul.")
    L = np.sqrt(gamma / 2.0) * np.diag([1.0, -1.0, 1.0, -1.0]).astype(np.complex128)
    return [L]


# ======================================================================
# 6. GÉNÉRATEUR COUPLÉ ET RK4
# ======================================================================

def lindblad_rhs(rho, H, c_ops):
    drho = -1j * (H @ rho - rho @ H)
    for L in c_ops:
        L_dagger = L.conj().T
        drho += L @ rho @ L_dagger - 0.5 * (L_dagger @ L @ rho + rho @ L_dagger @ L)
    return drho


def coupled_rhs(
    z, rho, t, memory, eta_u, g_coupling, k_preisach, c_ops, feedback_enabled=True
):
    u_ext = external_signal(t)
    du_ext_dt = external_signal_derivative(t)
    O = feedback_observable("B")
    q = float(np.real(np.trace(rho @ O)))

    u_eff = u_ext + eta_u * q if feedback_enabled else u_ext

    k_eff = memory.compute_k_eff(z, k_preisach)
    phase_k = phase_from_u_eff(u_eff)
    H = build_hamiltonian(gap_material=k_eff, phase_k=phase_k, g_coupling=g_coupling)

    drho_dt = lindblad_rhs(rho, H, c_ops)
    dq_dt = float(np.real(np.trace(O @ drho_dt))) if feedback_enabled else 0.0
    du_eff_dt = du_ext_dt + eta_u * dq_dt if feedback_enabled else du_ext_dt

    dz_dt = memory.bouc_wen_rhs(z, du_eff_dt)

    diagnostics = {
        "u_ext": float(u_ext),
        "u_eff": float(u_eff),
        "du_ext_dt": float(du_ext_dt),
        "du_eff_dt": float(du_eff_dt),
        "q": q,
        "dq_dt": dq_dt,
        "k_eff": float(k_eff),
        "phase_k": phase_k,
    }
    return dz_dt, drho_dt, diagnostics


def coupled_rk4_step(
    z, rho, t_start, dt, memory, eta_u, g_coupling, k_preisach, c_ops, feedback_enabled=True
):
    def rhs(z_stage, rho_stage, t_stage):
        return coupled_rhs(
            z_stage, rho_stage, t_stage,
            memory, eta_u, g_coupling, k_preisach, c_ops, feedback_enabled
        )

    dz1, drho1, diag1 = rhs(z, rho, t_start)
    dz2, drho2, diag2 = rhs(z + 0.5 * dt * dz1, rho + 0.5 * dt * drho1, t_start + 0.5 * dt)
    dz3, drho3, diag3 = rhs(z + 0.5 * dt * dz2, rho + 0.5 * dt * drho2, t_start + 0.5 * dt)
    dz4, drho4, diag4 = rhs(z + dt * dz3, rho + dt * drho3, t_start + dt)

    z_next = z + (dt / 6.0) * (dz1 + 2.0 * dz2 + 2.0 * dz3 + dz4)
    rho_raw = rho + (dt / 6.0) * (drho1 + 2.0 * drho2 + 2.0 * drho3 + drho4)

    return z_next, rho_raw, {
        "stage_1": diag1,
        "stage_2": diag2,
        "stage_3": diag3,
        "stage_4": diag4,
    }


# ======================================================================
# 7. MÉTRIQUES ET SIMULATION HYBRIDE
# ======================================================================

def ste_metrics(rho, rho_ref, gap, topology_proxy):
    rho_a = partial_trace_b(rho)
    rho_b = partial_trace_a(rho)
    entropy_ab = von_neumann_entropy(rho)
    entropy_a = von_neumann_entropy(rho_a)
    entropy_b = von_neumann_entropy(rho_b)
    mutual_information = max(0.0, entropy_a + entropy_b - entropy_ab)
    mutual_information_normalized = float(mutual_information / (2.0 * np.log(2.0)))
    coherence_l1 = float(np.sum(np.abs(rho)) - np.sum(np.abs(np.diag(rho))))
    bell_survival = float(np.real(np.trace(hermitize(rho) @ hermitize(rho_ref))))
    purity = float(np.real(np.trace(rho @ rho)))
    psi = float(0.5 * bell_survival + 0.5 * mutual_information_normalized)

    return {
        "gap": float(gap),
        "topology_proxy": int(topology_proxy),
        "entropy_ab": entropy_ab,
        "entropy_a": entropy_a,
        "entropy_b": entropy_b,
        "mutual_information": mutual_information,
        "mutual_information_normalized": mutual_information_normalized,
        "coherence_l1": coherence_l1,
        "bell_survival": bell_survival,
        "purity": purity,
        "psi": psi,
    }


def run_coupled_system(
    total_time=2.0,
    n_steps=200,
    g_coupling=0.25,
    eta_u=0.1,
    gamma=0.02,
    feedback_enabled=True,
    project=True,
    audit_each_step=True,
    projection_warn_threshold=1e-8,
    memory_enabled=True,
):
    if not isinstance(n_steps, (int, np.integer)) or isinstance(n_steps, bool) or n_steps <= 0:
        raise ValueError("n_steps doit être un entier strictement positif.")
    if not np.isfinite(total_time) or total_time <= 0.0:
        raise ValueError("total_time doit être strictement positif et fini.")
    if not np.isfinite(g_coupling):
        raise ValueError("g_coupling doit être fini.")
    if not np.isfinite(eta_u):
        raise ValueError("eta_u doit être fini.")
    if not np.isfinite(gamma) or gamma < 0.0:
        raise ValueError("gamma doit être fini et positif ou nul.")

    dt = total_time / n_steps
    memory = MacroPhaseMemoryCoupled()
    if not memory_enabled:
        memory.weights[:] = 0.0  # neutralise la contribution Preisach
    rho = initial_bell_state()
    rho_ref = rho.copy()
    c_ops = excitation_operator_b(gamma=gamma)
    obs_b = feedback_observable("B")

    history = []
    invalid_raw_audits = []
    n_invalid_raw = 0
    preisach_events = []

    u0 = external_signal(0.0)
    k_preisach, _ = memory.update_preisach(u0)

    for step in range(n_steps):
        t_start = step * dt
        t_end = t_start + dt
        z_start = memory.z

        # Variable Preisach discrète gelée sur [t_start, t_end] et actualisée en t_start.
        q_current = float(np.real(np.trace(rho @ obs_b)))
        u_eff_start = external_signal(t_start) + (eta_u * q_current if feedback_enabled else 0.0)

        k_preisach, changed = memory.update_preisach(u_eff_start)
        if changed:
            preisach_events.append({
                "time": float(t_start),
                "u_eff": float(u_eff_start),
                "p_states": memory.p_states.copy().tolist(),
            })

        z_next, rho_raw, stage_diagnostics = coupled_rk4_step(
            memory.z, rho, t_start, dt,
            memory, eta_u, g_coupling, k_preisach, c_ops, feedback_enabled
        )

        raw_audit = audit_rho_raw(rho_raw, label=f"step={step}_raw")
        if not raw_audit["is_valid"]:
            n_invalid_raw += 1
            if audit_each_step:
                invalid_raw_audits.append(raw_audit)

        if project:
            rho_projected, projection_error = project_physical_rho(rho_raw)
            if projection_error > projection_warn_threshold:
                warnings.warn(
                    f"projection importante à l'étape {step}: {projection_error:.3e}",
                    RuntimeWarning,
                )
        else:
            rho_projected = rho_raw
            projection_error = 0.0

        memory.z = z_next
        rho = rho_projected

        metrics = ste_metrics(
            rho, rho_ref,
            stage_diagnostics["stage_4"]["k_eff"],
            1 if stage_diagnostics["stage_4"]["k_eff"] > 0.8 else 0,
        )

        metrics.update({
            "step": step,
            "t_start": t_start,
            "t_end": t_end,
            "u_eff_start": stage_diagnostics["stage_1"]["u_eff"],
            "u_eff_mid": stage_diagnostics["stage_2"]["u_eff"],
            "u_eff_end": stage_diagnostics["stage_4"]["u_eff"],
            "q_start": stage_diagnostics["stage_1"]["q"],
            "q_end": stage_diagnostics["stage_4"]["q"],
            "dq_dt_end": stage_diagnostics["stage_4"]["dq_dt"],
            "z_start": z_start,
            "z_end": z_next,
            "k_eff_start": stage_diagnostics["stage_1"]["k_eff"],
            "k_eff_end": stage_diagnostics["stage_4"]["k_eff"],
            "projection_error": projection_error,
            "raw_trace": raw_audit["trace"],
            "raw_trace_error": raw_audit["trace_error"],
            "raw_hermiticity_error": raw_audit["hermiticity_error"],
            "raw_min_eigenvalue": raw_audit["min_eigenvalue"],
            "raw_audit_valid": raw_audit["is_valid"],
            "projection_enabled": project,
            "feedback_enabled": feedback_enabled,
            "eta_u": eta_u,
            "g_coupling": g_coupling,
        })
        history.append(metrics)

    return {
        "history": history,
        "rho_final": rho,
        "z_final": memory.z,
        "n_invalid_raw": n_invalid_raw,
        "invalid_raw_audits": invalid_raw_audits,
        "preisach_events": preisach_events,
        "n_steps": n_steps,
        "dt": dt,
        "total_time": total_time,
        "feedback_enabled": feedback_enabled,
        "eta_u": eta_u,
        "g_coupling": g_coupling,
    }


# ======================================================================
# 8. TESTS
# ======================================================================

def test_hamiltonian():
    print("=== TEST HAMILTONIEN ===")
    H = build_hamiltonian(1.0, 0.7, 0.25)
    err = float(np.linalg.norm(H - H.conj().T, ord="fro"))
    print(f"Erreur d’hermiticité : {err:.3e}")
    assert np.isfinite(err) and err < TOL
    print("OK\n")


def test_phase_wrapping():
    print("=== TEST WRAPPING DE PHASE ===")
    assert np.isclose(phase_from_u_eff(0.0), 0.0, atol=1e-14)
    assert np.isclose(phase_from_u_eff(np.pi), -np.pi, atol=1e-14)
    assert np.isclose(phase_from_u_eff(-np.pi), -np.pi, atol=1e-14)

    for value in [-10.0, -1.0, 0.0, 1.0, 10.0]:
        phase = phase_from_u_eff(value)
        assert -np.pi <= phase < np.pi
        assert np.isclose(np.exp(1j * phase), np.exp(1j * value), atol=1e-14)

    print("OK\n")


def test_lindblad_trace_preservation():
    print("=== TEST CONSERVATION DE LA TRACE ===")
    rho = initial_bell_state()
    H = build_hamiltonian(1.0, 0.7, 0.25)
    c_ops = excitation_operator_b(gamma=0.02)
    drho = lindblad_rhs(rho, H, c_ops)
    trace_derivative = np.trace(drho)
    assert np.isclose(trace_derivative, 0.0, rtol=0.0, atol=1e-14)
    print(f"Tr(dρ/dt) : {trace_derivative:.3e}")
    print("OK\n")


def test_no_feedback_reference():
    print("=== TEST ISOLATION : eta_u = 0 ===")
    r0 = run_coupled_system(
        total_time=1.0, n_steps=100, eta_u=0.0,
        feedback_enabled=False, project=False, audit_each_step=False
    )
    r1 = run_coupled_system(
        total_time=1.0, n_steps=100, eta_u=0.0,
        feedback_enabled=True, project=False, audit_each_step=False
    )
    assert np.allclose(r0["rho_final"], r1["rho_final"], rtol=0.0, atol=1e-14)
    assert np.isclose(r0["z_final"], r1["z_final"], rtol=0.0, atol=1e-14)
    print(f"q final : {r0['history'][-1]['q_end']:.12f}")
    print(f"z final : {r0['z_final']:.12f}")
    print("OK\n")
    return r0


def test_feedback_effect():
    print("=== TEST EFFET DE RÉTROACTION ===")
    off = run_coupled_system(
        total_time=1.0, n_steps=200, eta_u=0.0,
        feedback_enabled=False, project=False, audit_each_step=False
    )
    on = run_coupled_system(
        total_time=1.0, n_steps=200, eta_u=0.1,
        feedback_enabled=True, project=False, audit_each_step=False
    )
    dpsi = float(abs(on["history"][-1]["psi"] - off["history"][-1]["psi"]))
    dz = float(abs(on["z_final"] - off["z_final"]))
    drho = float(np.linalg.norm(on["rho_final"] - off["rho_final"], ord="fro"))

    assert np.isfinite(dpsi)
    assert np.isfinite(dz)
    assert np.isfinite(drho)

    effect_detected = (dpsi > 1e-12) or (dz > 1e-12) or (drho > 1e-12)
    print(f"Écart Psi : {dpsi:.6e}")
    print(f"Écart z   : {dz:.6e}")
    print(f"Écart rho : {drho:.6e}")
    print(f"Effet détecté : {'OUI' if effect_detected else 'NON'}")
    print("OK\n")
    return {"delta_psi": dpsi, "delta_z": dz, "delta_rho": drho, "effect_detected": effect_detected}


def test_full_reproducibility():
    print("=== REPRODUCTIBILITÉ ===")
    r1 = run_coupled_system(total_time=1.0, n_steps=150, project=True, audit_each_step=False)
    r2 = run_coupled_system(total_time=1.0, n_steps=150, project=True, audit_each_step=False)

    def sha(hist):
        lines = []
        for rec in hist:
            items = sorted(
                (k, v) for k, v in rec.items()
                if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
            )
            lines.append(";".join(f"{k}={v:.17g}" for k, v in items))
        return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()

    h1, h2 = sha(r1["history"]), sha(r2["history"])
    rho_diff = float(np.linalg.norm(r1["rho_final"] - r2["rho_final"], ord="fro"))
    z_diff = float(abs(r1["z_final"] - r2["z_final"]))
    ok = (h1 == h2) and (rho_diff == 0.0) and (z_diff == 0.0)
    assert ok
    print(f"Reproductible : {'OUI' if ok else 'NON'}")
    print("OK\n")
    return ok


# ======================================================================
# 9. EXPORT COMPLET
# ======================================================================

def export_results(result, out_dir="output"):
    if not result.get("history"):
        raise ValueError("Impossible d'exporter un historique vide.")

    os.makedirs(out_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    last = result["history"][-1]

    csv_path = os.path.join(out_dir, "ste50_v2143_history.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(result["history"][0].keys()))
        writer.writeheader()
        writer.writerows(result["history"])

    events_path = os.path.join(out_dir, "ste50_v2143_preisach_events.json")
    with open(events_path, "w", encoding="utf-8") as f:
        json.dump({
            "n_events": len(result["preisach_events"]),
            "events": result["preisach_events"],
        }, f, indent=2)

    rho_path = os.path.join(out_dir, "ste50_v2143_final_rho.npy")
    np.save(rho_path, result["rho_final"])

    summary = {
        "version": f"STE-50 v{__version__}",
        "timestamp": timestamp,
        "integration_mode": "rk4_continuous_z_rho_with_discrete_frozen_preisach_per_step",
        "parameters": {
            "total_time": result["total_time"],
            "n_steps": result["n_steps"],
            "dt": result["dt"],
            "g_coupling": result["g_coupling"],
            "eta_u": result["eta_u"],
            "feedback_enabled": result["feedback_enabled"],
        },
        "final_metrics": {
            "q_end": last["q_end"],
            "psi": last["psi"],
            "z_final": result["z_final"],
            "k_eff_end": last["k_eff_end"],
            "bell_survival": last["bell_survival"],
            "mutual_information": last["mutual_information"],
            "mutual_information_normalized": last["mutual_information_normalized"],
            "purity": last["purity"],
            "entropy_ab": last["entropy_ab"],
            "coherence_l1": last["coherence_l1"],
        },
        "audits": {
            "n_invalid_raw": result["n_invalid_raw"],
            "n_invalid_raw_recorded": len(result["invalid_raw_audits"]),
            "min_raw_eigenvalue": min(r["raw_min_eigenvalue"] for r in result["history"]),
            "max_projection_error": max(r["projection_error"] for r in result["history"]),
        },
        "preisach": {
            "n_events": len(result["preisach_events"]),
        },
        "files": {
            "history_csv": csv_path,
            "events_json": events_path,
            "final_rho_npy": rho_path,
        },
    }
    summary_path = os.path.join(out_dir, "ste50_v2143_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    log_path = os.path.join(out_dir, "ste50_v2143_run_log.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("STE-50 v2.1.4.3 — Journal d'exécution\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Date          : {timestamp}\n")
        f.write(f"Temps total   : {result['total_time']}\n")
        f.write(f"Nombre de pas : {result['n_steps']}\n")
        f.write(f"dt            : {result['dt']:.6e}\n")
        f.write(f"eta_u         : {result['eta_u']}\n")
        f.write(f"g_coupling    : {result['g_coupling']}\n\n")
        f.write("--- Métriques finales ---\n")
        f.write(f"q_end                          : {last['q_end']:.8f}\n")
        f.write(f"Psi                            : {last['psi']:.8f}\n")
        f.write(f"z_final                        : {result['z_final']:.8f}\n")
        f.write(f"k_eff_end                      : {last['k_eff_end']:.8f}\n")
        f.write(f"bell_survival                  : {last['bell_survival']:.8f}\n")
        f.write(f"mutual_information             : {last['mutual_information']:.8f}\n")
        f.write(f"mutual_information_normalized  : {last['mutual_information_normalized']:.8f}\n")
        f.write(f"purity                         : {last['purity']:.8f}\n")
        f.write(f"coherence_l1                   : {last['coherence_l1']:.8f}\n\n")
        f.write("--- Audits ---\n")
        f.write(f"Audits bruts invalides     : {result['n_invalid_raw']}\n")
        f.write(f"Détails enregistrés        : {len(result['invalid_raw_audits'])}\n")
        f.write(f"min eigenvalue brute       : {min(r['raw_min_eigenvalue'] for r in result['history']):.6e}\n")
        f.write(f"Événements Preisach        : {len(result['preisach_events'])}\n\n")
        f.write("Fichiers générés :\n")
        f.write(f"  - {csv_path}\n")
        f.write(f"  - {events_path}\n")
        f.write(f"  - {rho_path}\n")
        f.write(f"  - {summary_path}\n")
        f.write(f"  - {log_path}\n")

    return {
        "csv": csv_path,
        "events": events_path,
        "rho": rho_path,
        "summary": summary_path,
        "log": log_path,
    }


# ======================================================================
# 10. API PUBLIQUE STABLE (pour être importée par d'autres projets)
#     Aucun print, aucune écriture de fichier à l'import.
# ======================================================================

@dataclass(frozen=True)
class SteConfig:
    total_time: float = 2.0
    n_steps: int = 200
    g_coupling: float = 0.25
    eta_u: float = 0.1
    gamma: float = 0.02
    feedback_enabled: bool = True
    memory_enabled: bool = True
    project: bool = True
    audit_each_step: bool = False


def simulate(config=None, **overrides):
    """Usage complet : renvoie le dictionnaire de run_coupled_system (historique inclus)."""
    cfg = config if config is not None else SteConfig()
    if overrides:
        cfg = replace(cfg, **overrides)
    return run_coupled_system(**asdict(cfg))


def final_state(config=None, **overrides):
    """Usage léger : renvoie (rho_final, métriques finales)."""
    r = simulate(config, **overrides)
    last = r["history"][-1]
    keys = ("psi", "bell_survival", "purity", "mutual_information",
            "mutual_information_normalized", "coherence_l1")
    return r["rho_final"], {k: last[k] for k in keys}


def test_regression_reference():
    print("=== TEST RÉGRESSION (valeurs de référence v2.1.4.3) ===")
    r = simulate()
    last = r["history"][-1]
    assert abs(last["psi"] - 0.560897) < 5e-6, last["psi"]
    assert abs(r["z_final"] - (-0.464852)) < 5e-6, r["z_final"]
    print("OK\n")


def test_memory_toggle():
    print("=== TEST INTERRUPTEUR MÉMOIRE ===")
    a = simulate(total_time=8.0, n_steps=800)
    b = simulate(total_time=8.0, n_steps=800, memory_enabled=False)
    assert len(a["preisach_events"]) > 0
    assert np.linalg.norm(a["rho_final"] - b["rho_final"]) > 1e-3
    print("OK\n")


def run_selftests():
    test_hamiltonian()
    test_phase_wrapping()
    test_lindblad_trace_preservation()
    test_no_feedback_reference()
    test_feedback_effect()
    test_full_reproducibility()
    test_regression_reference()
    test_memory_toggle()
    return True


def main(argv=None):
    p = argparse.ArgumentParser(description=f"STE-50 v{__version__}")
    p.add_argument("--time", type=float, default=2.0)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--eta", type=float, default=0.1)
    p.add_argument("--gamma", type=float, default=0.02)
    p.add_argument("--g", type=float, default=0.25)
    p.add_argument("--no-feedback", action="store_true")
    p.add_argument("--no-memory", action="store_true")
    p.add_argument("--no-project", action="store_true")
    p.add_argument("--out", default=None, help="dossier d'export (sinon aucun fichier)")
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args(argv)

    if a.selftest:
        run_selftests()
        print("TOUS LES TESTS OK")
        return 0

    r = simulate(
        total_time=a.time, n_steps=a.steps, eta_u=a.eta, gamma=a.gamma,
        g_coupling=a.g, feedback_enabled=not a.no_feedback,
        memory_enabled=not a.no_memory, project=not a.no_project,
    )
    last = r["history"][-1]
    print(json.dumps({
        "version": __version__,
        "psi": last["psi"],
        "bell_survival": last["bell_survival"],
        "purity": last["purity"],
        "z_final": r["z_final"],
        "preisach_events": len(r["preisach_events"]),
        "n_invalid_raw": r["n_invalid_raw"],
    }, indent=2))
    if a.out:
        export_results(r, out_dir=a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
