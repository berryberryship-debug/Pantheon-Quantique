#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Panthéon Quantique — évolution d'un qutrit (SU(3))
sous l'équation maîtresse de Lindblad (matrices de Gell-Mann).

Améliorations :
  - Intégration RK4 (plus stable que Euler)
  - Projection PSD optionnelle (désactivable)
  - CLI (argparse) : --steps, --dt, --dissipation, --no-project
  - Typage + docstrings
  - Pas de input() bloquant
"""

from __future__ import annotations

import argparse
import sys
from typing import List

import numpy as np
import numpy.typing as npt

C = np.complex128
State = npt.NDArray[np.complex128]

# Matrices de Gell-Mann (générateurs de SU(3))
def gell_mann() -> List[State]:
    return [
        np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=C),
        np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]], dtype=C),
        np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]], dtype=C),
        np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=C),
        np.array([[0, 0, -1j], [0, 0, 0], [1j, 0, 0]], dtype=C),
        np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=C),
        np.array([[0, 0, 0], [0, 0, -1j], [0, 1j, 0]], dtype=C),
        np.array([[1, 0, 0], [0, 1, 0], [0, 0, -2]], dtype=C) / np.sqrt(3.0),
    ]

class TopologyEngine:
    """Qutrit + Lindblad (amortissement vers |2>)."""

    def __init__(self, dt: float = 0.01, project: bool = True) -> None:
        self.lam = gell_mann()
        psi0 = np.ones(3, dtype=C) / np.sqrt(3.0)
        self.rho: State = np.outer(psi0, psi0.conj())
        self.dt = float(dt)
        self.project = project

        # Hamiltonien et opérateur de saut (fixes)
        self.H = 0.5 * self.lam[0] + 0.3 * self.lam[5]
        self.L = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 1]], dtype=C)
        self.LdagL = self.L.conj().T @ self.L

    def _lindblad(self, rho: State, dissipation: float) -> State:
        """drho/dt (équation de Lindblad)."""
        comm = -1j * (self.H @ rho - rho @ self.H)
        diss = dissipation * (
            self.L @ rho @ self.L.conj().T
            - 0.5 * (self.LdagL @ rho + rho @ self.LdagL)
        )
        return comm + diss

    def _project_psd(self, rho: State) -> State:
        """Projection hermitienne + PSD + trace 1 (stabilisateur numérique)."""
        rho = 0.5 * (rho + rho.conj().T)
        evals, evecs = np.linalg.eigh(rho)
        evals = np.maximum(evals.real, 0.0)
        s = evals.sum()
        if s <= 1e-15:
            return np.eye(3, dtype=C) / 3.0
        return evecs @ np.diag(evals / s) @ evecs.conj().T

    def step(self, dissipation: float = 0.15) -> float:
        """Un pas RK4. Retourne la pureté Tr(ρ²)."""
        dt = self.dt
        rho = self.rho

        k1 = self._lindblad(rho, dissipation)
        k2 = self._lindblad(rho + 0.5 * dt * k1, dissipation)
        k3 = self._lindblad(rho + 0.5 * dt * k2, dissipation)
        k4 = self._lindblad(rho + dt * k3, dissipation)

        self.rho = rho + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

        if self.project:
            self.rho = self._project_psd(self.rho)
        else:
            # hermitisation minimale
            self.rho = 0.5 * (self.rho + self.rho.conj().T)

        purity = float(np.real(np.trace(self.rho @ self.rho)))
        return purity

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Qutrit Lindblad (Panthéon Quantique)")
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--dissipation", type=float, default=0.15)
    ap.add_argument("--no-project", action="store_true", help="Désactive la projection PSD")
    args = ap.parse_args(argv)

    print("=== PANTHÉON QUANTIQUE (qutrit 3×3) ===")
    print(f"dt={args.dt}, dissipation={args.dissipation}, project={not args.no_project}")
    print("-" * 40)

    topo = TopologyEngine(dt=args.dt, project=not args.no_project)
    for i in range(args.steps):
        purity = topo.step(dissipation=args.dissipation)
        print(f"Tick {i + 1:02d} | Pureté du Qutrit : {purity:.4f}")

    print("=== FIN ===")
    return 0

if __name__ == "__main__":
    sys.exit(main())
