#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Deux qubits — Heisenberg + amortissement d'amplitude.
Suivi de la pureté et de la concurrence de Wootters.

Améliorations :
  - RK4
  - Projection PSD optionnelle
  - CLI
  - Typage + docstrings
  - Pas de input() bloquant
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import numpy.typing as npt

C = np.complex128
State = npt.NDArray[np.complex128]

I2 = np.eye(2, dtype=C)
X = np.array([[0, 1], [1, 0]], dtype=C)
Y = np.array([[0, -1j], [1j, 0]], dtype=C)
Z = np.array([[1, 0], [0, -1]], dtype=C)
SM = np.array([[0, 1], [0, 0]], dtype=C)  # |0><1|

class DeuxQubits:
    def __init__(self, dt: float = 0.01, project: bool = True) -> None:
        self.X1 = np.kron(X, I2)
        self.X2 = np.kron(I2, X)
        self.Y1 = np.kron(Y, I2)
        self.Y2 = np.kron(I2, Y)
        self.Z1 = np.kron(Z, I2)
        self.Z2 = np.kron(I2, Z)

        # État initial |01>
        self.rho: State = np.zeros((4, 4), dtype=C)
        self.rho[1, 1] = 1.0

        self.dt = float(dt)
        self.project = project

        # Hamiltonien Heisenberg isotrope (J=1)
        self.H = self.X1 @ self.X2 + self.Y1 @ self.Y2 + self.Z1 @ self.Z2

        # Opérateurs de saut locaux
        self.L1 = np.kron(SM, I2)
        self.L2 = np.kron(I2, SM)
        self.LdagL = [L.conj().T @ L for L in (self.L1, self.L2)]

    def concurrence(self) -> float:
        """Concurrence de Wootters."""
        YY = self.Y1 @ self.Y2
        R = self.rho @ YY @ self.rho.conj() @ YY
        evals = np.sort(np.maximum(np.linalg.eigvalsh(R).real, 0.0))[::-1]
        sqrt_e = np.sqrt(evals)
        C = max(0.0, float(sqrt_e[0] - sqrt_e[1] - sqrt_e[2] - sqrt_e[3]))
        return C

    def _lindblad(self, rho: State, gamma: float) -> State:
        comm = -1j * (self.H @ rho - rho @ self.H)
        diss = np.zeros_like(rho)
        for L, LdL in zip((self.L1, self.L2), self.LdagL):
            diss += gamma * (L @ rho @ L.conj().T - 0.5 * (LdL @ rho + rho @ LdL))
        return comm + diss

    def _project_psd(self, rho: State) -> State:
        rho = 0.5 * (rho + rho.conj().T)
        evals, evecs = np.linalg.eigh(rho)
        evals = np.maximum(evals.real, 0.0)
        s = evals.sum()
        if s <= 1e-15:
            return np.eye(4, dtype=C) / 4.0
        return evecs @ np.diag(evals / s) @ evecs.conj().T

    def step(self, gamma: float = 0.05) -> tuple[float, float]:
        """Un pas RK4 → (pureté, concurrence)."""
        dt = self.dt
        rho = self.rho

        k1 = self._lindblad(rho, gamma)
        k2 = self._lindblad(rho + 0.5 * dt * k1, gamma)
        k3 = self._lindblad(rho + 0.5 * dt * k2, gamma)
        k4 = self._lindblad(rho + dt * k3, gamma)

        self.rho = rho + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

        if self.project:
            self.rho = self._project_psd(self.rho)
        else:
            self.rho = 0.5 * (self.rho + self.rho.conj().T)

        purity = float(np.real(np.trace(self.rho @ self.rho)))
        return purity, self.concurrence()

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="2 qubits — pureté & concurrence")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--gamma", type=float, default=0.05)
    ap.add_argument("--no-project", action="store_true")
    args = ap.parse_args(argv)

    print("=== 2 QUBITS (4×4) — Heisenberg + amortissement ===")
    print(f"dt={args.dt}, gamma={args.gamma}, project={not args.no_project}")
    print(f"{'Temps':>6} | {'Pureté':>8} | {'Concurrence':>11}")
    print("-" * 32)

    sys_ = DeuxQubits(dt=args.dt, project=not args.no_project)
    for i in range(args.steps):
        purity, conc = sys_.step(gamma=args.gamma)
        t = i * args.dt
        print(f"{t:6.2f} | {purity:8.4f} | {conc:11.4f}")

    print("=== FIN ===")
    return 0

if __name__ == "__main__":
    sys.exit(main())
