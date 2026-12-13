"""Protocole de téléportation quantique."""

import numpy as np
import numpy.typing as npt
from typing import Callable, Optional, Sequence

from .constants import C, N_QUBITS, D_SYS, H, CX, CZ, KrausOps, State


def apply_gate(rho: State, u: npt.NDArray, qubits: Sequence[int]) -> State:
    """Applique U rho U^dag via contraction tensorielle."""
    k = len(qubits)
    ut = u.reshape((2,) * (2 * k))
    rows, cols = list(qubits), [q + N_QUBITS for q in qubits]
    inner = list(range(k, 2 * k))
    
    out = np.tensordot(ut, rho, axes=(inner, rows))
    out = np.moveaxis(out, list(range(k)), rows)
    out = np.tensordot(ut.conj(), out, axes=(inner, cols))
    return np.moveaxis(out, list(range(k)), cols)


def teleport(rho_in: State, noise: Optional[KrausOps] = None) -> State:
    """Protocole de téléportation complet."""
    if rho_in.shape != (D_SYS, D_SYS):
        raise ValueError(f"rho_in doit être {D_SYS}x{D_SYS} ; reçu {rho_in.shape}.")
    
    vac = np.zeros((16, 16), dtype=C)
    vac[0, 0] = 1.0
    rho = np.kron(rho_in, vac).reshape((2,) * (2 * N_QUBITS))

    for a, b in ((2, 4), (3, 5)):
        rho = apply_gate(rho, H, [a])
        rho = apply_gate(rho, CX, [a, b])

    if noise is not None:
        rho = sum(apply_gate(rho, k, [4, 5]) for k in noise)

    for c, a in ((0, 2), (1, 3)):
        rho = apply_gate(rho, CX, [c, a])
        rho = apply_gate(rho, H, [c])

    for c, a, b in ((0, 2, 4), (1, 3, 5)):
        rho = apply_gate(rho, CX, [a, b])
        rho = apply_gate(rho, CZ, [c, b])

    return np.einsum("iaib->ab", rho.reshape(16, 4, 16, 4))


def choi_from_map(fn: Callable[[State], State]) -> State:
    """Calcule la matrice de Choi d'un superopérateur."""
    j = np.zeros((D_SYS ** 2, D_SYS ** 2), dtype=C)
    for a in range(D_SYS):
        for b in range(D_SYS):
            e = np.zeros((D_SYS, D_SYS), dtype=C)
            e[a, b] = 1.0
            j += np.kron(fn(e), e)
    return j / D_SYS
