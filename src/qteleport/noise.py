"""Modèle de bruit de déphasage spatialement corrélé."""

import numpy as np
import numpy.typing as npt

from .constants import C, D_SYS, REAL_TOL, PSD_TOL, Z_EIG, KrausOps


def dephasing_schur(gamma: float, c: float) -> npt.NDArray[np.float64]:
    """Matrice de Schur pour le déphasage corrélé."""
    if not np.isfinite(gamma) or gamma < 0.0:
        raise ValueError(f"gamma >= 0 requis ; reçu {gamma}.")
    if not np.isfinite(c) or abs(c) > 1.0 + REAL_TOL:
        raise ValueError(f"c dans [-1, 1] requis ; reçu {c}.")
    
    c = float(np.clip(c, -1.0, 1.0))
    d = (Z_EIG[None, :, :] - Z_EIG[:, None, :]) / 2.0
    q = (d ** 2).sum(-1) + 2.0 * c * d[..., 0] * d[..., 1]
    return np.exp(-2.0 * gamma * q)


def schur_to_kraus(m: npt.NDArray) -> KrausOps:
    """Convertit une matrice de Schur en opérateurs de Kraus."""
    w, v = np.linalg.eigh(m)
    if w.min() < -PSD_TOL:
        raise ValueError(f"Matrice de Schur non PSD : lambda_min = {w.min():.3e}.")
    return [np.diag(np.sqrt(l) * v[:, i]).astype(C) for i, l in enumerate(w) if l > REAL_TOL]
