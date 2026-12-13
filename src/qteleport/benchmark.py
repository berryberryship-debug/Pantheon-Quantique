"""Orchestration du benchmark."""

import logging
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .constants import D_SYS, BELL_MAX, State, KrausOps
from .noise import dephasing_schur, schur_to_kraus
from .protocol import teleport, choi_from_map

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkConfig:
    """Configuration du benchmark."""
    gamma: float = 0.5
    c: float = 0.6
    seed: int = 20261213
    samples: int = 1000
    quiet: bool = False


def vectorized_haar_fidelities(
    choi_matrix: State, 
    rng: np.random.Generator, 
    samples: int
) -> Tuple[float, float]:
    """Monte-Carlo vectorisé des fidélités sur états de Haar."""
    v = rng.normal(size=(samples, D_SYS)) + 1j * rng.normal(size=(samples, D_SYS))
    psi = v / np.linalg.norm(v, axis=1, keepdims=True)
    
    J = choi_matrix.reshape(D_SYS, D_SYS, D_SYS, D_SYS)
    fids = np.einsum('abcd, nc, nd, na, nb -> n', J, psi.conj(), psi, psi, psi.conj()).real
    
    return float(fids.mean()), float(fids.std(ddof=1) / np.sqrt(samples))


def run_benchmark(cfg: BenchmarkConfig) -> Tuple[int, dict]:
    """Exécute le benchmark complet."""
    rng = np.random.default_rng(cfg.seed)
    checks_passed = 0
    total_checks = 0

    def check(desc: str, residual: float, tol: float = 1e-9) -> None:
        nonlocal checks_passed, total_checks
        total_checks += 1
        ok = residual < tol
        if ok:
            checks_passed += 1
        status = "PASS" if ok else "FAIL"
        logger.info(f"[{status}] {desc:<55} résidu = {residual:.2e}")

    logger.info(f"Démarrage du benchmark | gamma={cfg.gamma}, c={cfg.c}, seed={cfg.seed}")

    # A. Limite unitaire
    bell = np.array([1, 0, 0, 1], dtype=np.complex128) / np.sqrt(2.0)
    check(
        "Fidélité Bell (sans bruit)",
        abs(np.real(bell.conj() @ teleport(np.outer(bell, bell.conj())) @ bell) - 1.0)
    )

    # B. Canal de bruit
    m = dephasing_schur(cfg.gamma, cfg.c)
    ks = schur_to_kraus(m)
    
    check("Schur symétrique, diag=1", np.linalg.norm(m - m.T) + np.linalg.norm(np.diag(m) - 1))

    # C. Superopérateur effectif
    jt = choi_from_map(lambda r: teleport(r, ks))
    wmin = float(np.linalg.eigvalsh(0.5 * (jt + jt.conj().T)).min())
    check("Téléportation : CP", max(0.0, -wmin))

    # D. Fidélités analytiques
    fe = float(np.real(BELL_MAX.conj() @ jt @ BELL_MAX))
    fbar = (D_SYS * fe + 1.0) / (D_SYS + 1.0)
    logger.info(f"F_e = {fe:.4f} | F_moy (Horodecki) = {fbar:.4f} | Seuil classique = {2.0/(D_SYS+1.0):.4f}")

    # E. Monte-Carlo vectorisé
    mean, sem = vectorized_haar_fidelities(jt, rng, cfg.samples)
    z = abs(mean - fbar) / max(sem, 1e-15)
    logger.info(f"F_MC = {mean:.4f} ± {sem:.4f} | z-score = {z:.2f}")
    check("Accord MC / Horodecki (z < 4)", z, tol=4.0)

    # F. Garde-fous
    try:
        teleport(np.eye(2))
        check("Rejet dim != 4", 1.0)
    except ValueError:
        check("Rejet dim != 4", 0.0)
    
    try:
        dephasing_schur(-0.1, 0.5)
        check("Rejet gamma < 0", 1.0)
    except ValueError:
        check("Rejet gamma < 0", 0.0)

    summary = {
        "gamma": cfg.gamma,
        "c": cfg.c,
        "F_e": fe,
        "F_avg": fbar,
        "F_MC": mean,
        "F_MC_sem": sem,
        "checks_passed": checks_passed,
        "checks_total": total_checks
    }
    
    return 0 if checks_passed == total_checks else 1, summary
