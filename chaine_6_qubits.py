
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
CHAINE_6_QUBITS — VERSION 2
===========================

Chaîne de N qubits : interaction de Heisenberg isotrope
et amortissement d'amplitude local.

Modèle :
    H = J sum_<i,j> (X_i X_j + Y_i Y_j + Z_i Z_j)

Équation de Lindblad :
    dρ/dt = -i[H,ρ]
            + γ sum_k (L_k ρ L_k† - 1/2 {L_k†L_k,ρ})

    L_k = |0><1|_k

Intégration :
    Runge-Kutta classique d'ordre 4.

Conventions :
    - Qubits big-endian.
    - Qubit 0 : bit le plus à gauche.
    - Métrique quantique standard.
    - Chaîne ouverte ou périodique.
    - Matrices denses NumPy.

Observables :
    - Pureté Tr(ρ²).
    - Nombre moyen d'excitations.
    - Négativité de la bipartition.
    - Concurrence de Wootters des liaisons voisines.

IMPORTANT :
    RK4 ne garantit pas la positivité à chaque pas.
    Aucune renormalisation ni projection artificielle
    n'est appliquée à la matrice densité.

Dépendance : NumPy.
"""

import argparse
import sys
from functools import reduce
from typing import Optional

import numpy as np


# ============================================================
# CONSTANTES
# ============================================================

C = np.complex128

I2 = np.eye(2, dtype=C)

X = np.array([
    [0, 1],
    [1, 0]
], dtype=C)

Y = np.array([
    [0, -1j],
    [1j, 0]
], dtype=C)

Z = np.array([
    [1, 0],
    [0, -1]
], dtype=C)

SM = np.array([
    [0, 1],
    [0, 0]
], dtype=C)

P1 = np.array([
    [0, 0],
    [0, 1]
], dtype=C)

YY = np.kron(Y, Y)

for _op in (I2, X, Y, Z, SM, P1, YY):
    _op.flags.writeable = False

# Limite conservatrice pour les matrices denses.
N_MAX = 8

TOL = 1e-12


# ============================================================
# VALIDATION
# ============================================================

def valider_entier(n, nom="n", minimum=1, maximum=None):

    if isinstance(n, (bool, np.bool_)):
        raise ValueError(f"{nom} doit être un entier.")

    if not isinstance(n, (int, np.integer)):
        raise ValueError(f"{nom} doit être un entier.")

    n = int(n)

    if n < minimum:
        raise ValueError(f"{nom} doit être >= {minimum}.")

    if maximum is not None and n > maximum:
        raise ValueError(f"{nom} doit être <= {maximum}.")

    return n


def valider_reel(x, nom):

    try:
        x = float(x)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{nom} doit être un réel.") from exc

    if not np.isfinite(x):
        raise ValueError(f"{nom} doit être fini.")

    return x


# ============================================================
# OPÉRATEURS QUANTIQUES
# ============================================================

def op_site(n, op, k):
    """
    Opérateur local sur le site k.
    Ordre big-endian.
    """

    n = valider_entier(n, "n", 1, N_MAX)

    if not 0 <= k < n:
        raise IndexError(f"Site {k} invalide.")

    return reduce(
        np.kron,
        [op if q == k else I2 for q in range(n)]
    )


def construire_bonds(n, periodique=False):

    bonds = [(i, i + 1) for i in range(n - 1)]

    if periodique and n > 2:
        bonds.append((n - 1, 0))

    return bonds


# ============================================================
# ÉTATS INITIAUX
# ============================================================

def etat_neel(n):
    return ("01" * n)[:n]


def densite_depuis_bits(bits, n):

    if not isinstance(bits, str):
        raise ValueError("L'état initial doit être une chaîne.")

    if len(bits) != n or any(b not in "01" for b in bits):
        raise ValueError(
            f"État initial invalide : {bits!r}, longueur attendue : {n}."
        )

    dim = 1 << n

    rho = np.zeros((dim, dim), dtype=C)

    idx = int(bits, 2)

    rho[idx, idx] = 1.0

    return rho


def hermitize(A):

    return 0.5 * (A + A.conj().T)


# ============================================================
# EXPONENTIELLE DE MATRICE
# ============================================================

def expm(A, terms=40):
    """
    Exponentielle par mise à l'échelle et développement de Taylor.

    Utilisée uniquement pour les références numériques.
    """

    A = np.asarray(A, dtype=C)

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("La matrice doit être carrée.")

    if not np.all(np.isfinite(A)):
        raise ValueError("Matrice non finie.")

    if terms < 2:
        raise ValueError("terms doit être >= 2.")

    norm = np.linalg.norm(A, 1)

    if norm == 0:
        return np.eye(A.shape[0], dtype=C)

    s = max(0, int(np.ceil(np.log2(norm))) + 1)

    B = A / (2 ** s)

    E = np.eye(A.shape[0], dtype=C)
    T = E.copy()

    for k in range(1, terms):

        T = T @ B / k

        E += T

        if np.linalg.norm(T, 1) < 1e-16:
            break

    for _ in range(s):
        E = E @ E

    return E


# ============================================================
# OBSERVABLES
# ============================================================

def purete(rho):

    return float(np.real(np.trace(rho @ rho)))


def diagnostics(rho):
    """
    Retourne :
        erreur de trace,
        erreur d'hermiticité,
        valeur propre minimale.
    """

    tr = abs(np.trace(rho) - 1.0)

    herm = np.linalg.norm(rho - rho.conj().T)

    lam = np.linalg.eigvalsh(hermitize(rho)).min()

    return float(tr), float(herm), float(lam)


def densite_reduite(rho, n, garder):
    """
    Trace partielle.

    Les qubits conservés apparaissent dans l'ordre
    fourni dans garder.
    """

    garder = list(garder)

    if len(set(garder)) != len(garder):
        raise ValueError("Indices de qubits dupliqués.")

    if any(
        isinstance(q, (bool, np.bool_))
        or not isinstance(q, (int, np.integer))
        or not 0 <= q < n
        for q in garder
    ):
        raise IndexError("Indices de qubits invalides.")

    if not garder:
        raise ValueError("Il faut conserver au moins un qubit.")

    T = rho.reshape((2,) * (2 * n))

    rows = list(range(n))
    cols = list(range(n, 2 * n))

    for q in range(n):

        if q not in garder:
            cols[q] = rows[q]

    out = (
        [rows[q] for q in garder]
        + [cols[q] for q in garder]
    )

    d = 1 << len(garder)

    return np.einsum(
        T,
        rows + cols,
        out
    ).reshape(d, d)


def negativite(rho, n, n_a):
    """
    Négativité de la coupure :

        premiers n_a qubits | reste

    N(ρ) = (||ρ^TA||_1 - 1)/2
    """

    n_a = valider_entier(n_a, "n_a", 1, n - 1)

    dA = 1 << n_a
    dB = 1 << (n - n_a)

    pt = rho.reshape(
        dA, dB, dA, dB
    ).transpose(
        2, 1, 0, 3
    ).reshape(
        dA * dB,
        dA * dB
    )

    w = np.linalg.eigvalsh(hermitize(pt))

    return float(-np.minimum(w, 0.0).sum())


# ============================================================
# CONCURRENCE DE WOOTTERS
# ============================================================

def concurrence_wootters(rho):
    """
    Concurrence de Wootters.

    C = max(0, s1-s2-s3-s4)

    Calcul par diagonalisation de :

        sqrt(rho) rho_tilde sqrt(rho)

    Cette matrice est hermitienne.
    """

    if rho.shape != (4, 4):
        raise ValueError("La concurrence exige une matrice 4x4.")

    rho = hermitize(rho)

    w, V = np.linalg.eigh(rho)

    if w.min() < -1e-9:
        raise ValueError("Matrice densité non positive.")

    sq = (
        V
        @ np.diag(np.sqrt(np.maximum(w, 0.0)))
        @ V.conj().T
    )

    rho_t = YY @ rho.conj() @ YY

    A = hermitize(sq @ rho_t @ sq)

    lam = np.linalg.eigvalsh(A)

    s = np.sqrt(np.maximum(lam, 0.0))[::-1]

    return float(max(0.0, s[0] - s[1] - s[2] - s[3]))


def concurrence_wootters_eigvals(rho):
    """
    Vérification indépendante par les valeurs propres
    complexes de rho rho_tilde.
    """

    rho_t = YY @ rho.conj() @ YY

    lam = np.linalg.eigvals(rho @ rho_t)

    if np.max(np.abs(lam.imag)) > 1e-8:
        raise ArithmeticError("Valeurs propres trop complexes.")

    real = np.real(lam)

    if np.min(real) < -1e-8:
        raise ArithmeticError("Valeurs propres négatives significatives.")

    s = np.sqrt(np.maximum(real, 0.0))

    s = np.sort(s)[::-1]

    return float(max(0.0, s[0] - s[1] - s[2] - s[3]))


# ============================================================
# SYSTÈME LINDBLAD
# ============================================================

class ChaineQubits:

    def __init__(
        self,
        n=6,
        J=1.0,
        gamma=0.05,
        dt=0.005,
        etat=None,
        periodique=False
    ):

        self.n = valider_entier(n, "n", 2, N_MAX)

        self.J = valider_reel(J, "J")
        self.gamma = valider_reel(gamma, "gamma")
        self.dt = valider_reel(dt, "dt")

        if self.gamma < 0:
            raise ValueError("gamma doit être >= 0.")

        if self.dt <= 0:
            raise ValueError("dt doit être > 0.")

        self.periodique = bool(periodique)

        self.t = 0.0

        self.dim = 1 << self.n

        self.bonds = construire_bonds(
            self.n,
            self.periodique
        )

        # Hamiltonien

        H = np.zeros(
            (self.dim, self.dim),
            dtype=C
        )

        operators = {
            "X": [op_site(self.n, X, k) for k in range(self.n)],
            "Y": [op_site(self.n, Y, k) for k in range(self.n)],
            "Z": [op_site(self.n, Z, k) for k in range(self.n)]
        }

        for i, j in self.bonds:

            for name in ("X", "Y", "Z"):

                H += (
                    operators[name][i]
                    @ operators[name][j]
                )

        self.H = self.J * hermitize(H)

        # Opérateurs de saut

        self.Ls = [
            op_site(self.n, SM, k)
            for k in range(self.n)
        ]

        self.LdL = [
            L.conj().T @ L
            for L in self.Ls
        ]

        # Nombre d'excitations

        self.N_op = sum(
            op_site(self.n, P1, k)
            for k in range(self.n)
        )

        # État initial

        if etat is None:
            etat = etat_neel(self.n)

        self.etat = etat

        self.rho = densite_depuis_bits(
            etat,
            self.n
        )

        self.N0 = float(
            np.real(np.trace(self.rho @ self.N_op))
        )

    # --------------------------------------------------------
    # Générateur de Lindblad
    # --------------------------------------------------------

    def _deriv(self, rho):

        d = -1j * (
            self.H @ rho - rho @ self.H
        )

        if self.gamma > 0:

            for L, LL in zip(self.Ls, self.LdL):

                d += self.gamma * (
                    L @ rho @ L.conj().T
                    - 0.5 * (
                        LL @ rho + rho @ LL
                    )
                )

        return d

    # --------------------------------------------------------
    # RK4
    # --------------------------------------------------------

    def _rk4(self, h):

        r = self.rho

        k1 = self._deriv(r)

        k2 = self._deriv(
            r + 0.5 * h * k1
        )

        k3 = self._deriv(
            r + 0.5 * h * k2
        )

        k4 = self._deriv(
            r + h * k3
        )

        self.rho = hermitize(
            r + (h / 6.0) * (
                k1 + 2*k2 + 2*k3 + k4
            )
        )

        self.t += h

    def step(self, h=None):

        if h is None:
            h = self.dt

        h = valider_reel(h, "h")

        if h <= 0:
            raise ValueError("Le pas doit être positif.")

        self._rk4(h)

    # --------------------------------------------------------
    # Évolution temporelle
    # --------------------------------------------------------

    def avancer(self, t_final):

        t_final = valider_reel(
            t_final,
            "t_final"
        )

        if t_final < self.t - 1e-12:
            raise ValueError("Retour en arrière interdit.")

        while self.t < t_final - 1e-13:

            h = min(
                self.dt,
                t_final - self.t
            )

            self._rk4(h)

        self.t = t_final

    # --------------------------------------------------------
    # Observables
    # --------------------------------------------------------

    def observables(self):

        n_a = self.n // 2

        conc = []

        for i, j in self.bonds:

            rho_ij = densite_reduite(
                self.rho,
                self.n,
                [i, j]
            )

            conc.append(
                concurrence_wootters(rho_ij)
            )

        best = int(np.argmax(conc))

        return {
            "temps": self.t,
            "purete": purete(self.rho),
            "N": float(
                np.real(np.trace(self.rho @ self.N_op))
            ),
            "negativite": negativite(
                self.rho,
                self.n,
                n_a
            ),
            "c_max": conc[best],
            "c_bond": self.bonds[best],
            "concurrences": conc
        }


# ============================================================
# RÉFÉRENCE EXACTE DE LIOUVILLE
# ============================================================

def rho_exact_liouville(
    n,
    J,
    gamma,
    t,
    etat,
    periodique=False
):
    """
    Propagateur exact exp(t L).

    Limité à n <= 4 pour maîtriser la mémoire.
    Vectorisation row-major.
    """

    n = valider_entier(n, "n", 2, 4)

    J = valider_reel(J, "J")
    gamma = valider_reel(gamma, "gamma")
    t = valider_reel(t, "t")

    if gamma < 0 or t < 0:
        raise ValueError("Paramètres négatifs interdits.")

    ref = ChaineQubits(
        n=n,
        J=J,
        gamma=gamma,
        dt=0.01,
        etat=etat,
        periodique=periodique
    )

    d = 1 << n

    Id = np.eye(d, dtype=C)

    S = -1j * (
        np.kron(ref.H, Id)
        - np.kron(Id, ref.H.T)
    )

    for L, LL in zip(ref.Ls, ref.LdL):

        S += gamma * (
            np.kron(L, L.conj())
            - 0.5 * np.kron(LL, Id)
            - 0.5 * np.kron(Id, LL.T)
        )

    rho0 = densite_depuis_bits(etat, n)

    result = (
        expm(t * S)
        @ rho0.reshape(-1)
    ).reshape(d, d)

    return hermitize(result)


# ============================================================
# VÉRIFICATIONS
# ============================================================

RESULTS = []


def check(name, err, tol=1e-8):

    ok = bool(
        np.isfinite(err) and err < tol
    )

    RESULTS.append(ok)

    print(
        f" [{'PASS' if ok else 'FAIL'}] "
        f"{name:<65} erreur={err:.3e}"
    )


def verifier():

    RESULTS.clear()

    rng = np.random.default_rng(7)

    print("\nV1 — CONCURRENCE")

    sing_v = np.array(
        [0, 1, -1, 0],
        dtype=C
    ) / np.sqrt(2)

    sing = np.outer(
        sing_v,
        sing_v.conj()
    )

    check(
        "Singulet : concurrence = 1",
        abs(concurrence_wootters(sing) - 1)
    )

    prod = densite_depuis_bits("01", 2)

    check(
        "État produit : concurrence = 0",
        abs(concurrence_wootters(prod))
    )

    for p in (0.2, 0.5, 0.8):

        rho = (
            p * sing
            + (1-p) * np.eye(4) / 4
        )

        expected = max(0, (3*p-1)/2)

        check(
            f"État de Werner p={p}",
            abs(concurrence_wootters(rho) - expected)
        )

    err = 0.0

    for _ in range(200):

        A = (
            rng.normal(size=(4, 4))
            + 1j*rng.normal(size=(4, 4))
        )

        rho = A @ A.conj().T

        rho /= np.trace(rho)

        err = max(
            err,
            abs(
                concurrence_wootters(rho)
                - concurrence_wootters_eigvals(rho)
            )
        )

    check(
        "Deux méthodes indépendantes de concurrence",
        err,
        1e-6
    )

    print("\nV2 — TRACE PARTIELLE ET NÉGATIVITÉ")

    r3 = np.kron(
        sing,
        np.diag([1, 0]).astype(C)
    )

    check(
        "Trace partielle (0,1)",
        abs(
            concurrence_wootters(
                densite_reduite(r3, 3, [0, 1])
            ) - 1
        )
    )

    check(
        "Négativité du singulet",
        abs(negativite(sing, 2, 1) - 0.5)
    )

    check(
        "Négativité d'un produit",
        abs(negativite(prod, 2, 1))
    )

    print("\nV3 — RÉFÉRENCE EXACTE N=2")

    ch = ChaineQubits(
        2, 1.0, 0.0, 0.002, "01"
    )

    err = 0.0

    for t in (0.1, 0.3, 0.5, 0.9):

        ch.avancer(t)

        expected = abs(np.sin(4*t))

        err = max(
            err,
            abs(concurrence_wootters(ch.rho) - expected)
        )

    check(
        "Concurrence analytique gamma=0",
        err,
        1e-6
    )

    ch = ChaineQubits(
        2, 1.0, 0.05, 0.002, "01"
    )

    ch.avancer(1.0)

    exact = rho_exact_liouville(
        2, 1.0, 0.05, 1.0, "01"
    )

    check(
        "RK4 contre Liouville exact",
        np.linalg.norm(ch.rho - exact)
    )

    print("\nV4 — CHAÎNE N=3")

    for per in (False, True):

        ch = ChaineQubits(
            3, 0.8, 0.1, 0.002,
            "010",
            periodique=per
        )

        ch.avancer(1.0)

        exact = rho_exact_liouville(
            3, 0.8, 0.1, 1.0,
            "010",
            per
        )

        check(
            f"Chaîne {'périodique' if per else 'ouverte'}",
            np.linalg.norm(ch.rho - exact)
        )

    print("\nV5 — CHAÎNE N=6")

    rho0 = densite_depuis_bits(
        etat_neel(6),
        6
    )

    ref = ChaineQubits(
        6, 1.0, 0.0, 0.01
    )

    E, V = np.linalg.eigh(ref.H)

    U = (
        V
        @ np.diag(np.exp(-1j*E))
        @ V.conj().T
    )

    exact = U @ rho0 @ U.conj().T

    errors = []

    for dt in (0.005, 0.0025):

        ch = ChaineQubits(
            6, 1.0, 0.0, dt
        )

        ch.avancer(1.0)

        errors.append(
            np.linalg.norm(ch.rho - exact)
        )

    check(
        "Évolution unitaire RK4",
        errors[0],
        5e-6
    )

    check(
        "Convergence temporelle",
        0.0 if errors[0] / errors[1] > 10 else 1.0
    )

    ch = ChaineQubits(
        6, 1.0, 0.05, 0.005
    )

    ch.avancer(1.0)

    obs = ch.observables()

    check(
        "Décroissance analytique des excitations",
        abs(obs["N"] - ch.N0*np.exp(-0.05))
    )

    tr, herm, lam = diagnostics(ch.rho)

    check("Conservation de la trace", tr, 1e-10)

    check("Hermiticité", herm, 1e-10)

    check(
        "Positivité numérique",
        max(0.0, -lam),
        1e-6
    )

    print("\nV6 — CONVERGENCE D'ORDRE QUATRE")

    states = []

    for dt in (0.01, 0.005, 0.0025):

        ch = ChaineQubits(
            6, 1.0, 0.05, dt
        )

        ch.avancer(1.0)

        states.append(ch.rho.copy())

    d12 = np.linalg.norm(states[0] - states[1])

    d23 = np.linalg.norm(states[1] - states[2])

    order = np.log2(d12 / d23)

    check(
        f"Ordre observé = {order:.3f}",
        abs(order - 4.0),
        0.35
    )

    print("\nV7 — PAS TEMPOREL NON ENTIER")

    ch = ChaineQubits(
        2, 1.0, 0.0, 0.01
    )

    ch.avancer(0.105)

    check(
        "Atteinte exacte de t=0.105",
        abs(ch.t - 0.105),
        1e-12
    )

    print("\nV8 — ENTRÉES INVALIDES")

    invalides = [
        lambda: ChaineQubits(1),
        lambda: ChaineQubits(9),
        lambda: ChaineQubits(3, gamma=-1),
        lambda: ChaineQubits(3, dt=0),
        lambda: ChaineQubits(3, J=np.inf),
        lambda: ChaineQubits(4, etat="01"),
        lambda: ChaineQubits(2, etat="0a"),
        lambda: ch.avancer(-1),
        lambda: densite_reduite(ch.rho, 2, [0, 0]),
        lambda: rho_exact_liouville(5, 1, 0.1, 1, "01010")
    ]

    for i, fn in enumerate(invalides):

        try:

            fn()

            check(
                f"Entrée invalide {i+1}",
                1.0
            )

        except (ValueError, IndexError):

            check(
                f"Entrée invalide {i+1}",
                0.0
            )

    print("\n" + "="*90)

    passed = sum(RESULTS)
    total = len(RESULTS)

    print(
        f"RÉSULTAT : {passed}/{total} vérifications réussies"
    )

    print("="*90)

    return 0 if passed == total else 1


# ============================================================
# INTERFACE CLI
# ============================================================

def main(argv=None):

    ap = argparse.ArgumentParser(
        description="Chaîne quantique Heisenberg + Lindblad + RK4"
    )

    ap.add_argument("--n", type=int, default=6)

    ap.add_argument("--J", type=float, default=1.0)

    ap.add_argument("--gamma", type=float, default=0.05)

    ap.add_argument("--dt", type=float, default=0.005)

    ap.add_argument("--t-final", type=float, default=1.0)

    ap.add_argument("--etat", default=None)

    ap.add_argument("--periodique", action="store_true")

    ap.add_argument("--lignes", type=int, default=20)

    ap.add_argument("--sans-verif", action="store_true")

    a = ap.parse_args(argv)

    tf = valider_reel(a.t_final, "t-final")

    if tf < 0:
        raise ValueError("t-final doit être >= 0.")

    if a.lignes < 1:
        raise ValueError("lignes doit être >= 1.")

    ch = ChaineQubits(
        a.n,
        a.J,
        a.gamma,
        a.dt,
        a.etat,
        a.periodique
    )

    print("\n" + "="*90)

    print(
        f"CHAÎNE DE {a.n} QUBITS | "
        f"J={a.J} | gamma={a.gamma} | dt={a.dt}"
    )

    print(
        f"État initial : |{ch.etat}> | "
        f"{'PÉRIODIQUE' if a.periodique else 'OUVERTE'}"
    )

    print("="*90)

    print(
        f"{'Temps':>9} | {'Pureté':>10} | "
        f"{'<N>':>10} | {'Négativité':>12} | "
        f"{'C max':>10} | Liaison"
    )

    n_steps = int(np.ceil(tf / ch.dt))

    every = max(
        1,
        int(np.ceil(n_steps / a.lignes))
    )

    print(
        f"{ch.t:9.4f} | "
        f"{purete(ch.rho):10.6f} | "
        f"{ch.N0:10.6f} | "
        f"{0.0:12.6f} | "
        f"{0.0:10.6f} | --"
    )

    for s in range(1, n_steps + 1):

        target = min(
            s * ch.dt,
            tf
        )

        ch.avancer(target)

        if s % every == 0 or s == n_steps:

            o = ch.observables()

            print(
                f"{o['temps']:9.4f} | "
                f"{o['purete']:10.6f} | "
                f"{o['N']:10.6f} | "
                f"{o['negativite']:12.6f} | "
                f"{o['c_max']:10.6f} | "
                f"{o['c_bond']}"
            )

    tr, herm, lam = diagnostics(ch.rho)

    print("\nDIAGNOSTICS FINAUX")

    print(f"Trace             : {tr:.3e}")

    print(f"Hermiticité       : {herm:.3e}")

    print(f"Valeur propre min : {lam:+.3e}")

    print(f"Temps final       : {ch.t:.12f}")

    if not a.sans_verif:

        return verifier()

    return 0


if __name__ == "__main__":

    try:
        sys.exit(main())

    except (ValueError, ArithmeticError, MemoryError) as exc:

        print(f"\nERREUR : {exc}", file=sys.stderr)

        sys.exit(2)
