"""
teleportation_complete.py  (version durcie)
===========================================
Téléportation de 2 qubits sous bruit CPTP, en un seul fichier.

Contenu
  0. Constantes, validation numérique des entrées.
  1. Protocole à 6 qubits (entrée [0,1] | Alice [2,3] | Bob [4,5]) ;
     2 qubits de référence [6,7] pour le Choi du canal effectif (8 qubits).
  2. Canaux de Kraus (déphasage, dépolarisant, amortissement d'amplitude),
     Lindblad résolu numériquement, déphasage corrélé exact (multiplicateur
     de Schur positif -> Kraus diagonaux).
  3. Complétion CPTP : opérateur résiduel ; projection sur le simplexe.
  4. Dualité de Choi (ordre FIXÉ : sortie, référence).
  5. Corrélation critique du modèle naïf (borne générale pour tout p).
  6. Secteurs Z(x)Z, encodage DFS {|01>,|10>}.
  7. Vérifications croisées PASS/FAIL, y compris le rejet des entrées invalides.

Conventions
  - Qubits big-endian (qubit 0 = facteur tensoriel le plus à gauche).
  - Choi normalisé : J = (Lambda (x) id)(|Phi><Phi|) = (1/d) sum_ij Lambda(E_ij) (x) E_ij.
  - Fidélité d'un état pur : <psi|rho|psi>.
  - Seuil classique moyen (Massar & Popescu, PRL 74, 1259, 1995) : 2/(d+1).
  - Fidélité moyenne (Horodecki, PRA 60, 1888, 1999) : (d F_e + 1)/(d + 1).

Note de conception : les canaux NE hermitisent PAS et NE normalisent PAS leur
sortie, car la construction de Choi les applique à des unités matricielles E_ij
(non hermitiennes, de trace nulle hors diagonale).

Dépendances : numpy uniquement.
"""

import sys
from functools import lru_cache
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

# =============================================================================
# 0. CONSTANTES ET OPÉRATEURS DE BASE
# =============================================================================
C = np.complex128
D = 4  # dimension du système téléporté (2 qubits)

REAL_TOL = 1e-12
PSD_TOL = 1e-11
TRACE_TOL = 1e-10

I2 = np.eye(2, dtype=C)
X = np.array([[0, 1], [1, 0]], dtype=C)
Y = np.array([[0, -1j], [1j, 0]], dtype=C)
Z = np.array([[1, 0], [0, -1]], dtype=C)
H = np.array([[1, 1], [1, -1]], dtype=C) / np.sqrt(2)
P0 = np.array([[1, 0], [0, 0]], dtype=C)
P1 = np.array([[0, 0], [0, 1]], dtype=C)
SM = np.array([[0, 1], [0, 0]], dtype=C)  # |0><1| : désexcitation

PAULI1 = [I2, X, Y, Z]
PAULI2 = [np.kron(a, b) for a in PAULI1 for b in PAULI1]
ZS_ORDER = [(0, 0), (0, 1), (1, 0), (1, 1)]
ZSTR = {(0, 0): np.kron(I2, I2), (0, 1): np.kron(I2, Z),
        (1, 0): np.kron(Z, I2), (1, 1): np.kron(Z, Z)}
BITS = [(0, 0), (0, 1), (1, 0), (1, 1)]
ZVAL = np.array([[1.0 - 2.0 * b for b in bits] for bits in BITS])  # z_i(x), (4,2)
PHI = np.eye(D, dtype=C).reshape(D * D) / np.sqrt(D)  # |Phi+> sur (sortie, réf)

# Matrices de base en lecture seule
for _m in [I2, X, Y, Z, H, P0, P1, SM, *PAULI2, *ZSTR.values(), ZVAL, PHI]:
    _m.flags.writeable = False


# =============================================================================
# 0b. VALIDATION NUMÉRIQUE
# =============================================================================
def _as_square_matrix(matrix: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(matrix, dtype=C)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"{name} doit être une matrice carrée ; forme reçue : {arr.shape}.")
    return arr


def _check_finite(matrix: np.ndarray, name: str) -> None:
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} contient des NaN ou des infinis.")


def hermitize(matrix: np.ndarray) -> np.ndarray:
    return 0.5 * (matrix + matrix.conj().T)


def hermiticity_error(matrix: np.ndarray) -> float:
    matrix = np.asarray(matrix, dtype=C)
    return float(np.linalg.norm(matrix - matrix.conj().T))


def trace_error(matrix: np.ndarray, expected: complex = 1.0) -> float:
    return float(abs(np.trace(matrix) - expected))


def positivity_error(matrix: np.ndarray) -> float:
    """Violation de positivité : max(0, -lambda_min)."""
    return float(max(0.0, -np.min(np.linalg.eigvalsh(hermitize(np.asarray(matrix, dtype=C))))))


def validate_density_matrix(rho: np.ndarray, dim: Optional[int] = None,
                            name: str = "rho", atol: float = TRACE_TOL) -> np.ndarray:
    rho = _as_square_matrix(rho, name)
    _check_finite(rho, name)
    if dim is not None and rho.shape != (dim, dim):
        raise ValueError(f"{name} doit avoir la forme {(dim, dim)} ; reçu : {rho.shape}.")
    if hermiticity_error(rho) > atol:
        raise ValueError(f"{name} n'est pas hermitienne (erreur {hermiticity_error(rho):.3e}).")
    if trace_error(rho) > atol:
        raise ValueError(f"{name} n'a pas une trace égale à 1 (erreur {trace_error(rho):.3e}).")
    if positivity_error(rho) > atol:
        raise ValueError(f"{name} n'est pas positive (violation {positivity_error(rho):.3e}).")
    return hermitize(rho)


def validate_kraus(kraus: Sequence[np.ndarray], dim: Optional[int] = None,
                   name: str = "kraus", allow_empty: bool = False) -> List[np.ndarray]:
    """Forme et finitude des opérateurs. La condition TP est testée à part."""
    if kraus is None:
        raise ValueError(f"{name} ne peut pas être None.")
    kraus = list(kraus)
    if len(kraus) == 0:
        if allow_empty:
            return []
        raise ValueError(f"{name} ne peut pas être vide.")
    out = []
    for i, op in enumerate(kraus):
        op = np.asarray(op, dtype=C)
        if op.ndim != 2 or op.shape[0] != op.shape[1]:
            raise ValueError(f"{name}[{i}] doit être une matrice carrée ; reçu : {op.shape}.")
        if dim is not None and op.shape != (dim, dim):
            raise ValueError(f"{name}[{i}] doit avoir la forme {(dim, dim)} ; reçu : {op.shape}.")
        _check_finite(op, f"{name}[{i}]")
        out.append(op)
    return out


# =============================================================================
# 0c. PORTES ET PRODUITS TENSORIELS
# =============================================================================
def embed(n: int, ops: dict) -> np.ndarray:
    """Produit tensoriel à n qubits : ops = {qubit: matrice 2x2}, identité ailleurs."""
    if not isinstance(n, int) or n < 1:
        raise ValueError(f"n doit être un entier positif ; reçu : {n}.")
    for q, op in ops.items():
        if not isinstance(q, int) or not 0 <= q < n:
            raise IndexError(f"Indice de qubit invalide : {q} pour n={n}.")
        if np.asarray(op).shape != (2, 2):
            raise ValueError(f"L'opérateur du qubit {q} doit être 2x2 ; reçu : {np.asarray(op).shape}.")
    out = np.array([[1.0]], dtype=C)
    for q in range(n):
        out = np.kron(out, ops.get(q, I2))
    return out


def embed_block(n: int, K: np.ndarray, first: int) -> np.ndarray:
    """Opérateur 4x4 sur les qubits adjacents first, first+1."""
    if not isinstance(n, int) or n < 2:
        raise ValueError(f"n doit être au moins 2 ; reçu : {n}.")
    if not isinstance(first, int) or not 0 <= first <= n - 2:
        raise IndexError(f"Bloc invalide : first={first}, n={n}.")
    K = np.asarray(K, dtype=C)
    if K.shape != (4, 4):
        raise ValueError(f"K doit être 4x4 ; reçu : {K.shape}.")
    return np.kron(np.kron(np.eye(1 << first, dtype=C), K),
                   np.eye(1 << (n - first - 2), dtype=C))


def controlled(n: int, c: int, t: int, U: np.ndarray) -> np.ndarray:
    if c == t:
        raise ValueError("Le contrôle et la cible doivent être différents.")
    if not (isinstance(c, int) and isinstance(t, int) and 0 <= c < n and 0 <= t < n):
        raise IndexError(f"Indices invalides : c={c}, t={t}, n={n}.")
    if np.asarray(U).shape != (2, 2):
        raise ValueError("U doit être 2x2.")
    return embed(n, {c: P0}) + embed(n, {c: P1, t: U})


@lru_cache(maxsize=None)
def gate(kind: str, n: int, a: int, b: Optional[int] = None) -> np.ndarray:
    """Porte globale en cache (lecture seule)."""
    if kind == "H":
        g = embed(n, {a: H})
    elif kind in ("CX", "CZ"):
        if b is None:
            raise ValueError(f"Une porte {kind} nécessite une cible.")
        g = controlled(n, a, b, X if kind == "CX" else Z)
    else:
        raise ValueError(f"Porte inconnue : {kind}.")
    g.flags.writeable = False
    return g


def conj(rho: np.ndarray, U: np.ndarray) -> np.ndarray:
    return U @ rho @ U.conj().T


def random_density(rng: np.random.Generator, d: int = D) -> np.ndarray:
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    r = A @ A.conj().T
    return r / np.trace(r)


# =============================================================================
# 1. CANAUX DE KRAUS
# =============================================================================
def dephasing_kraus_1q(p: float) -> List[np.ndarray]:
    if not 0.0 <= p <= 0.5:
        raise ValueError(f"p doit être dans [0, 0.5] ; reçu : {p}.")
    return [np.sqrt(1 - p) * I2, np.sqrt(p) * Z]


def depolarizing_kraus_1q(p: float) -> List[np.ndarray]:
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p doit être dans [0, 1] ; reçu : {p}.")
    return [np.sqrt(1 - 0.75 * p) * I2] + [np.sqrt(p / 4) * P for P in (X, Y, Z)]


def amplitude_damping_kraus_1q(p: float) -> List[np.ndarray]:
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p doit être dans [0, 1] ; reçu : {p}.")
    return [np.array([[1, 0], [0, np.sqrt(1 - p)]], dtype=C),
            np.array([[0, np.sqrt(p)], [0, 0]], dtype=C)]


def tensor_kraus(k1: List[np.ndarray], k2: List[np.ndarray]) -> List[np.ndarray]:
    """Bruit indépendant sur deux qubits : Kraus 4x4."""
    return [np.kron(a, b) for a in k1 for b in k2]


def kraus_channel(kraus: Sequence[np.ndarray], *, validate: bool = True
                  ) -> Callable[[np.ndarray], np.ndarray]:
    """rho -> sum K rho K+. Ne suppose pas TP ; ne modifie pas la sortie (cf. Choi)."""
    ks = validate_kraus(kraus) if validate else list(kraus)
    dim = ks[0].shape[1]

    def channel(rho: np.ndarray) -> np.ndarray:
        rho = _as_square_matrix(rho, "rho")
        if rho.shape != (dim, dim):
            raise ValueError(f"rho doit avoir la forme {(dim, dim)} ; reçu : {rho.shape}.")
        out = np.zeros_like(rho)
        for K in ks:
            out += K @ rho @ K.conj().T
        return out

    return channel


def kraus_tp_error(kraus: Sequence[np.ndarray]) -> float:
    """||sum K+K - I||."""
    ks = validate_kraus(kraus)
    dim = ks[0].shape[1]
    return float(np.linalg.norm(sum(K.conj().T @ K for K in ks) - np.eye(dim, dtype=C)))


# =============================================================================
# 2. LINDBLAD ET DÉPHASAGE CORRÉLÉ EXACT
# =============================================================================
def liouvillian(Ls: Sequence[np.ndarray], d: int) -> np.ndarray:
    """Superopérateur (vec ligne) de rho' = sum L rho L+ - 1/2{L+L, rho}. Ls vide -> 0."""
    if not isinstance(d, int) or d < 1:
        raise ValueError(f"d doit être un entier positif ; reçu : {d}.")
    Ls = validate_kraus(Ls, dim=d, name="Ls", allow_empty=True)
    Id = np.eye(d, dtype=C)
    S = np.zeros((d * d, d * d), dtype=C)
    for L in Ls:
        LL = L.conj().T @ L
        S += np.kron(L, L.conj()) - 0.5 * np.kron(LL, Id) - 0.5 * np.kron(Id, LL.T)
    return S


def expm(A: np.ndarray, terms: int = 24) -> np.ndarray:
    """Exponentielle de matrice : mise à l'échelle + Taylor."""
    nrm = max(np.linalg.norm(A, 1), 1e-300)
    s = max(0, int(np.ceil(np.log2(nrm))) + 1)
    B = A / (2 ** s)
    E, term = np.eye(A.shape[0], dtype=C), np.eye(A.shape[0], dtype=C)
    for k in range(1, terms):
        term = term @ B / k
        E = E + term
    for _ in range(s):
        E = E @ E
    return E


def lindblad_channel(Ls: Sequence[np.ndarray], t: float, d: int
                     ) -> Callable[[np.ndarray], np.ndarray]:
    """Canal exp(t L). Les sauts Ls portent le taux ; t est un temps."""
    if not np.isfinite(t) or t < 0.0:
        raise ValueError(f"t doit être fini et >= 0 ; reçu : {t}.")
    S = expm(t * liouvillian(Ls, d))

    def channel(rho: np.ndarray) -> np.ndarray:
        rho = _as_square_matrix(rho, "rho")
        if rho.shape != (d, d):
            raise ValueError(f"rho doit avoir la forme {(d, d)} ; reçu : {rho.shape}.")
        return (S @ rho.reshape(-1)).reshape(d, d)

    return channel


def _check_gamma_c(gamma: float, c: float) -> float:
    if not np.isfinite(gamma) or gamma < 0.0:
        raise ValueError(f"gamma doit être fini et >= 0 ; reçu : {gamma}.")
    if not np.isfinite(c) or abs(c) > 1.0 + REAL_TOL:
        raise ValueError(f"c doit appartenir à [-1, 1] ; reçu : {c}.")
    return float(np.clip(c, -1.0, 1.0))


def correlated_dephasing_jumps(gamma: float, c: float) -> List[np.ndarray]:
    """
    rho' = gamma sum_ij C_ij (Z_i rho Z_j - 1/2 {Z_i Z_j, rho}), C = [[1,c],[c,1]] PSD.
    `gamma` = taux x temps. Les modes de valeur propre nulle sont supprimés.
    """
    c = _check_gamma_c(gamma, c)
    Z1, Z2 = np.kron(Z, I2), np.kron(I2, Z)
    w, U = np.linalg.eigh(np.array([[1.0, c], [c, 1.0]]))
    return [np.sqrt(gamma * w[k]) * (U[0, k] * Z1 + U[1, k] * Z2)
            for k in range(2) if w[k] > REAL_TOL]


def dephasing_multiplier(gamma: float, c: float) -> np.ndarray:
    """rho_xy(t) = M_xy rho_xy, M_xy = exp(-2 gamma d^T C d), d_i = (z_i(y) - z_i(x))/2."""
    c = _check_gamma_c(gamma, c)
    M = np.zeros((D, D))
    for x in range(D):
        for y in range(D):
            d = (ZVAL[y] - ZVAL[x]) / 2.0
            M[x, y] = np.exp(-2.0 * gamma * (d @ d + 2 * c * d[0] * d[1]))
    np.fill_diagonal(M, 1.0)
    return M


def schur_kraus(M: np.ndarray) -> List[np.ndarray]:
    """M PSD, symétrique, M_ii = 1  ->  K_k = diag(sqrt(lam_k) v_k) : canal rho -> M o rho CPTP."""
    M = np.asarray(M, dtype=np.float64)
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError(f"M doit être carrée ; reçu : {M.shape}.")
    if not np.all(np.isfinite(M)):
        raise ValueError("M contient des NaN ou des infinis.")
    if not np.allclose(M, M.T, atol=REAL_TOL):
        raise ValueError("M doit être symétrique.")
    if not np.allclose(np.diag(M), 1.0, atol=REAL_TOL):
        raise ValueError("Un multiplicateur de Schur CPTP doit vérifier M_ii = 1.")
    lam, V = np.linalg.eigh(M)
    if lam.min() < -PSD_TOL:
        raise ValueError(f"Multiplicateur non positif : lambda_min = {lam.min():.3e}.")
    ks = [np.diag(np.sqrt(l) * V[:, k]).astype(C) for k, l in enumerate(lam) if l > REAL_TOL]
    if not ks:
        raise ValueError("Aucun opérateur de Kraus non nul construit.")
    return ks


# =============================================================================
# 3. COMPLÉTION CPTP
# =============================================================================
def complete_kraus(partial: Sequence[np.ndarray], tolerance: float = PSD_TOL
                   ) -> List[np.ndarray]:
    """Ajoute K_res = sqrt(I - sum K+K) si sum K+K <= I ; sinon lève ValueError."""
    partial = validate_kraus(partial, name="partial")
    dim = partial[0].shape[1]
    defect = hermitize(np.eye(dim, dtype=C) - sum(K.conj().T @ K for K in partial))
    w, V = np.linalg.eigh(defect)
    if w.min() < -tolerance:
        raise ValueError(f"Complétion impossible : lambda_min(I - sum K+K) = {w.min():.3e}.")
    K_res = V @ np.diag(np.sqrt(np.clip(w, 0.0, None))) @ V.conj().T
    out = list(partial)
    if np.linalg.norm(K_res) > tolerance:
        out.append(K_res)
    return out


def project_simplex(v: np.ndarray) -> np.ndarray:
    """Projection euclidienne sur {x >= 0, sum x = 1}."""
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    if v.size == 0:
        raise ValueError("Vecteur vide.")
    if not np.all(np.isfinite(v)):
        raise ValueError("Le vecteur contient des NaN ou des infinis.")
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    cond = u * np.arange(1, v.size + 1) > (css - 1.0)
    k = np.nonzero(cond)[0][-1]
    theta = (css[k] - 1.0) / (k + 1.0)
    out = np.maximum(v - theta, 0.0)
    return out / out.sum()


def z_pauli_kraus(probs: np.ndarray, tolerance: float = 1e-10) -> List[np.ndarray]:
    """sum_s p_s Z^s rho Z^s ; exige p_s >= 0 et sum p_s = 1 (ordre 00,01,10,11)."""
    probs = np.asarray(probs, dtype=np.float64).reshape(-1)
    if probs.shape != (4,):
        raise ValueError(f"probs doit contenir 4 valeurs ; reçu : {probs.shape}.")
    if not np.all(np.isfinite(probs)):
        raise ValueError("probs contient des NaN ou des infinis.")
    if probs.min() < -tolerance:
        raise ValueError(f"Probabilité négative : {probs.min():.3e} (non CP).")
    if abs(probs.sum() - 1.0) > tolerance:
        raise ValueError(f"Les probabilités doivent sommer à 1 ; somme = {probs.sum():.12f}.")
    probs = np.clip(probs, 0.0, None)
    probs /= probs.sum()
    return [np.sqrt(p) * ZSTR[s] for p, s in zip(probs, ZS_ORDER) if p > tolerance]


# =============================================================================
# 4. DUALITÉ DE CHOI — ordre FIXÉ (sortie, référence)
# =============================================================================
def choi_state(channel: Callable[[np.ndarray], np.ndarray], d: int = D) -> np.ndarray:
    """J = (1/d) sum_ij Lambda(E_ij) (x) E_ij  (sortie d'abord, référence ensuite)."""
    if not isinstance(d, int) or d < 1:
        raise ValueError(f"d doit être un entier positif ; reçu : {d}.")
    J = np.zeros((d * d, d * d), dtype=C)
    for i in range(d):
        for j in range(d):
            E = np.zeros((d, d), dtype=C)
            E[i, j] = 1.0
            J += np.kron(channel(E), E)
    return J / d


def choi_trace_preservation_error(J: np.ndarray, d: int = D) -> float:
    """Tr_sortie(J) doit valoir I_réf / d."""
    J = np.asarray(J, dtype=C)
    if J.shape != (d * d, d * d):
        raise ValueError(f"J doit avoir la forme {(d * d, d * d)} ; reçu : {J.shape}.")
    ptr = np.einsum("aiaj->ij", J.reshape(d, d, d, d))
    return float(np.linalg.norm(ptr - np.eye(d, dtype=C) / d))


def choi_report(J: np.ndarray, d: int = D) -> Tuple[float, float]:
    """(plus petite valeur propre, erreur TP)."""
    J = np.asarray(J, dtype=C)
    if J.shape != (d * d, d * d):
        raise ValueError(f"J doit avoir la forme {(d * d, d * d)} ; reçu : {J.shape}.")
    return float(np.linalg.eigvalsh(hermitize(J)).min()), choi_trace_preservation_error(J, d)


def kraus_from_choi(J: np.ndarray, d: int = D, eigenvalue_tolerance: float = 1e-13
                    ) -> List[np.ndarray]:
    """Kraus depuis Choi (sortie, réf) : K = sqrt(d lam) reshape(v), sans transposition."""
    J = np.asarray(J, dtype=C)
    if J.shape != (d * d, d * d):
        raise ValueError(f"J doit avoir la forme {(d * d, d * d)} ; reçu : {J.shape}.")
    w, V = np.linalg.eigh(hermitize(J))
    if w.min() < -PSD_TOL:
        raise ValueError(f"Choi non positif : lambda_min = {w.min():.3e}.")
    ks = [np.sqrt(d * l) * V[:, k].reshape(d, d) for k, l in enumerate(w) if l > eigenvalue_tolerance]
    if not ks:
        raise ValueError("Aucun opérateur de Kraus reconstruit.")
    return ks


def pauli_weights(J: np.ndarray) -> np.ndarray:
    """p_k = <Bell_k|J|Bell_k>, Bell_k = (P_k (x) I)|Phi>. J : 16x16."""
    J = np.asarray(J, dtype=C)
    if J.shape != (16, 16):
        raise ValueError(f"J doit être 16x16 ; reçu : {J.shape}.")
    return np.array([np.real((P.reshape(-1) / 2).conj() @ J @ (P.reshape(-1) / 2)) for P in PAULI2])


def pauli_twirl(channel: Callable[[np.ndarray], np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    return lambda rho: sum(P.conj().T @ channel(P @ rho @ P.conj().T) @ P for P in PAULI2) / len(PAULI2)


def entanglement_fidelity_from_choi(J: np.ndarray) -> float:
    return float(np.real(PHI.conj() @ J @ PHI))


def average_fidelity(f_e: float, d: int = D) -> float:
    return (d * f_e + 1.0) / (d + 1.0)


# =============================================================================
# 5. PROTOCOLE DE TÉLÉPORTATION (mesure différée)
# =============================================================================
def run_protocol(rho: np.ndarray, n: int, bob_kraus: Optional[Sequence[np.ndarray]] = None
                 ) -> np.ndarray:
    """
    EPR (2,4),(3,5) -> bruit sur Bob (Kraus 4x4 sur 4,5) -> base de Bell d'Alice
    -> corrections X^{m_a}, Z^{m_c} contrôlées -> trace des qubits 0..3.
    n=6 : sortie = Bob. n=8 : sortie = (Bob, référence).
    """
    if not isinstance(n, int) or n < 6:
        raise ValueError(f"Le protocole nécessite au moins 6 qubits ; reçu : {n}.")
    dim = 1 << n
    rho = np.asarray(rho, dtype=C)
    if rho.shape != (dim, dim):
        raise ValueError(f"rho doit avoir la forme {(dim, dim)} ; reçu : {rho.shape}.")
    if hermiticity_error(rho) > TRACE_TOL or trace_error(rho) > TRACE_TOL:
        raise ValueError("rho initiale non hermitienne ou non normalisée.")
    if bob_kraus is not None:
        bob_kraus = validate_kraus(bob_kraus, dim=4, name="bob_kraus")
        if kraus_tp_error(bob_kraus) > 1e-9:
            raise ValueError(f"bob_kraus doit définir un canal TP ; erreur = {kraus_tp_error(bob_kraus):.3e}.")

    for a, b in ((2, 4), (3, 5)):
        rho = conj(rho, gate("H", n, a))
        rho = conj(rho, gate("CX", n, a, b))
    if bob_kraus is not None:
        rho = sum(conj(rho, embed_block(n, K, 4)) for K in bob_kraus)
    for c, a in ((0, 2), (1, 3)):
        rho = conj(rho, gate("CX", n, c, a))
        rho = conj(rho, gate("H", n, c))
    for c, a, b in ((0, 2, 4), (1, 3, 5)):
        rho = conj(rho, gate("CX", n, a, b))
        rho = conj(rho, gate("CZ", n, c, b))

    dA = 1 << 4
    out = np.einsum("iaib->ab", rho.reshape(dA, dim // dA, dA, dim // dA))
    if abs(np.trace(out) - 1.0) > TRACE_TOL:
        raise FloatingPointError(f"Trace de sortie = {np.trace(out)} (attendu 1).")
    return hermitize(out)


def teleport_state(psi_in: np.ndarray, bob_kraus: Optional[Sequence[np.ndarray]] = None
                   ) -> np.ndarray:
    psi_in = np.asarray(psi_in, dtype=C).reshape(-1)
    if psi_in.shape != (D,):
        raise ValueError(f"psi_in doit contenir {D} amplitudes ; reçu : {psi_in.shape}.")
    if not np.all(np.isfinite(psi_in)):
        raise ValueError("psi_in contient des NaN ou des infinis.")
    if not np.isclose(np.linalg.norm(psi_in), 1.0, atol=TRACE_TOL):
        raise ValueError(f"psi_in non normalisé ; norme = {np.linalg.norm(psi_in):.12f}.")
    anc = np.zeros(16, dtype=C)
    anc[0] = 1.0
    psi = np.kron(psi_in, anc)
    return run_protocol(np.outer(psi, psi.conj()), 6, bob_kraus)


def fidelity_state(psi_in: np.ndarray, bob_kraus: Optional[Sequence[np.ndarray]] = None) -> float:
    psi_in = np.asarray(psi_in, dtype=C).reshape(D)
    rho_out = teleport_state(psi_in, bob_kraus)
    return float(np.clip(np.real(psi_in.conj() @ rho_out @ psi_in), 0.0, 1.0))


def teleport_choi(bob_kraus: Optional[Sequence[np.ndarray]] = None) -> np.ndarray:
    """Choi du canal effectif, ordre (Bob, référence) = (sortie, référence)."""
    n = 8
    v = np.zeros(1 << n, dtype=C)
    v[0] = 1.0
    rho = np.outer(v, v.conj())
    for r_, i_ in ((6, 0), (7, 1)):
        rho = conj(rho, gate("H", n, r_))
        rho = conj(rho, gate("CX", n, r_, i_))
    return run_protocol(rho, n, bob_kraus)


def direct_fidelity(psi: np.ndarray, kraus: Sequence[np.ndarray]) -> float:
    psi = np.asarray(psi, dtype=C).reshape(D)
    return float(sum(abs(psi.conj() @ K @ psi) ** 2 for K in validate_kraus(kraus)))


# =============================================================================
# 6. CORRÉLATION CRITIQUE DU MODÈLE NAÏF
# =============================================================================
def naive_probs(p: float, c: float, strict: bool = False) -> np.ndarray:
    """
    Deux erreurs Z de marginale p et corrélation de Pearson c (ordre 00,01,10,11) :
    p00 = (1-p)^2 + c p(1-p), p01 = p10 = p(1-p)(1-c), p11 = p^2 + c p(1-p).
    strict=False : renvoie les valeurs brutes (éventuellement négatives) pour pouvoir
    étudier la frontière ; strict=True : lève ValueError si une probabilité est < 0.
    """
    if not np.isfinite(p) or not 0.0 <= p <= 1.0:
        raise ValueError(f"p doit appartenir à [0, 1] ; reçu : {p}.")
    if not np.isfinite(c) or not -1.0 <= c <= 1.0:
        raise ValueError(f"c doit appartenir à [-1, 1] ; reçu : {c}.")
    q = p * (1.0 - p)
    probs = np.array([(1 - p) ** 2 + c * q, q * (1 - c), q * (1 - c), p * p + c * q])
    if strict and probs.min() < -PSD_TOL:
        raise ValueError(f"Probabilité négative : {probs.min():.3e} (c sous la borne critique).")
    return probs


def naive_choi(p: float, c: float) -> np.ndarray:
    J = np.zeros((D * D, D * D), dtype=C)
    for w, s in zip(naive_probs(p, c), ZS_ORDER):
        b = ZSTR[s].reshape(-1) / 2
        J += w * np.outer(b, b.conj())
    return J


def critical_correlation(p: float) -> Tuple[float, str]:
    """
    Plus petit c admissible : max(-1, -p/(1-p), -(1-p)/p) pour 0 < p < 1.
    Renvoie (c_min, borne active) ; p <= 1/2 -> p11, p >= 1/2 -> p00 (ou -1 à p = 1/2).
    """
    if not np.isfinite(p) or not 0.0 <= p <= 1.0:
        raise ValueError(f"p doit appartenir à [0, 1] ; reçu : {p}.")
    if p in (0.0, 1.0):
        return -1.0, "aucune (variance nulle)"
    lo11, lo00 = -p / (1 - p), -(1 - p) / p
    c_min = max(-1.0, lo11, lo00)
    if c_min == -1.0:
        return c_min, "|c| <= 1"
    return c_min, ("p11" if lo11 >= lo00 else "p00")


def critical_correlation_numeric(p: float, tol: float = 1e-10) -> float:
    """Bissection sur la positivité du Choi du modèle naïf (indépendante de la formule)."""
    ok = lambda c: np.linalg.eigvalsh(naive_choi(p, c)).min() >= -1e-14
    lo, hi = -1.0, 0.0
    if ok(lo):
        return lo
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi


# =============================================================================
# 7. VÉRIFICATIONS CROISÉES
# =============================================================================
RESULTS: List[bool] = []


def check(name: str, err: float, tol: float = 1e-9) -> None:
    ok = bool(err < tol)
    RESULTS.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:<64} erreur = {err:.2e}")


def raises(exc, fn, *args, **kwargs) -> float:
    """0.0 si fn lève exc (comportement attendu), 1.0 sinon."""
    try:
        fn(*args, **kwargs)
    except exc:
        return 0.0
    return 1.0


def swap_choi_order(J: np.ndarray, d: int) -> np.ndarray:
    """(sortie, réf) <-> (réf, sortie)."""
    return J.reshape(d, d, d, d).transpose(1, 0, 3, 2).reshape(d * d, d * d)


def main() -> int:
    rng = np.random.default_rng(12345)
    gamma, c_demo = 0.5, 0.6
    p1 = 0.5 * (1 - np.exp(-2 * gamma))
    seuil = 2.0 / (D + 1)
    bell = np.array([1, 0, 0, 1], dtype=C) / np.sqrt(2)

    print("=" * 80)
    print(" TÉLÉPORTATION 2 QUBITS : CPTP, LINDBLAD, CHOI, CORRÉLATION, DFS (version durcie)")
    print("=" * 80)

    # --- A. Protocole sans bruit ---------------------------------------------
    print("\nA. Protocole sans bruit")
    v = rng.normal(size=D) + 1j * rng.normal(size=D)
    v /= np.linalg.norm(v)
    check("F = 1 (état de Bell)", abs(fidelity_state(bell) - 1))
    check("F = 1 (état aléatoire)", abs(fidelity_state(v) - 1))

    # --- B. Lindblad vs Kraus ---------------------------------------------------
    print("\nB. Lindblad numérique vs Kraus exact")
    rho1 = validate_density_matrix(random_density(rng, 2))
    t, g = 0.7, 0.9
    lind = lindblad_channel([np.sqrt(g) * Z], t, 2)
    kr = kraus_channel(dephasing_kraus_1q(0.5 * (1 - np.exp(-2 * g * t))))
    check("déphasage 1 qubit : p = (1 - e^{-2 g t})/2", np.linalg.norm(lind(rho1) - kr(rho1)))
    lind = lindblad_channel([np.sqrt(g) * SM], t, 2)
    kr = kraus_channel(amplitude_damping_kraus_1q(1 - np.exp(-g * t)))
    check("amortissement d'amplitude : p = 1 - e^{-g t}", np.linalg.norm(lind(rho1) - kr(rho1)))
    rho2 = validate_density_matrix(random_density(rng))
    for c in (0.0, 0.6, 1.0, -0.4):
        lind = lindblad_channel(correlated_dephasing_jumps(gamma, c), 1.0, D)
        kr = kraus_channel(schur_kraus(dephasing_multiplier(gamma, c)))
        check(f"déphasage corrélé c={c:+.1f} : Lindblad = Schur/Kraus",
              np.linalg.norm(lind(rho2) - kr(rho2)))
    lind0 = lindblad_channel(correlated_dephasing_jumps(0.0, 0.3), 1.0, D)
    check("gamma = 0 : canal identité (sauts vides admis)", np.linalg.norm(lind0(rho2) - rho2))

    # --- C. CPTP et complétion ---------------------------------------------------
    print("\nC. CPTP et complétion")
    for c in (0.0, 0.6, 1.0, -1.0):
        K = schur_kraus(dephasing_multiplier(gamma, c))
        lam_min, tp = choi_report(choi_state(kraus_channel(K)))
        check(f"c={c:+.1f} : TP des Kraus (somme K+K = I)", kraus_tp_error(K))
        check(f"c={c:+.1f} : Choi CP (lambda_min >= 0) et TP", max(0.0, -lam_min) + tp)
    probs = naive_probs(p1, 0.3, strict=True)
    jumps = [np.sqrt(probs[i]) * ZSTR[s] for i, s in enumerate(ZS_ORDER) if s != (0, 0)]
    comp = complete_kraus(jumps)
    ref = z_pauli_kraus(probs)
    check("complétion : sauts + K_res = canal de phases corrélées",
          np.linalg.norm(kraus_channel(comp)(rho2) - kraus_channel(ref)(rho2)))
    check("complétion : résultat TP", kraus_tp_error(comp))

    # --- D. Dualité de Choi --------------------------------------------------------
    print("\nD. Dualité de Choi (ordre sortie, référence)")
    K_corr = schur_kraus(dephasing_multiplier(gamma, c_demo))
    N = kraus_channel(K_corr)
    J = choi_state(N)
    K_back = kraus_from_choi(J)
    J_back = choi_state(kraus_channel(K_back))
    check("Choi hermitien", hermiticity_error(J))
    check("Kraus -> Choi -> Kraus : action conservée",
          np.linalg.norm(kraus_channel(K_back)(rho2) - N(rho2)))
    check("Kraus -> Choi -> Kraus : Choi conservé", np.linalg.norm(J_back - J))
    lam_b, tp_b = choi_report(J_back)
    check("Choi reconstruit : CP et TP", max(0.0, -lam_b) + tp_b)

    print("\nD2. Canal non symétrique (amortissement d'amplitude, 1 qubit)")
    N_ad1 = kraus_channel(amplitude_damping_kraus_1q(0.3))
    J_ad1 = choi_state(N_ad1, d=2)
    rho_ad = validate_density_matrix(random_density(rng, 2))
    lam_a, tp_a = choi_report(J_ad1, d=2)
    check("Choi (amortissement) : CP et TP", max(0.0, -lam_a) + tp_a)
    check("Choi -> Kraus conserve l'action (ordre sortie, réf)",
          np.linalg.norm(kraus_channel(kraus_from_choi(J_ad1, d=2))(rho_ad) - N_ad1(rho_ad)))
    wrong = np.linalg.norm(kraus_channel(kraus_from_choi(swap_choi_order(J_ad1, 2), d=2))(rho_ad)
                           - N_ad1(rho_ad))
    check("le test détecte une inversion (réf, sortie)", 0.0 if wrong > 1e-3 else 1.0)
    print(f"      écart si l'ordre était inversé : {wrong:.3f}")

    # --- E. Téléportation sous bruit corrélé -----------------------------------------
    print(f"\nE. Téléportation sous bruit corrélé (c = {c_demo:.1f}, gamma = {gamma:.2f})")
    J_tele = teleport_choi(K_corr)
    J_twirl = choi_state(pauli_twirl(N))
    check("Choi(téléportation) = Choi(twirl de Pauli du bruit)", np.linalg.norm(J_tele - J_twirl))
    M = dephasing_multiplier(gamma, c_demo)
    f_e = entanglement_fidelity_from_choi(J_tele)
    check("F_e (protocole) = F_e (Choi du bruit)", abs(f_e - entanglement_fidelity_from_choi(J)))
    check("F_e = (1/16) sum_xy M_xy (formule analytique)", abs(f_e - M.sum() / 16))
    w = pauli_weights(J_tele)
    check("poids de Pauli hors chaînes Z = 0", np.abs(np.delete(w, [0, 3, 12, 15])).max())
    check("F_e = poids de l'identité p_00", abs(f_e - w[0]))
    print(f"      F_e = {f_e:.4f} | F_moy = {average_fidelity(f_e):.4f} | seuil classique moyen = {seuil:.3f}")

    print("\nE2. Amortissement d'amplitude sur Bob (canal non auto-dual, 2 qubits)")
    k_ad = tensor_kraus(amplitude_damping_kraus_1q(0.3), amplitude_damping_kraus_1q(0.3))
    N_ad = kraus_channel(k_ad)
    J_ad = choi_state(N_ad)
    lam_ad, tp_ad = choi_report(J_ad)
    check("Choi(téléportation) = Choi(twirl) (amortissement)",
          np.linalg.norm(teleport_choi(k_ad) - choi_state(pauli_twirl(N_ad))))
    check("Kraus -> Choi -> Kraus sur canal non symétrique",
          np.linalg.norm(kraus_channel(kraus_from_choi(J_ad))(rho2) - N_ad(rho2)))
    check("Choi(amortissement, 2 qubits) : CP et TP", max(0.0, -lam_ad) + tp_ad)

    # --- F. Secteurs Z(x)Z --------------------------------------------------------------
    print("\nF. Secteurs de parité Z(x)Z  (pair = {00,11}, impair = {01,10})")
    ZZ = np.kron(Z, Z)
    check("symétrie : N(ZZ rho ZZ) = ZZ N(rho) ZZ", np.linalg.norm(N(ZZ @ rho2 @ ZZ) - ZZ @ N(rho2) @ ZZ))
    check("populations conservées (diag N(rho) = diag rho)", np.linalg.norm(np.diag(N(rho2)) - np.diag(rho2)))
    print(f"      facteurs de décohérence M (c = {c_demo:.1f}, gamma = {gamma:.2f}) :")
    print(f"        pair-pair   (00,11)           : {M[0, 3]:.4f}")
    print(f"        impair-impair (01,10)         : {M[1, 2]:.4f}")
    print(f"        pair-impair (00,01 ; 00,10 ; 11,01 ; 11,10) : "
          f"{M[0, 1]:.4f}, {M[0, 2]:.4f}, {M[3, 1]:.4f}, {M[3, 2]:.4f}")
    check("c=1 : cohérence impair-impair intacte (DFS)", abs(dephasing_multiplier(gamma, 1.0)[1, 2] - 1.0))

    # --- G. Corrélation critique -----------------------------------------------------------
    print("\nG. Corrélation critique du modèle naïf (borne générale)")
    for p in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
        c_th, active = critical_correlation(p)
        c_num = critical_correlation_numeric(p)
        check(f"p={p:.2f} : c_min = {c_th:+.4f} (borne : {active}) = bissection du Choi",
              abs(c_num - c_th), 1e-8)
        check(f"p={p:.2f} : probabilités >= 0 à la frontière",
              max(0.0, -naive_probs(p, c_th).min()), 1e-12)
    p_bad, c_bad = 0.1, -0.3
    raw = naive_probs(p_bad, c_bad)
    check(f"c={c_bad} < c* : modèle naïf refusé (strict)", raises(ValueError, naive_probs, p_bad, c_bad, True))
    check(f"c={c_bad} < c* : z_pauli_kraus refuse", raises(ValueError, z_pauli_kraus, raw))
    fixed = project_simplex(raw)
    lam_fix, tp_fix = choi_report(choi_state(kraus_channel(z_pauli_kraus(fixed))))
    check("après projection sur le simplexe : CPTP", max(0.0, -lam_fix) + tp_fix)
    print(f"      p_naïf = {np.round(raw, 4)}  ->  p_complété = {np.round(fixed, 4)}")

    # --- H. DFS -------------------------------------------------------------------------------
    print("\nH. Encodage DFS {|01>,|10>} (gamma = %.2f)" % gamma)
    dfs = np.array([0, 1, 1, 0], dtype=C) / np.sqrt(2)
    print(f"      {'c':>5} | {'direct DFS':>10} {'direct Bell':>11} | {'télép. DFS':>10} {'télép. Bell':>11} | "
          f"{'p00+p11':>8} | c_eff")
    for c in (0.0, 0.5, 0.9, 1.0):
        Kc = schur_kraus(dephasing_multiplier(gamma, c))
        Mc = dephasing_multiplier(gamma, c)
        d_dfs, d_bell = direct_fidelity(dfs, Kc), direct_fidelity(bell, Kc)
        t_dfs, t_bell = fidelity_state(dfs, Kc), fidelity_state(bell, Kc)
        wz = pauli_weights(choi_state(kraus_channel(Kc)))[[0, 3, 12, 15]]  # 00,01,10,11
        m1, m2 = wz[2] + wz[3], wz[1] + wz[3]
        den = np.sqrt(m1 * (1 - m1) * m2 * (1 - m2))
        c_eff = (wz[3] - m1 * m2) / den if den > 1e-12 else 0.0
        check(f"c={c:.1f} : direct DFS = (1 + M_01,10)/2", abs(d_dfs - (1 + Mc[1, 2]) / 2))
        check(f"c={c:.1f} : direct Bell = (1 + M_00,11)/2", abs(d_bell - (1 + Mc[0, 3]) / 2))
        check(f"c={c:.1f} : téléportée (DFS) = (Bell) = p00 + p11",
              max(abs(t_dfs - t_bell), abs(t_dfs - (wz[0] + wz[3]))))
        print(f"      {c:5.1f} | {d_dfs:10.4f} {d_bell:11.4f} | {t_dfs:10.4f} {t_bell:11.4f} | "
              f"{wz[0] + wz[3]:8.4f} | {c_eff:+.4f}")

    # --- I. Rejet des entrées invalides --------------------------------------------------------
    print("\nI. Rejet des entrées invalides (erreur levée = comportement attendu)")
    ident4 = np.eye(4, dtype=C)
    cases = [
        ("embed : indice de qubit hors registre", IndexError, embed, 6, {7: X}),
        ("controlled : contrôle = cible", ValueError, controlled, 6, 2, 2, X),
        ("gate : porte inconnue", ValueError, gate, "FOO", 6, 0),
        ("gate : CX sans cible", ValueError, gate, "CX", 6, 0),
        ("kraus_channel : ensemble vide", ValueError, kraus_channel, []),
        ("complete_kraus : ensemble vide", ValueError, complete_kraus, []),
        ("complete_kraus : sum K+K > I", ValueError, complete_kraus, [np.sqrt(2) * ident4]),
        ("z_pauli_kraus : somme != 1", ValueError, z_pauli_kraus, [0.5, 0.5, 0.5, 0.5]),
        ("z_pauli_kraus : probabilité négative", ValueError, z_pauli_kraus, [-0.1, 0.5, 0.3, 0.3]),
        ("schur_kraus : diagonale != 1", ValueError, schur_kraus, 2 * np.eye(4)),
        ("dephasing_kraus_1q : p hors bornes", ValueError, dephasing_kraus_1q, 0.7),
        ("correlated_dephasing_jumps : |c| > 1", ValueError, correlated_dephasing_jumps, 0.5, 1.5),
        ("teleport_state : état non normalisé", ValueError, teleport_state, np.ones(4, dtype=C)),
        ("run_protocol : moins de 6 qubits", ValueError, run_protocol, np.eye(16, dtype=C) / 16, 4),
        ("run_protocol : bruit de Bob non TP", ValueError, teleport_state, bell, [0.5 * ident4]),
        ("choi_report : mauvaise forme", ValueError, choi_report, np.eye(5, dtype=C)),
        ("validate_density_matrix : trace != 1", ValueError, validate_density_matrix, 2 * np.eye(2, dtype=C)),
    ]
    for name, exc, fn, *args in cases:
        check(name, raises(exc, fn, *args))

    print("\n" + "=" * 80)
    print(f" Vérifications : {sum(RESULTS)}/{len(RESULTS)} réussies")
    if not all(RESULTS):
        print(f" ATTENTION : {len(RESULTS) - sum(RESULTS)} vérification(s) en échec.")
    print("=" * 80)
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
