
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
PANTHEON QUANTIQUE
Prototype 01 — Immersion de phase pré-transfert (IPPT)

Objet :
Étudier numériquement si la préparation préalable d'une référence
de phase au point B peut réduire l'erreur de réception d'un état
quantique initialement défini au point A.

Modèle :
    A : état quantique source
    B : référence de phase préparée
    delta : décalage de phase résiduel
    eta : facteur de cohérence (déphasage)

Ce modèle représente un canal quantique simplifié.

IMPORTANT :
- Ce n'est pas un protocole expérimental de téléportation.
- Il ne simule pas le transfert de matière.
- Il ne démontre pas une continuité d'identité.
- Il teste uniquement l'effet d'une compensation de phase
  préalable sur la fidélité d'un état de qubit.

Dépendance :
    numpy
"""

from __future__ import annotations

import argparse
import math
import sys

import numpy as np


NOM = "IPPT — Immersion de phase pré-transfert"
VERSION = "0.1.0"


def densite_qubit(bloch: np.ndarray) -> np.ndarray:
    """Construit la matrice densité d'un qubit à partir de son vecteur de Bloch."""

    x, y, z = bloch

    return 0.5 * np.array(
        [
            [1.0 + z, x - 1j * y],
            [x + 1j * y, 1.0 - z],
        ],
        dtype=complex,
    )


def etat_bloch_aleatoire(rng: np.random.Generator) -> np.ndarray:
    """Génère un état pur uniformément réparti sur la sphère de Bloch."""

    z = rng.uniform(-1.0, 1.0)
    phi = rng.uniform(0.0, 2.0 * math.pi)

    rayon = math.sqrt(max(0.0, 1.0 - z * z))

    return np.array(
        [
            rayon * math.cos(phi),
            rayon * math.sin(phi),
            z,
        ],
        dtype=float,
    )


def canal_reception(
    rho: np.ndarray,
    phase_residuelle: float,
    coherence: float,
) -> np.ndarray:
    """
    Applique un déphasage résiduel et une perte de cohérence.

    phase_residuelle :
        Différence entre la phase du canal et la compensation
        préparée au point B.

    coherence :
        Facteur eta compris entre 0 et 1.
        eta = 1 : aucune perte de cohérence.
        eta = 0 : cohérences transversales entièrement supprimées.
    """

    if not 0.0 <= coherence <= 1.0:
        raise ValueError("La cohérence doit être comprise entre 0 et 1.")

    bloch_x = float(np.real(rho[0, 1] + rho[1, 0]))
    bloch_y = float(np.real(1j * (rho[0, 1] - rho[1, 0])))
    bloch_z = float(np.real(rho[0, 0] - rho[1, 1]))

    cos_phi = math.cos(phase_residuelle)
    sin_phi = math.sin(phase_residuelle)

    x_recu = coherence * (
        bloch_x * cos_phi - bloch_y * sin_phi
    )

    y_recu = coherence * (
        bloch_x * sin_phi + bloch_y * cos_phi
    )

    z_recu = bloch_z

    return densite_qubit(
        np.array([x_recu, y_recu, z_recu], dtype=float)
    )


def fidelite_etat_pur(
    rho_source: np.ndarray,
    rho_recu: np.ndarray,
) -> float:
    """
    Fidélité entre un état pur source et un état reçu.

    Pour un état source pur :
        F = Tr(rho_source * rho_recu)
    """

    valeur = np.trace(rho_source @ rho_recu)

    return float(np.clip(np.real(valeur), 0.0, 1.0))


def simuler_condition(
    phase_erreur: float,
    phase_preparee: float,
    coherence: float,
    nombre_etats: int,
    graine: int,
) -> dict:
    """Évalue la fidélité moyenne d'un ensemble d'états."""

    rng = np.random.default_rng(graine)

    phase_residuelle = phase_erreur - phase_preparee

    fidelites = []

    for _ in range(nombre_etats):
        bloch = etat_bloch_aleatoire(rng)
        rho_source = densite_qubit(bloch)

        rho_recu = canal_reception(
            rho_source,
            phase_residuelle,
            coherence,
        )

        fidelites.append(
            fidelite_etat_pur(rho_source, rho_recu)
        )

    moyenne = float(np.mean(fidelites))

    # Résultat analytique pour une distribution uniforme
    # d'états purs sur la sphère de Bloch.
    theorique = (
        2.0 / 3.0
        + coherence * math.cos(phase_residuelle) / 3.0
    )

    return {
        "phase_residuelle_deg": math.degrees(phase_residuelle),
        "fidelite_moyenne": moyenne,
        "fidelite_theorique": theorique,
        "ecart_simulation": abs(moyenne - theorique),
    }


def afficher_resultat(nom: str, resultat: dict) -> None:
    print(f"\n{nom}")
    print("-" * 52)
    print(
        "Phase résiduelle : "
        f"{resultat['phase_residuelle_deg']:.4f} degrés"
    )
    print(
        "Fidélité simulée : "
        f"{resultat['fidelite_moyenne']:.6f}"
    )
    print(
        "Fidélité théorique : "
        f"{resultat['fidelite_theorique']:.6f}"
    )
    print(
        "Écart numérique : "
        f"{resultat['ecart_simulation']:.6f}"
    )


def verifier_modele() -> None:
    """Vérifications numériques élémentaires."""

    rho = densite_qubit(np.array([1.0, 0.0, 0.0]))

    recu = canal_reception(
        rho,
        phase_residuelle=0.0,
        coherence=1.0,
    )

    assert np.allclose(rho, recu)

    fidelite = fidelite_etat_pur(rho, recu)
    assert math.isclose(fidelite, 1.0, abs_tol=1e-10)

    valeurs = np.linalg.eigvalsh(recu)

    assert np.min(valeurs) >= -1e-10
    assert math.isclose(
        float(np.trace(recu).real),
        1.0,
        abs_tol=1e-10,
    )

    print("Vérifications internes : PASS")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=NOM
    )

    parser.add_argument(
        "--phase-error-deg",
        type=float,
        default=30.0,
        help="Décalage de phase du canal en degrés.",
    )

    parser.add_argument(
        "--prepared-phase-deg",
        type=float,
        default=None,
        help=(
            "Phase préparée au point B. "
            "Par défaut : compensation idéale du décalage."
        ),
    )

    parser.add_argument(
        "--coherence",
        type=float,
        default=0.95,
        help="Facteur de cohérence entre 0 et 1.",
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=10000,
        help="Nombre d'états quantiques simulés.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Graine aléatoire reproductible.",
    )

    parser.add_argument(
        "--test",
        action="store_true",
        help="Exécute les vérifications internes.",
    )

    args = parser.parse_args(argv)

    if args.samples < 1:
        parser.error("--samples doit être supérieur à zéro.")

    if not 0.0 <= args.coherence <= 1.0:
        parser.error("--coherence doit être compris entre 0 et 1.")

    phase_erreur = math.radians(args.phase_error_deg)

    if args.prepared_phase_deg is None:
        phase_preparee = phase_erreur
    else:
        phase_preparee = math.radians(
            args.prepared_phase_deg
        )

    print("=" * 58)
    print(NOM)
    print(f"Version : {VERSION}")
    print("=" * 58)

    if args.test:
        verifier_modele()

    # Condition 1 : aucune préparation de phase au point B.
    sans_preparation = simuler_condition(
        phase_erreur=phase_erreur,
        phase_preparee=0.0,
        coherence=args.coherence,
        nombre_etats=args.samples,
        graine=args.seed,
    )

    # Condition 2 : préparation préalable de la phase au point B.
    avec_preparation = simuler_condition(
        phase_erreur=phase_erreur,
        phase_preparee=phase_preparee,
        coherence=args.coherence,
        nombre_etats=args.samples,
        graine=args.seed,
    )

    afficher_resultat(
        "CONDITION A — Sans préparation préalable",
        sans_preparation,
    )

    afficher_resultat(
        "CONDITION B — Avec préparation préalable",
        avec_preparation,
    )

    gain = (
        avec_preparation["fidelite_theorique"]
        - sans_preparation["fidelite_theorique"]
    )

    print("\nCOMPARAISON")
    print("-" * 52)
    print(f"Gain théorique de fidélité : {gain:+.6f}")

    print("\nINTERPRÉTATION")
    print("-" * 52)

    if gain > 1e-10:
        print(
            "La compensation préalable réduit l'erreur de phase "
            "dans ce modèle."
        )
    elif gain < -1e-10:
        print(
            "La préparation choisie augmente l'erreur de phase "
            "dans ce modèle."
        )
    else:
        print(
            "Aucun gain de fidélité n'est prédit dans ces conditions."
        )

    print(
        "\nLimite : ce résultat concerne un canal de qubit simplifié, "
        "pas une téléportation physique complète."
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
