# Panthéon Quantique - Laboratoire Virtuel

🔗 [https://github.com/berryberryship-debug/Pantheon-Quantique](https://github.com/berryberryship-debug/Pantheon-Quantique)

Ce dépôt contient une collection de simulations de mécanique quantique computationnelle développées en Python. Le projet explore l'évolution des systèmes ouverts (décohérence) et les protocoles de communication quantique (téléportation), avec une approche rigoureuse basée sur l'algèbre linéaire (NumPy) et la validation par tests de régression.

## 🌍 Une Architecture Multi-Environnements

Ce projet a la particularité d'avoir été développé et exécuté sur deux plateformes distinctes, illustrant une grande flexibilité d'adaptation :

1. **Termux (Android - Smartphone)** : Le berceau du projet. C'est dans cet environnement ultra-contraint que l'architecture "Négantropique" a été pensée (gestion de la dissipation, bus de signaux, systèmes distribués).
2. **Visual Studio Code (Windows - Laptop)** : L'environnement de déploiement final pour les simulations de ce dépôt. VS Code a permis d'exploiter toute la puissance du CPU pour faire tourner des matrices complexes (jusqu'à 64x64) et de générer les visualisations graphiques via la bibliothèque `turtle`.

## 🚀 Mise à jour Industrielle du Module de Téléportation

Le script `teleportation.py` a récemment fait l'objet d'une refonte majeure pour atteindre des standards de production ("Industrial Grade") :
- **Accélération x1000** : Le Monte-Carlo des états de Haar est désormais vectorisé via la matrice de Choi, éliminant les boucles Python lentes.
- **Robustesse** : Typage strict (`numpy.typing`), validation des entrées (rejet des matrices non-PSD, dimensions incorrectes) et gestion des erreurs.
- **Interface Pro** : Support natif des arguments CLI (`--gamma`, `--correlation`, `--samples`, `--json`) pour une intégration facile dans des pipelines de données.

## 📊 Résultats Scientifiques Détaillés

### 1. Décohérence d'un Qubit (`qubit_visuel.py`)
Effondrement du vecteur de Bloch vers le centre de sphère, illustrant la perte d'information quantique due à l'environnement.

| Temps (s) | Pureté | État Physique |
| :---: | :---: | :--- |
| 0.0 | 1.000 | État pur (superposition parfaite) |
| 0.6 | 0.942 | Début de décohérence |
| 1.2 | 0.887 | Perte d'information quantique |
| 2.0 | 0.819 | Régime de dissipation avancé |
| 3.0 | 0.741 | État presque classique |
| Fin | 0.050 | Effondrement total (mélange statistique) |

### 2. Qutrit à 3 niveaux (`pantheon.py`)
Évolution d'un système SU(3) sous l'équation maîtresse de Lindblad avec les matrices de Gell-Mann.

| Tick | Pureté du Qutrit | Statut |
| :---: | :---: | :--- |
| 01 | 0.9993 | État initial |
| 05 | 0.9967 | Dissipation lente |
| 10 | 0.9934 | Perte de cohérence |
| 15 | 0.9902 | État final (stable) |

### 3. Intrication à 2 Qubits (`intrication.py`)
Création d'intrication (Concurrence) couplée à la dissipation (Pureté). Le système passe d'un état pur à un état intriqué.

| Temps (s) | Pureté | Concurrence (Intrication) |
| :---: | :---: | :---: |
| 0.00 | 0.9990 | 0.0006 |
| 0.05 | 0.9940 | 0.0202 |
| 0.10 | 0.9891 | 0.0674 |
| 0.15 | 0.9842 | 0.1408 |
| 0.20 | 0.9794 | 0.2391 |
| 0.25 | 0.9746 | 0.3613 |
| 0.29 | 0.9708 | 0.4777 (Pic d'intrication) |

### 4. Téléportation Quantique sous Bruit (`teleportation.py`)
Démonstration de la limite de l'avantage quantique. Au-delà d'un certain seuil de bruit, un câble classique devient plus fiable que la téléportation quantique.

| Taux de Bruit (γ) | Fidélité (F_avg) | Statut | Interprétation |
| :---: | :---: | :--- | :--- |
| **0.00** | **100.00 %** | ✅ Parfaite | Téléportation idéale sans perturbation |
| **0.05** | **~70.00 %** | 🟡 Avantage Quantique | Le signal résiste au bruit (F > 0.4) |
| **0.10** | **~40.00 %** | ⚠️ Limite Classique | Le bruit détruit l'information quantique |
| **0.20** | **< 25.00 %** | ❌ Échec | L'état quantique est totalement perdu |

## 📁 Contenu du Dépôt
- `qubit_visuel.py` : Animation d'un qubit sur la Sphère de Bloch (Turtle).
- `pantheon.py` : Simulation d'un Qutrit (système à 3 niveaux) avec les matrices de Gell-Mann et l'équation de Lindblad.
- `intrication.py` : Intrication à 2 qubits (Espace 4x4) avec calcul de la Concurrence de Wootters.
- `teleportation.py` : **(Mis à jour)** Protocole de téléportation quantique 6-qubits avec bruit de déphasage corrélé, validation de la matrice de Choi et benchmark Monte-Carlo vectorisé.

## ⚙️ Prérequis
- Python 3.9+
- NumPy (`pip install numpy`)

## 🚀 Exécution

Pour lancer la simulation de téléportation avec les paramètres par défaut :
```bash
python teleportation.py
```

Pour une exécution avancée (mode benchmark avec sortie JSON pour analyse de données) :
```bash
python teleportation.py --gamma 0.5 --correlation 0.6 --samples 5000 --json > resultats_teleportation.json
```
