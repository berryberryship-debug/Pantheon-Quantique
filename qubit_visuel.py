#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sphère de Bloch (vue 2D) — décohérence transverse d'un qubit.

Améliorations :
  - Paramètres en CLI
  - Gestion propre de la fermeture de fenêtre
  - Pureté = |r| (norme du vecteur de Bloch)
  - Pas de dépendance bloquante si turtle indisponible
"""

from __future__ import annotations

import argparse
import math
import sys
import time

def run_animation(gamma: float = 0.02, omega: float = 0.1, echelle: float = 200.0) -> None:
    try:
        import turtle
    except ImportError:
        print("turtle non disponible (environnement headless ?).", file=sys.stderr)
        sys.exit(1)

    screen = turtle.Screen()
    screen.title("Simulation Quantique — Sphère de Bloch (projection XY)")
    screen.bgcolor("black")
    screen.setup(width=600, height=600)
    screen.tracer(0)

    t = turtle.Turtle()
    t.hideturtle()
    t.speed(0)

    def dessiner_grille() -> None:
        t.pencolor("gray")
        t.pensize(1)
        t.penup()
        t.goto(0, -echelle)
        t.pendown()
        t.circle(echelle)
        t.penup()
        t.goto(-echelle, 0)
        t.pendown()
        t.goto(echelle, 0)
        t.penup()
        t.goto(0, -echelle)
        t.pendown()
        t.goto(0, echelle)

    # État initial : |+> (équateur)
    x, y = 1.0, 0.0
    dt = 0.05

    try:
        while math.hypot(x, y) > 0.05:
            # damped precession (approximation classique des composantes transverses)
            dx = (-omega * y - gamma * x) * dt
            dy = (omega * x - gamma * y) * dt
            x += dx
            y += dy

            t.clear()
            dessiner_grille()

            t.penup()
            t.goto(0, 0)
            t.pendown()
            t.pencolor("cyan")
            t.pensize(3)
            t.goto(x * echelle, y * echelle)
            t.dot(10, "red")

            purete = math.hypot(x, y)
            t.penup()
            t.goto(-280, 250)
            t.pencolor("white")
            t.write(f"Pureté ≈ {purete:.3f}", font=("Arial", 16, "normal"))

            screen.update()
            time.sleep(0.05)

    except turtle.Terminator:
        print("Fenêtre fermée par l'utilisateur.")
    finally:
        try:
            screen.bye()
        except Exception:
            pass

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Animation Bloch (décohérence transverse)")
    ap.add_argument("--gamma", type=float, default=0.02, help="Taux de décohérence")
    ap.add_argument("--omega", type=float, default=0.1, help="Fréquence de précession")
    ap.add_argument("--echelle", type=float, default=200.0)
    args = ap.parse_args(argv)

    run_animation(gamma=args.gamma, omega=args.omega, echelle=args.echelle)
    return 0

if __name__ == "__main__":
    sys.exit(main())
