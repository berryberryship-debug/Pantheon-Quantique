"""Interface en ligne de commande."""

import argparse
import json
import logging
import sys
from typing import List, Optional

from .benchmark import BenchmarkConfig, run_benchmark

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("qteleport")


def main(argv: Optional[List[str]] = None) -> int:
    """Point d'entrée CLI."""
    ap = argparse.ArgumentParser(description="Benchmark Industriel de Téléportation Quantique")
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("-c", "--correlation", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument("--json", action="store_true", help="Sortie JSON silencieuse")
    args = ap.parse_args(argv)

    if args.json:
        logger.setLevel(logging.ERROR)

    cfg = BenchmarkConfig(
        gamma=args.gamma,
        c=args.correlation,
        seed=args.seed,
        samples=args.samples,
        quiet=args.json
    )
    
    try:
        code, res = run_benchmark(cfg)
        if args.json:
            print(json.dumps(res, indent=2))
        return code
    except Exception as exc:
        logger.critical(f"Erreur fatale : {type(exc).__name__} - {exc}", exc_info=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
