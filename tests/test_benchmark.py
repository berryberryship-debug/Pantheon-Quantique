"""Tests pour le module benchmark."""

import numpy as np

from qteleport.benchmark import BenchmarkConfig, run_benchmark


def test_benchmark_runs():
    cfg = BenchmarkConfig(gamma=0.5, c=0.6, seed=42, samples=100)
    code, summary = run_benchmark(cfg)
    
    assert code == 0
    assert "F_e" in summary
    assert "F_avg" in summary
    assert summary["checks_passed"] == summary["checks_total"]


def test_benchmark_fidelities_consistent():
    cfg = BenchmarkConfig(gamma=0.5, c=0.6, seed=42, samples=500)
    _, summary = run_benchmark(cfg)
    
    # F_MC doit être proche de F_avg
    assert abs(summary["F_MC"] - summary["F_avg"]) < 0.05
