"""Tests pour le module noise."""

import numpy as np
import pytest

from qteleport.noise import dephasing_schur, schur_to_kraus


def test_dephasing_schur_valid():
    m = dephasing_schur(0.5, 0.6)
    assert m.shape == (4, 4)
    assert np.allclose(np.diag(m), 1.0)
    assert np.allclose(m, m.T)


def test_dephasing_schur_invalid_gamma():
    with pytest.raises(ValueError):
        dephasing_schur(-0.1, 0.5)


def test_dephasing_schur_invalid_c():
    with pytest.raises(ValueError):
        dephasing_schur(0.5, 2.0)


def test_schur_to_kraus_psd():
    m = dephasing_schur(0.5, 0.6)
    ks = schur_to_kraus(m)
    assert len(ks) > 0
    
    # Vérifier la condition de trace
    trace_sum = sum(k.conj().T @ k for k in ks)
    assert np.allclose(trace_sum, np.eye(4), atol=1e-10)
