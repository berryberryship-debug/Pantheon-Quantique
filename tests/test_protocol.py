"""Tests pour le module protocol."""

import numpy as np
import pytest

from qteleport.protocol import teleport, choi_from_map


def test_teleport_unitary():
    bell = np.array([1, 0, 0, 1], dtype=np.complex128) / np.sqrt(2.0)
    rho_in = np.outer(bell, bell.conj())
    rho_out = teleport(rho_in)
    
    fidelity = np.real(bell.conj() @ rho_out @ bell)
    assert np.isclose(fidelity, 1.0, atol=1e-10)


def test_teleport_invalid_shape():
    with pytest.raises(ValueError):
        teleport(np.eye(2))


def test_choi_trace_preserving():
    def identity(rho):
        return rho
    
    j = choi_from_map(identity)
    # Trace partielle doit donner I/d
    ptr = np.einsum("aiaj->ij", j.reshape(4, 4, 4, 4))
    assert np.allclose(ptr, np.eye(4) / 4, atol=1e-10)
