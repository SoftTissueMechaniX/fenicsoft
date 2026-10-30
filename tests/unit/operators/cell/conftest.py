r"""Shared mocks of the cell-operator unit tests (graph-construction tests, no assembly)."""

from typing import Any
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def mock_problem() -> MagicMock:
	r"""Mocked problem exposing ``kinematics.J`` and ``kinematics.C_inv``.

	Returns:
	    The mock.
	"""
	return MagicMock(kinematics=MagicMock(J=MagicMock(), C_inv=MagicMock()))


@pytest.fixture
def mock_dolfin_objects() -> dict[str, Any]:
	r"""Mocked fields, test functions and measure of the cell operators, keyed by constructor argument.

	Fields, test functions and the measure are fresh ``MagicMock`` (any UFL-like operation succeeds); the scalar
	parameters are plain numbers: ``d_phi = 1e-3``, ``r = 2.5``, ``rho_s = 1``, ``h_phi = 2``, ``phi_s0 = 0.5``.

	Returns:
	    Dictionary of the constructor arguments.
	"""
	mocked = ("phi_c", "phi_s_0", "phi_s_smooth", "phi_s_func", "kin_j", "test", "test_c", "test_phi_s", "measure")
	scalars = {"d_phi": 1e-3, "r": 2.5, "rho_s": 1.0, "h_phi": 2.0, "phi_s0": 0.5}
	return {**{name: MagicMock() for name in mocked}, **scalars}
