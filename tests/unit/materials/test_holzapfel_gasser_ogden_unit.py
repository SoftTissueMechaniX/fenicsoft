"""Unit tests for the Holzapfel-Gasser-Ogden material model.

This module validates parameter initialization and the symbolic construction
of stress tensors using a mocked kinematics interface.
"""

from unittest.mock import MagicMock

import dolfin
import pytest

from rosaly_hydrogels.materials.holzapfel_gasser_ogden import HolzapfelGasserOgden


@pytest.fixture
def mock_kinematics() -> MagicMock:
	"""Create a mock Kinematics object with required UFL attributes.

	Returns:
	    MagicMock: A mocked kinematics object.
	"""
	kin = MagicMock()
	kin.dim = 3
	# I_C = trace(C), for unit cube Identity it is 3.0
	kin.IC = dolfin.Constant(3.0)
	kin.J = dolfin.Constant(1.0)
	kin.F = dolfin.Identity(3)
	return kin


def test_hgo_initialization(mock_kinematics: MagicMock) -> None:
	"""Verify that parameters are correctly converted to dolfin Constants.

	Args:
	    mock_kinematics: Fixture for mocked kinematics.
	"""
	params = {"k_1": 0.5, "k_2": 10.0}
	material = HolzapfelGasserOgden(mock_kinematics, params)

	assert float(material.k_1) == 0.5
	assert float(material.k_2) == 10.0
	assert material.Psi is not None


def test_hgo_missing_parameters(mock_kinematics: MagicMock) -> None:
	"""Verify that KeyError is raised if required parameters are missing.

	Args:
	    mock_kinematics: Fixture for mocked kinematics.
	"""
	params = {"k_1": 0.5}  # Missing k_2
	with pytest.raises(KeyError):
		HolzapfelGasserOgden(mock_kinematics, params)
