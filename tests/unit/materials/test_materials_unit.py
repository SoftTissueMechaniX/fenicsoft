"""Unit tests for the material factory.

This module validates that the material_factory correctly dispatches
initialization calls to the appropriate material classes based on input strings.
"""

from unittest.mock import MagicMock

import dolfin
import pytest

from rosaly_hydrogels.materials.holzapfel_gasser_ogden import HolzapfelGasserOgden
from rosaly_hydrogels.materials.materials import material_factory


@pytest.fixture
def mock_kinematics() -> MagicMock:
	"""Create a mock Kinematics object.

	Returns:
	    MagicMock: A mocked kinematics object with necessary UFL attributes.
	"""
	mock = MagicMock()
	mock.IC = dolfin.Constant(3.0)
	mock.F = dolfin.Identity(3)
	mock.E = dolfin.Identity(3)
	mock.dim = 3
	return mock


@pytest.mark.parametrize("model_name", ["HolzapfelGasserOgden", "HGO"])
def test_material_factory_hgo_aliases(mock_kinematics: MagicMock, model_name: str) -> None:
	"""Verify that both the full name and alias return the HGO material.

	Args:
	    mock_kinematics: Fixture for mocked kinematics.
	    model_name: The string alias to test.
	"""
	params = {"k_1": 1.0, "k_2": 1.0}
	material = material_factory(mock_kinematics, model_name, params)

	assert isinstance(material, HolzapfelGasserOgden)


def test_material_factory_unrecognized_model(mock_kinematics: MagicMock) -> None:
	"""Verify that a ValueError is raised for unknown material strings.

	Args:
	    mock_kinematics: Fixture for mocked kinematics.
	"""
	with pytest.raises(ValueError, match="not recognized"):
		material_factory(mock_kinematics, "UnknownModel", {})
