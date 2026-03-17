"""Unit tests for the material factory.

This module validates that the material_factory correctly dispatches
initialization calls to the appropriate material classes based on input strings.
"""

from unittest.mock import MagicMock

import dolfin
import pytest
from dolfin_mech.kinematics import Kinematics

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
	mock.IC_bar = dolfin.Constant(3.0)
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
	params = {"k_1": 1.0, "k_2": 1.0, "kappa": 100.0}
	material = material_factory(mock_kinematics, model_name, params)

	assert isinstance(material, HolzapfelGasserOgden)


def test_material_factory_unrecognized_model(mock_kinematics: MagicMock) -> None:
	"""Verify that a ValueError is raised for unknown material strings.

	Args:
	    mock_kinematics: Fixture for mocked kinematics.
	"""
	with pytest.raises(ValueError, match="not recognized"):
		material_factory(mock_kinematics, "UnknownModel", {})


def test_factory_to_ufl_integration() -> None:
	"""Verify that a factory-created material generates valid UFL expressions.

	This test checks if the material produced by the factory can be used
	in a standard FEniCS assembly, ensuring all internal constants are set.
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	u = dolfin.Function(vec)
	kin = Kinematics(u)

	params = {"k_1": 2.0, "k_2": 0.5, "kappa": 100.0}
	material = material_factory(kin, "HGO", params)

	energy = dolfin.assemble(material.Psi * dolfin.dx)

	assert isinstance(energy, float)
	assert energy == pytest.approx(0.0, abs=1e-12)


def test_factory_parameter_propagation() -> None:
	"""Verify that parameters passed to the factory reach the material instance."""
	mesh = dolfin.UnitSquareMesh(1, 1)
	u = dolfin.Function(dolfin.VectorFunctionSpace(mesh, "CG", 1))
	kin = Kinematics(u)

	expected_k1 = 7.5
	material = material_factory(kin, "HGO", {"k_1": expected_k1, "k_2": 1.0, "kappa": 100.0})

	assert float(material.k_1) == pytest.approx(expected_k1, abs=1e-9)
