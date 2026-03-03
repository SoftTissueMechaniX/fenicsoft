"""Unit tests for the Holzapfel-Gasser-Ogden material model.

This module validates parameter initialization and the symbolic construction
of stress tensors using a mocked kinematics interface.
"""

from unittest.mock import MagicMock

import dolfin
import pytest
from dolfin_mech.kinematics import Kinematics

from rosaly_hydrogels.materials.holzapfel_gasser_ogden import HolzapfelGasserOgden


@pytest.fixture
def mock_kinematics() -> MagicMock:
	"""Create a mock Kinematics object with required UFL attributes.

	Returns:
	    MagicMock: A mocked kinematics object.
	"""
	kin = MagicMock()
	kin.dim = 3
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


def test_hgo_identity_deformation_stress() -> None:
	"""Verify that Cauchy stress is zero (or identity-based) at zero strain.

	In the HGO model, if I_C = 3 and F = I, the stress should align with
	the mathematical definition provided in the docstrings.
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	usp = dolfin.VectorFunctionSpace(mesh, "Lagrange", 1)
	u = dolfin.Function(usp)  # Zero displacement field

	kinematics = Kinematics(u)
	params = {"k_1": 1.0, "k_2": 2.0}

	material = HolzapfelGasserOgden(kinematics, params)

	# At zero displacement, F = I, IC = 3, exp(k2*(3-3)) = 1.
	# Sigma = 2 * k1 * 1 * I = 2.0 * I
	# sigma = (I * Sigma * I) / 1 = 2.0 * I

	stress_space = dolfin.TensorFunctionSpace(mesh, "DG", 0)
	sigma_proj = dolfin.project(material.sigma, stress_space)

	val = sigma_proj(0.5, 0.5, 0.5)[0]  # type: ignore
	assert val == pytest.approx(2.0, rel=1e-10)


def test_hgo_energy_density_at_rest() -> None:
	"""Verify that the strain energy density is zero at rest (I_C = 3)."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	u = dolfin.Function(dolfin.VectorFunctionSpace(mesh, "CG", 1))
	kinematics = Kinematics(u)

	params = {"k_1": 5.0, "k_2": 0.5}
	material = HolzapfelGasserOgden(kinematics, params)

	# Psi = (k1/k2) * (exp(k2 * (3-3)) - 1) = (k1/k2) * (1 - 1) = 0
	energy = dolfin.assemble(material.Psi * dolfin.dx)
	assert energy == pytest.approx(0.0, abs=1e-12)
