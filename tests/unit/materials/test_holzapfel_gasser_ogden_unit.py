"""Unit tests for the Holzapfel-Gasser-Ogden material model.

This module validates parameter initialization and the symbolic construction
of stress tensors using a mocked kinematics interface.
"""

from unittest.mock import MagicMock

import dolfin
import numpy as np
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
	kin.IC_bar = dolfin.Constant(3.0)
	kin.J = dolfin.Constant(1.0)
	kin.F = dolfin.Identity(3)
	return kin


def test_hgo_initialization(mock_kinematics: MagicMock) -> None:
	"""Verify that parameters are correctly converted to dolfin Constants.

	Args:
	    mock_kinematics: Fixture for mocked kinematics.
	"""
	params = {"k_1": 0.5, "k_2": 10.0, "kappa": 1000.0}
	material = HolzapfelGasserOgden(mock_kinematics, params)

	assert float(material.k_1) == 0.5
	assert float(material.k_2) == 10.0
	assert float(material.kappa) == 1000.0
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
	"""Verify that Cauchy stress is zero at zero strain (Identity deformation).

	For the HGO model implementation provided:
	- Deviatoric part vanishes because (I - 1/3 * I1 * C^-1) -> (I - I) = 0
	- Volumetric part vanishes because (J - 1) -> (1 - 1) = 0
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	usp = dolfin.VectorFunctionSpace(mesh, "Lagrange", 1)
	u = dolfin.Function(usp)

	kinematics = Kinematics(u)
	params = {"k_1": 1.0, "k_2": 2.0, "kappa": 100.0}

	material = HolzapfelGasserOgden(kinematics, params)

	stress_space = dolfin.TensorFunctionSpace(mesh, "DG", 0)
	sigma_proj = dolfin.project(material.sigma, stress_space)

	val = sigma_proj(0.5, 0.5, 0.5)  # type: ignore

	for i in range(9):
		assert val[i] == pytest.approx(0.0, abs=1e-10)


def test_hgo_uniaxial_stretch_analytical() -> None:
	"""Verify Cauchy stress against analytical expressions for uniaxial stretch."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	lmbda = 1.1
	usp = dolfin.VectorFunctionSpace(mesh, "CG", 1)

	u_expr = dolfin.Expression((f"{lmbda - 1} * x[0]", "0", "0"), degree=1)
	u = dolfin.interpolate(u_expr, usp)

	params = {"k_1": 2.0, "k_2": 0.5, "kappa": 50.0}
	material = HolzapfelGasserOgden(Kinematics(u), params)

	k1, k2, kappa = params["k_1"], params["k_2"], params["kappa"]

	jacob = lmbda
	inv1 = lmbda**2 + 2
	inv1_bar = jacob ** (-2 / 3) * inv1

	mu_coeff = k1 * (jacob ** (-2 / 3)) * np.exp(k2 * (inv1_bar - 3))

	stress11 = mu_coeff * (1 - (1 / 3) * inv1 * (lmbda**-2)) + kappa * jacob * (jacob - 1) * (lmbda**-2)
	stress22 = mu_coeff * (1 - (1 / 3) * inv1 * 1.0) + kappa * jacob * (jacob - 1) * 1.0

	expected_sigma_11 = (1 / jacob) * (lmbda**2) * stress11
	expected_sigma_22 = (1 / jacob) * (1.0**2) * stress22

	stress_space = dolfin.TensorFunctionSpace(mesh, "DG", 0)
	sigma_proj = dolfin.project(material.sigma, stress_space)
	res = sigma_proj(0.5, 0.5, 0.5)  # type:ignore

	assert res[0] == pytest.approx(expected_sigma_11, rel=1e-10)
	assert res[4] == pytest.approx(expected_sigma_22, rel=1e-10)
	assert res[8] == pytest.approx(expected_sigma_22, rel=1e-10)


def test_hgo_energy_density_at_rest() -> None:
	"""Verify that the strain energy density is zero at rest (I_C = 3)."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	usp = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	u = dolfin.Function(usp)

	kinematics = Kinematics(u)

	params = {"k_1": 5.0, "k_2": 0.5, "kappa": 100.0}
	material = HolzapfelGasserOgden(kinematics, params)

	energy = dolfin.assemble(material.Psi * dolfin.dx)

	assert energy == pytest.approx(0.0, abs=1e-12)
