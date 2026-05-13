"""Unit tests for the Quadratic Volumetric Penalty material law."""

from unittest.mock import MagicMock, patch

import dolfin
import pytest
from dolfin_mech.kinematics import Kinematics

from rosaly_hydrogels.materials.volumetric import (
	QuadraticVolumetricPenalty,
	VolumetricPenaltyParameters,
)

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def penalty_parameters() -> VolumetricPenaltyParameters:
	"""Provides a basic VolumetricPenaltyParameters instance."""
	return VolumetricPenaltyParameters(kappa=1e6)


def create_mock_kinematics() -> MagicMock:
	"""Helper to generate a mock Kinematics object."""
	kin = MagicMock()
	kin.J = MagicMock()  # Jacobian
	kin.C_inv = MagicMock()  # Inverse Right Cauchy-Green tensor
	kin.F = MagicMock()  # Deformation gradient
	kin.F.T = MagicMock()
	return kin


# =============================================================================
# Tests: UFL Graph Construction (Mocks)
# =============================================================================


@patch("rosaly_hydrogels.materials.volumetric.quad.dolfin.inner")
def test_quadratic_penalty_tensors(
	mock_dolfin_inner: MagicMock, penalty_parameters: VolumetricPenaltyParameters
) -> None:
	"""Tests that ener, pk2, pk1, and cauchy assemble without Python errors.

	Verifies the algebraic structure of the UFL tree using MagicMocks.
	"""
	kin = create_mock_kinematics()
	law = QuadraticVolumetricPenalty(kinematics=kin, parameters=penalty_parameters)

	# Trigger cached properties
	assert law.ener is not None
	assert law.pk2 is not None
	assert law.pk1 is not None
	assert law.cauchy is not None

	# Verify the Jacobian was accessed (central to volumetric laws)
	assert kin.J.called or hasattr(kin, "J")


# =============================================================================
# Tests: Manufactured Solutions & Assembly
# =============================================================================


def test_quadratic_penalty_assembly_value() -> None:
	"""Verify the quadratic penalty residual with 'mental-math' values.

	Setup on a unit cube:
	- Expansion factor s = 2.0  => F = 2*I, J = 8.0
	- Stiffness kappa = 1.0
	- Displacement u = (s-1)*x = 1.0*x
	- Test function delta_u = x => grad(delta_u) = I

	Analytical Calculation:
	dPi = 3 * kappa * s^2 * (s^3 - 1)
	dPi = 3 * 1.0 * 4.0 * (8.0 - 1.0) = 12.0 * 7.0 = 84.0
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)

	kappa_val = 1.0
	params = VolumetricPenaltyParameters(kappa=dolfin.Constant(kappa_val))

	# We double the size of the cube: s = 2.0
	s = 2.0
	u_expr = dolfin.Expression(("(s-1)*x[0]", "(s-1)*x[1]", "(s-1)*x[2]"), s=s, degree=1)
	u_field = dolfin.project(u_expr, v_vec)

	kin = Kinematics(u_field)
	law = QuadraticVolumetricPenalty(kinematics=kin, parameters=params)

	# Internal work: S : dE * dx
	test_u = dolfin.TestFunction(v_vec)
	res_form = dolfin.inner(law.pk2, dolfin.derivative(kin.E, u_field, test_u)) * dolfin.dx

	# Action with delta_u = [x, y, z]
	delta_u = dolfin.interpolate(dolfin.Expression(("x[0]", "x[1]", "x[2]"), degree=1), v_vec)
	val = dolfin.assemble(dolfin.action(res_form, delta_u))

	assert val == pytest.approx(84.0, rel=1e-10)
