"""Unit tests for the FluidStress operator.

This module validates the initialization of PK1 and PK2 formulations
and ensures that unrecognized formulations raise appropriate errors.
"""

from unittest.mock import MagicMock

import dolfin
import pytest

from rosaly_hydrogels.operators.fluid_stress import FluidStress


@pytest.fixture
def mock_kinematics() -> MagicMock:
	"""Mock Kinematics to provide symbolic UFL attributes."""
	kin = MagicMock()
	# Mocking basic tensors to avoid UFL attribute errors
	kin.F = dolfin.Identity(3)
	kin.J = dolfin.Constant(1.0)
	kin.E = dolfin.Identity(3)
	kin.C_inv = dolfin.Identity(3)
	return kin


def test_fluid_stress_initialization_pk1(mock_kinematics: MagicMock) -> None:
	"""Verify the PK1 branch creates a valid form.

	Args:
	    mock_kinematics: Fixture for mocked kinematics.
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	press = dolfin.FunctionSpace(mesh, "CG", 1)

	op = FluidStress(
		kinematics=mock_kinematics,
		function=dolfin.Function(press),
		displacement=dolfin.Function(vec),
		test=dolfin.TestFunction(vec),
		measure=dolfin.Measure("dx", domain=mesh),
		formulation="PK1",
	)
	assert hasattr(op.res_form, "integrals")


def test_fluid_stress_initialization_pk2(mock_kinematics: MagicMock) -> None:
	"""Verify the PK2 branch creates a valid form.

	Args:
	    mock_kinematics: Fixture for mocked kinematics.
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	press = dolfin.FunctionSpace(mesh, "CG", 1)

	op = FluidStress(
		kinematics=mock_kinematics,
		function=dolfin.Function(press),
		displacement=dolfin.Function(vec),
		test=dolfin.TestFunction(vec),
		measure=dolfin.Measure("dx", domain=mesh),
		formulation="PK2",
	)
	assert hasattr(op.res_form, "integrals")


def test_fluid_stress_invalid_formulation(mock_kinematics: MagicMock) -> None:
	"""Verify that an unknown formulation raises a ValueError."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	press = dolfin.FunctionSpace(mesh, "CG", 1)

	with pytest.raises(ValueError, match="Unknown formulation"):
		FluidStress(
			mock_kinematics,
			dolfin.Function(press),
			dolfin.Function(press),
			dolfin.TestFunction(press),
			dolfin.Measure("dx"),
			formulation="Cauchy",
		)
