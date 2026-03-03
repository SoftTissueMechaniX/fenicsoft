"""Unit tests for the FluidStress operator.

This module validates the initialization of PK1 and PK2 formulations
and ensures that unrecognized formulations raise appropriate errors.
"""

from unittest.mock import MagicMock

import dolfin
import pytest
from dolfin_mech.kinematics import Kinematics

from rosaly_hydrogels.operators.fluid_stress import FluidStress


@pytest.fixture
def mock_kinematics() -> MagicMock:
	"""Mock Kinematics to provide symbolic UFL attributes."""
	kin = MagicMock()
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


def test_fluid_stress_assembly_equivalence() -> None:
	"""Verify that PK1 and PK2 formulations yield the same result at rest.

	Under zero displacement (F=I, J=1, C_inv=I), both formulations
	should produce an identical internal force vector for a given pressure.
	"""
	mesh = dolfin.UnitCubeMesh(2, 2, 2)
	v_space = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	p_space = dolfin.FunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_space)
	p = dolfin.interpolate(dolfin.Constant(10.0), p_space)
	v = dolfin.TestFunction(v_space)
	dx = dolfin.Measure("dx", domain=mesh)

	kin = Kinematics(u)

	op_pk1 = FluidStress(kin, p, u, v, dx, formulation="PK1")
	res_pk1 = dolfin.assemble(op_pk1.res_form)

	op_pk2 = FluidStress(kin, p, u, v, dx, formulation="PK2")
	res_pk2 = dolfin.assemble(op_pk2.res_form)

	assert pytest.approx(res_pk1.norm("l2")) == res_pk2.norm("l2")

	assert res_pk1.norm("l2") > 0


def test_fluid_stress_directionality() -> None:
	"""Verify that positive pressure induces a 'compressive' residual.

	In a weak form, the internal residual is R = - Integral( stress : grad_test ).
	For p > 0, the fluid stress is -pI. We verify the sign logic.
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_space = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	u = dolfin.Function(v_space)
	p = dolfin.Constant(1.0)

	v_expr = dolfin.Expression(("x[0]", "x[1]", "x[2]"), degree=1)
	v_test = dolfin.TestFunction(v_space)

	op = FluidStress(Kinematics(u), p, u, v_test, dolfin.Measure("dx", domain=mesh))

	expansion_v = dolfin.interpolate(v_expr, v_space)
	work_done = dolfin.assemble(dolfin.action(op.res_form, expansion_v))

	# For p=1, J=1, F=I: R = -Integral( 1.0 * I : I ) = -Integral(3) = -3.0
	assert pytest.approx(work_done) == -3.0
