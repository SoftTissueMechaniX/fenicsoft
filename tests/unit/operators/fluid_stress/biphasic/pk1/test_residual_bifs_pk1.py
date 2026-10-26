"""Unit tests for the fluid stress PK1 coupling operator."""

from typing import Any
from unittest.mock import MagicMock, patch

import dolfin
import pytest
from dolfin_mech.kinematics import Kinematics

from fenicsoft.operators.fluid_stress.biphasic.pk1 import FluidStress

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def mock_problem_objects() -> dict[str, MagicMock]:
	"""Provides standard mocked FEniCS objects needed for the PK1 operator."""
	kin = MagicMock()
	kin.F = MagicMock()
	kin.J = MagicMock()

	return {
		"kinematics": kin,
		"function": MagicMock(),  # Pressure field (p)
		"displacement": MagicMock(),  # Solid displacement (u)
		"test": MagicMock(),  # Test function (delta u)
		"measure": MagicMock(),  # dx
	}


# =============================================================================
# Tests: UFL Graph Construction (Mocks)
# =============================================================================


@patch("fenicsoft.operators.fluid_stress.biphasic.pk1.residual.dolfin.inv")
@patch("fenicsoft.operators.fluid_stress.biphasic.pk1.residual.dolfin.inner")
@patch("fenicsoft.operators.fluid_stress.biphasic.pk1.residual.dolfin.derivative")
def test_fluid_stress_pk1_construction(
	mock_dolfin_derivative: MagicMock,
	mock_dolfin_inner: MagicMock,
	mock_dolfin_inv: MagicMock,
	mock_problem_objects: dict[str, Any],
) -> None:
	"""Tests the structural UFL assembly of the PK1 fluid stress operator.

	Verifies that the deformation gradient derivative is computed and that
	the correct inner product is formed using inv(F).T.
	"""
	mock_df_test = MagicMock()
	mock_dolfin_derivative.return_value = mock_df_test

	mock_inv_result = MagicMock()
	mock_dolfin_inv.return_value = mock_inv_result

	mock_inner_result = MagicMock()
	mock_dolfin_inner.return_value = mock_inner_result

	op = FluidStress(
		kinematics=mock_problem_objects["kinematics"],
		function=mock_problem_objects["function"],
		displacement=mock_problem_objects["displacement"],
		test=mock_problem_objects["test"],
		measure=mock_problem_objects["measure"],
	)

	assert op.measure is mock_problem_objects["measure"]
	assert op.res_form is not None

	# Verify the derivative of F w.r.t displacement
	mock_dolfin_derivative.assert_called_once_with(
		mock_problem_objects["kinematics"].F,
		mock_problem_objects["displacement"],
		mock_problem_objects["test"],
	)

	# Verify dolfin.inv was called on kinematics.F
	mock_dolfin_inv.assert_called_once_with(mock_problem_objects["kinematics"].F)

	# Verify the inner product: inner(p * J * inv(F).T, dF_test)
	assert mock_dolfin_inner.call_args_list[0][0][0] is not None
	assert mock_dolfin_inner.call_args_list[0][0][1] is mock_df_test


# =============================================================================
# Tests: Manufactured Solutions & Assembly
# =============================================================================


def test_fluid_stress_pk1_assembly_value() -> None:
	"""Verify that the PK1 fluid stress residual evaluates to the analytical value.

	Controlled inputs on a unit cube (Volume = 1.0):
	- Displacement u = 0, meaning F = I, J = 1.0, and inv(F).T = I.
	- Pressure p = 10.0
	- Test action delta_u = [x, y, z]^T => grad(delta_u) = I.

	Math derivation:
	Since u = 0, the directional derivative of F (dF) is simply the
	gradient of the test function.
	dF = grad(delta_u) = I.

	Residual Integrand = - (p * J * inv(F)^T) : dF
	                   = - (10.0 * 1.0 * I) : I
	                   = -10.0 * tr(I)
	                   = -30.0

	Total integral over the unit cube = -30.0.
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)

	# Setup trivial kinematics (displacement = 0)
	u = dolfin.Function(v_vec)
	kin = Kinematics(u)

	# Constant fluid pressure
	p = dolfin.interpolate(dolfin.Constant(10.0), v_scalar)

	test_u = dolfin.TestFunction(v_vec)
	dx = dolfin.Measure("dx", domain=mesh)

	op = FluidStress(
		kinematics=kin,
		function=p,
		displacement=u,
		test=test_u,
		measure=dx,
	)

	# Apply a controlled test field (delta_u = [x, y, z])
	delta_expr = dolfin.Expression(("x[0]", "x[1]", "x[2]"), degree=1)
	delta_action = dolfin.interpolate(delta_expr, v_vec)

	# action() resolves the weak form into a computable scalar
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	# The result should be strictly identical to the PK2 formulation (-30.0)
	assert scalar_residual == pytest.approx(-30.0)


def test_fluid_stress_pk1_default_scale_factor_is_backward_compatible() -> None:
	"""scale_factor defaults to 1.0: every pre-existing caller keeps its exact prior residual.

	Reuses the same manufactured setup as test_fluid_stress_pk1_assembly_value (unscaled: -30.0).
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_vec)
	kin = Kinematics(u)
	p = dolfin.interpolate(dolfin.Constant(10.0), v_scalar)

	test_u = dolfin.TestFunction(v_vec)
	dx = dolfin.Measure("dx", domain=mesh)

	op = FluidStress(kinematics=kin, function=p, displacement=u, test=test_u, measure=dx)
	assert op.scale_factor == pytest.approx(1.0)

	delta_expr = dolfin.Expression(("x[0]", "x[1]", "x[2]"), degree=1)
	delta_action = dolfin.interpolate(delta_expr, v_vec)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	assert scalar_residual == pytest.approx(-30.0)


def test_fluid_stress_pk1_scale_factor_scales_the_assembled_residual() -> None:
	"""Assembling with scale_factor=k reproduces exactly k times the unscaled residual."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_vec)
	kin = Kinematics(u)
	p = dolfin.interpolate(dolfin.Constant(10.0), v_scalar)

	test_u = dolfin.TestFunction(v_vec)
	dx = dolfin.Measure("dx", domain=mesh)
	k = 3.9e-3

	op = FluidStress(kinematics=kin, function=p, displacement=u, test=test_u, measure=dx, scale_factor=k)
	assert op.scale_factor == pytest.approx(k)

	delta_expr = dolfin.Expression(("x[0]", "x[1]", "x[2]"), degree=1)
	delta_action = dolfin.interpolate(delta_expr, v_vec)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	assert scalar_residual == pytest.approx(k * -30.0)
