"""Unit tests for the linear haptotaxis flux operators (raw and smoothed)."""

from typing import Any
from unittest.mock import MagicMock, patch

import dolfin
import pytest
from dolfin_mech.kinematics import Kinematics

from fenicsoft.operators.cell import (
	HaptotaxisFlux,
	HaptotaxisFluxSmooth,
)

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def mock_problem() -> MagicMock:
	"""Provides a mocked mechanics problem containing kinematic variables."""
	problem = MagicMock()
	kin = MagicMock()
	kin.J = MagicMock()
	kin.C_inv = MagicMock()
	problem.kinematics = kin
	return problem


@pytest.fixture
def mock_dolfin_objects() -> dict[str, MagicMock]:
	"""Provides standard mocked FEniCS objects needed for the operators."""
	return {
		"phi_c": MagicMock(),
		"phi_s_0": MagicMock(),
		"phi_s_smooth": MagicMock(),
		"rho_s": 1.0,
		"h_phi": 2.0,
		"test": MagicMock(),
		"measure": MagicMock(),
	}


# =============================================================================
# Tests: UFL Graph Construction (Mocks)
# =============================================================================


@patch("fenicsoft.operators.cell.haptotaxis.constant.dolfin.dot")
@patch("fenicsoft.operators.cell.haptotaxis.constant.dolfin.grad")
def test_haptotaxis_standard_construction(
	mock_dolfin_grad: MagicMock,
	mock_dolfin_dot: MagicMock,
	mock_problem: MagicMock,
	mock_dolfin_objects: dict[str, Any],
) -> None:
	"""Tests the structural UFL assembly of the standard haptotaxis operator.

	Verifies that the spatial gradient is correctly applied to the pulled-back
	ratio (phi_s_0 * rho_s / J).
	"""
	mock_dolfin_grad.side_effect = [MagicMock(), MagicMock()]

	op = HaptotaxisFlux(
		phi_c=mock_dolfin_objects["phi_c"],
		phi_s_0=mock_dolfin_objects["phi_s_0"],
		rho_s=mock_dolfin_objects["rho_s"],
		problem=mock_problem,
		h_phi=mock_dolfin_objects["h_phi"],
		test=mock_dolfin_objects["test"],
		measure=mock_dolfin_objects["measure"],
	)

	assert op.Q is not None
	assert op.res_form is not None

	# Check that grad was called on the division by J
	# Call args: mock_dolfin_grad.call_args_list[0][0][0]
	assert mock_dolfin_grad.call_args_list[0][0][0] is not None


@patch("fenicsoft.operators.cell.haptotaxis.constant.dolfin.dot")
@patch("fenicsoft.operators.cell.haptotaxis.constant.dolfin.grad")
def test_haptotaxis_smooth_construction(
	mock_dolfin_grad: MagicMock,
	mock_dolfin_dot: MagicMock,
	mock_problem: MagicMock,
	mock_dolfin_objects: dict[str, Any],
) -> None:
	"""Tests the structural UFL assembly of the smoothed haptotaxis operator."""
	mock_dolfin_grad.side_effect = [MagicMock(), MagicMock()]

	op = HaptotaxisFluxSmooth(
		phi_c=mock_dolfin_objects["phi_c"],
		phi_s_smooth=mock_dolfin_objects["phi_s_smooth"],
		rho_s=mock_dolfin_objects["rho_s"],
		problem=mock_problem,
		h_phi=mock_dolfin_objects["h_phi"],
		test=mock_dolfin_objects["test"],
		measure=mock_dolfin_objects["measure"],
	)

	assert op.Q is not None
	assert op.res_form is not None


@patch("fenicsoft.operators.cell.haptotaxis.constant.dolfin.dot")
@patch("fenicsoft.operators.cell.haptotaxis.constant.dolfin.grad")
def test_haptotaxis_standard_jacobian_singularity(
	mock_dolfin_grad: MagicMock,
	mock_dolfin_dot: MagicMock,
	mock_problem: MagicMock,
	mock_dolfin_objects: dict[str, Any],
) -> None:
	"""Tests that an inverted element (J = 0) propagates errors in the raw flux."""
	numerator_product = mock_dolfin_objects["phi_s_0"] * mock_dolfin_objects["rho_s"]

	numerator_product.__truediv__.side_effect = ZeroDivisionError("J cannot be zero")

	with pytest.raises(ZeroDivisionError, match="J cannot be zero"):
		HaptotaxisFlux(
			phi_c=mock_dolfin_objects["phi_c"],
			phi_s_0=mock_dolfin_objects["phi_s_0"],
			rho_s=mock_dolfin_objects["rho_s"],
			problem=mock_problem,
			h_phi=mock_dolfin_objects["h_phi"],
			test=mock_dolfin_objects["test"],
			measure=mock_dolfin_objects["measure"],
		)


# =============================================================================
# Tests: Manufactured Solutions & Assembly
# =============================================================================


def test_haptotaxis_standard_assembly() -> None:
	"""Verify that the standard haptotaxis residual evaluates to the exact analytical value.

	Controlled inputs on a unit cube (Volume = 1.0):
	- Kinematics: u = 0 (J = 1.0, C_inv = I)
	- phi_c = 0.5 (Constant)
	- h_phi = 2.0
	- rho_s = 1.0
	- phi_s_0 = 3.0 * x  => grad(phi_s_0 / J) = [3.0, 0, 0] since J=1.0
	- test_action = 4.0 * x   => grad(test) = [4.0, 0, 0]

	Flux Q = h_phi * phi_c * C_inv * grad(phi_s_0)
	       = 2.0 * 0.5 * I * [3.0, 0, 0]
	       = [3.0, 0, 0]

	Residual Integrand = -Q . grad(test) = - (3.0 * 4.0) = -12.0
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_vec)
	problem_mock = MagicMock()
	problem_mock.kinematics = Kinematics(u)

	phi_c = dolfin.interpolate(dolfin.Constant(0.5), v_scalar)
	h_phi = dolfin.Constant(2.0)
	rho_s = dolfin.Constant(1.0)

	phi_s_expr = dolfin.Expression("3.0*x[0]", degree=1)
	phi_s_0 = dolfin.interpolate(phi_s_expr, v_scalar)

	test = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)

	op = HaptotaxisFlux(
		phi_c=phi_c,  # type: ignore
		phi_s_0=phi_s_0,
		rho_s=rho_s,
		problem=problem_mock,
		h_phi=h_phi,
		test=test,
		measure=dx,
	)

	delta_expr = dolfin.Expression("4.0*x[0]", degree=1)
	delta_action = dolfin.interpolate(delta_expr, v_scalar)

	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	assert scalar_residual == pytest.approx(-12.0)


def test_haptotaxis_smooth_assembly() -> None:
	"""Verify that the smooth haptotaxis residual evaluates to the exact analytical value.

	Similar setup to standard flux, but testing the Smooth operator class directly.
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_vec)
	problem_mock = MagicMock()
	problem_mock.kinematics = Kinematics(u)

	phi_c = dolfin.interpolate(dolfin.Constant(0.5), v_scalar)
	h_phi = dolfin.Constant(2.0)
	rho_s = dolfin.Constant(1.0)

	phi_s_expr = dolfin.Expression("3.0*x[0]", degree=1)
	phi_s_smooth = dolfin.interpolate(phi_s_expr, v_scalar)

	test = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)

	op = HaptotaxisFluxSmooth(
		phi_c=phi_c,  # type: ignore
		phi_s_smooth=phi_s_smooth,  # type: ignore
		rho_s=rho_s,
		problem=problem_mock,
		h_phi=h_phi,
		test=test,
		measure=dx,
	)

	delta_expr = dolfin.Expression("4.0*x[0]", degree=1)
	delta_action = dolfin.interpolate(delta_expr, v_scalar)

	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	assert scalar_residual == pytest.approx(-12.0)


def test_haptotaxis_standard_default_scale_factor_is_backward_compatible() -> None:
	"""scale_factor defaults to 1.0: every pre-existing caller keeps its exact prior residual.

	Reuses the same manufactured setup as test_haptotaxis_standard_assembly (unscaled: -12.0).
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_vec)
	problem_mock = MagicMock()
	problem_mock.kinematics = Kinematics(u)

	phi_c = dolfin.interpolate(dolfin.Constant(0.5), v_scalar)
	h_phi = dolfin.Constant(2.0)
	rho_s = dolfin.Constant(1.0)
	phi_s_0 = dolfin.interpolate(dolfin.Expression("3.0*x[0]", degree=1), v_scalar)

	test = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)

	op = HaptotaxisFlux(
		phi_c=phi_c, phi_s_0=phi_s_0, rho_s=rho_s, problem=problem_mock, h_phi=h_phi, test=test, measure=dx
	)  # type: ignore
	assert op.scale_factor == pytest.approx(1.0)

	delta_action = dolfin.interpolate(dolfin.Expression("4.0*x[0]", degree=1), v_scalar)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	assert scalar_residual == pytest.approx(-12.0)


def test_haptotaxis_standard_scale_factor_scales_the_assembled_residual() -> None:
	"""Assembling with scale_factor=k reproduces exactly k times the unscaled residual."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_vec)
	problem_mock = MagicMock()
	problem_mock.kinematics = Kinematics(u)

	phi_c = dolfin.interpolate(dolfin.Constant(0.5), v_scalar)
	h_phi = dolfin.Constant(2.0)
	rho_s = dolfin.Constant(1.0)
	phi_s_0 = dolfin.interpolate(dolfin.Expression("3.0*x[0]", degree=1), v_scalar)

	test = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)
	k = 4.4e-3

	op = HaptotaxisFlux(
		phi_c=phi_c,
		phi_s_0=phi_s_0,
		rho_s=rho_s,
		problem=problem_mock,
		h_phi=h_phi,
		test=test,
		measure=dx,
		scale_factor=k,
	)  # type: ignore
	assert op.scale_factor == pytest.approx(k)

	delta_action = dolfin.interpolate(dolfin.Expression("4.0*x[0]", degree=1), v_scalar)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	assert scalar_residual == pytest.approx(k * -12.0)


def test_haptotaxis_smooth_default_scale_factor_is_backward_compatible() -> None:
	"""scale_factor defaults to 1.0: every pre-existing caller keeps its exact prior residual.

	Reuses the same manufactured setup as test_haptotaxis_smooth_assembly (unscaled: -12.0).
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_vec)
	problem_mock = MagicMock()
	problem_mock.kinematics = Kinematics(u)

	phi_c = dolfin.interpolate(dolfin.Constant(0.5), v_scalar)
	h_phi = dolfin.Constant(2.0)
	rho_s = dolfin.Constant(1.0)
	phi_s_smooth = dolfin.interpolate(dolfin.Expression("3.0*x[0]", degree=1), v_scalar)

	test = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)

	op = HaptotaxisFluxSmooth(
		phi_c=phi_c,  # type: ignore
		phi_s_smooth=phi_s_smooth,  # type: ignore
		rho_s=rho_s,
		problem=problem_mock,
		h_phi=h_phi,
		test=test,
		measure=dx,
	)
	assert op.scale_factor == pytest.approx(1.0)

	delta_action = dolfin.interpolate(dolfin.Expression("4.0*x[0]", degree=1), v_scalar)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	assert scalar_residual == pytest.approx(-12.0)


def test_haptotaxis_smooth_scale_factor_scales_the_assembled_residual() -> None:
	"""Assembling with scale_factor=k reproduces exactly k times the unscaled residual."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_vec)
	problem_mock = MagicMock()
	problem_mock.kinematics = Kinematics(u)

	phi_c = dolfin.interpolate(dolfin.Constant(0.5), v_scalar)
	h_phi = dolfin.Constant(2.0)
	rho_s = dolfin.Constant(1.0)
	phi_s_smooth = dolfin.interpolate(dolfin.Expression("3.0*x[0]", degree=1), v_scalar)

	test = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)
	k = 7.6e-2

	op = HaptotaxisFluxSmooth(
		phi_c=phi_c,  # type: ignore
		phi_s_smooth=phi_s_smooth,  # type: ignore
		rho_s=rho_s,
		problem=problem_mock,
		h_phi=h_phi,
		test=test,
		measure=dx,
		scale_factor=k,
	)
	assert op.scale_factor == pytest.approx(k)

	delta_action = dolfin.interpolate(dolfin.Expression("4.0*x[0]", degree=1), v_scalar)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	assert scalar_residual == pytest.approx(k * -12.0)
