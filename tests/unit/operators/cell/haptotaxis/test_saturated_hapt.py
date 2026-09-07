"""Unit tests for the saturated haptotaxis flux operators."""

from typing import Any
from unittest.mock import MagicMock, patch

import dolfin
import pytest
from dolfin_mech.kinematics import Kinematics

from fenicsoft.operators.cell import (
	SaturatedHaptotaxisFlux,
	SaturatedHaptotaxisFluxSmooth,
)

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def mesh() -> dolfin.UnitCubeMesh:
	"""Provides unit mesh."""
	return dolfin.UnitCubeMesh(1, 1, 1)


@pytest.fixture
def mock_problem() -> MagicMock:
	"""Provides a mocked mechanics problem containing kinematic variables."""
	problem = MagicMock()
	kin = MagicMock()
	kin.J = dolfin.Constant(1.0)
	kin.C_inv = dolfin.Identity(3)
	problem.kinematics = kin
	return problem


@pytest.fixture
def mock_dolfin_objects(mesh) -> dict[str, Any]:  # type:ignore
	"""Provides standard mocked FEniCS objects needed for the operators."""
	fs = dolfin.FunctionSpace(mesh, "CG", 1)
	if not hasattr(fs, "_ufl_element"):
		fs._ufl_element = fs.ufl_element()  # type: ignore
	if not hasattr(mesh, "_ufl_domain"):
		# Some versions need the domain shim on the mesh for Measures
		mesh._ufl_domain = mesh.ufl_domain()  # type: ignore
	return {
		"phi_c": dolfin.Constant(0.5),
		"phi_s_0": dolfin.Constant(0.2),
		"phi_s_smooth": dolfin.Constant(0.2),
		"rho_s": dolfin.Constant(1.0),
		"h_phi": dolfin.Constant(2.0),
		"phi_c_max": dolfin.Constant(1.0),
		"test": dolfin.TestFunction(fs),
		"measure": dolfin.Measure("dx", domain=mesh),
	}


# =============================================================================
# Tests: UFL Graph Construction (Mocks)
# =============================================================================


@patch("fenicsoft.operators.cell.haptotaxis.saturated.dolfin.dot")
@patch("fenicsoft.operators.cell.haptotaxis.saturated.dolfin.grad")
@patch("fenicsoft.operators.cell.haptotaxis.saturated.dolfin.conditional")
def test_haptotaxis_flux_smooth_construction(
	mock_dolfin_conditional: MagicMock,
	mock_dolfin_grad: MagicMock,
	mock_dolfin_dot: MagicMock,
	mock_problem: MagicMock,
	mock_dolfin_objects: dict[str, Any],
) -> None:
	"""Tests the structural UFL assembly of the smoothed haptotaxis operator."""
	mock_dolfin_grad.side_effect = [MagicMock(), MagicMock()]
	mock_dolfin_conditional.return_value = MagicMock()
	data = mock_dolfin_objects.copy()
	data.pop("phi_s_0")

	op = SaturatedHaptotaxisFluxSmooth(
		**data,
		problem=mock_problem,
	)

	assert op.Q is not None
	assert mock_dolfin_conditional.called
	assert mock_dolfin_grad.call_count == 2


# =============================================================================
# Tests: Manufactured Solutions & Assembly
# =============================================================================


def test_haptotaxis_smooth_assembly_normal_state() -> None:
	"""Verify that the haptotaxis residual evaluates to the exact analytical value.

	Controlled inputs on a unit cube (Volume = 1.0):
	- Kinematics: u = 0 (J = 1.0, C_inv = I)
	- phi_c = 0.5 (Constant)
	- phi_c_max = 1.0  => Saturation multiplier = 1.0 - (0.5/1.0) = 0.5
	- h_phi = 2.0
	- rho_s = 1.0
	- phi_s_smooth = 3.0 * x  => grad(phi_s) = [3.0, 0, 0]
	- test_action = 4.0 * x   => grad(test) = [4.0, 0, 0]

	Flux Q = Saturation * h_phi * phi_c * C_inv * grad(phi_s_smooth * rho_s)
	       = 0.5 * 2.0 * 0.5 * I * [3.0, 0, 0]
	       = [1.5, 0, 0]

	Residual Integrand = -Q . grad(test) = - (1.5 * 4.0) = -6.0
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_vec)
	problem_mock = MagicMock()
	problem_mock.kinematics = Kinematics(u)

	# Initialize Constants and linear fields
	phi_c = dolfin.interpolate(dolfin.Constant(0.5), v_scalar)
	phi_c_max = dolfin.Constant(1.0)
	h_phi = dolfin.Constant(2.0)
	rho_s = dolfin.Constant(1.0)

	phi_s_expr = dolfin.Expression("3.0*x[0]", degree=1)
	phi_s_smooth = dolfin.interpolate(phi_s_expr, v_scalar)

	test = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)

	op = SaturatedHaptotaxisFluxSmooth(
		phi_c=phi_c,  # type:  ignore
		phi_s_smooth=phi_s_smooth,  # type:  ignore
		rho_s=rho_s,
		problem=problem_mock,
		h_phi=h_phi,
		phi_c_max=phi_c_max,
		test=test,
		measure=dx,
	)

	delta_expr = dolfin.Expression("4.0*x[0]", degree=1)
	delta_action = dolfin.interpolate(delta_expr, v_scalar)

	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	assert scalar_residual == pytest.approx(-6.0)


def test_haptotaxis_smooth_assembly_saturated_state() -> None:
	"""Verify the anti-diffusion safety check (Saturation clipping).

	If phi_c exceeds phi_c_max, the saturation multiplier must strictly
	evaluate to 0.0, completely shutting off the advection flux.
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_vec)
	problem_mock = MagicMock()
	problem_mock.kinematics = Kinematics(u)

	# DANGER STATE: Local cell concentration exceeds the maximum
	phi_c = dolfin.interpolate(dolfin.Constant(1.5), v_scalar)
	phi_c_max = dolfin.Constant(1.0)

	h_phi = dolfin.Constant(2.0)
	rho_s = dolfin.Constant(1.0)

	# The gradient is still strong
	phi_s_expr = dolfin.Expression("3.0*x[0]", degree=1)
	phi_s_smooth = dolfin.interpolate(phi_s_expr, v_scalar)

	test = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)

	op = SaturatedHaptotaxisFluxSmooth(
		phi_c=phi_c,  # type:  ignore
		phi_s_smooth=phi_s_smooth,  # type:  ignore
		rho_s=rho_s,
		problem=problem_mock,
		h_phi=h_phi,
		phi_c_max=phi_c_max,
		test=test,
		measure=dx,
	)

	delta_expr = dolfin.Expression("4.0*x[0]", degree=1)
	delta_action = dolfin.interpolate(delta_expr, v_scalar)

	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	# Because phi_c (1.5) > phi_c_max (1.0), conditional must yield 0.0 flux.
	assert scalar_residual == pytest.approx(0.0)


# =============================================================================
# Tests: Standard Saturated Haptotaxis Flux (Non-smoothed)
# =============================================================================


@patch("fenicsoft.operators.cell.haptotaxis.saturated.dolfin.dot")
@patch("fenicsoft.operators.cell.haptotaxis.saturated.dolfin.grad")
@patch("fenicsoft.operators.cell.haptotaxis.saturated.dolfin.conditional")
def test_haptotaxis_flux_standard_construction(
	mock_dolfin_conditional: MagicMock,
	mock_dolfin_grad: MagicMock,
	mock_dolfin_dot: MagicMock,
	mock_problem: MagicMock,
	mock_dolfin_objects: dict[str, Any],
) -> None:
	"""Tests the structural UFL assembly of the standard haptotaxis operator."""
	mock_dolfin_grad.side_effect = [MagicMock(), MagicMock()]
	mock_dolfin_conditional.return_value = MagicMock()

	data = mock_dolfin_objects.copy()
	data.pop("phi_s_smooth")

	op = SaturatedHaptotaxisFlux(
		**data,
		problem=mock_problem,
	)

	assert op.Q is not None
	assert mock_dolfin_conditional.called
	assert mock_dolfin_grad.call_args_list[0][0][0] is not None


def test_haptotaxis_standard_assembly_normal_state() -> None:
	"""Verify that the standard haptotaxis residual evaluates to the exact analytical value.

	Controlled inputs on a unit cube (Volume = 1.0):
	- Kinematics: u = 0 (J = 1.0, C_inv = I)
	- phi_c = 0.5 (Constant)
	- phi_c_max = 1.0  => Saturation multiplier = 0.5
	- h_phi = 2.0
	- rho_s = 1.0
	- phi_s_0 = 3.0 * x  => grad(phi_s_0 / J) = [3.0, 0, 0] since J=1.0
	- test_action = 4.0 * x   => grad(test) = [4.0, 0, 0]

	Flux Q = 0.5 * 2.0 * 0.5 * I * [3.0, 0, 0] = [1.5, 0, 0]
	Residual = - (1.5 * 4.0) = -6.0
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_vec)
	problem_mock = MagicMock()
	problem_mock.kinematics = Kinematics(u)

	phi_c = dolfin.interpolate(dolfin.Constant(0.5), v_scalar)
	phi_c_max = dolfin.Constant(1.0)
	h_phi = dolfin.Constant(2.0)
	rho_s = dolfin.Constant(1.0)

	phi_s_expr = dolfin.Expression("3.0*x[0]", degree=1)
	phi_s_0 = dolfin.interpolate(phi_s_expr, v_scalar)

	test = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)

	op = SaturatedHaptotaxisFlux(
		phi_c=phi_c,  # type:  ignore
		phi_s_0=phi_s_0,  # Using the raw reference concentration here
		rho_s=rho_s,
		problem=problem_mock,
		h_phi=h_phi,
		phi_c_max=phi_c_max,
		test=test,
		measure=dx,
	)

	delta_expr = dolfin.Expression("4.0*x[0]", degree=1)
	delta_action = dolfin.interpolate(delta_expr, v_scalar)

	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	assert scalar_residual == pytest.approx(-6.0)


def test_haptotaxis_standard_assembly_saturated_state() -> None:
	"""Verify the anti-diffusion safety check for the standard flux.

	If phi_c (1.5) exceeds phi_c_max (1.0), the flux must be strictly 0.0.
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_vec)
	problem_mock = MagicMock()
	problem_mock.kinematics = Kinematics(u)

	phi_c = dolfin.interpolate(dolfin.Constant(1.5), v_scalar)  # Saturated state
	phi_c_max = dolfin.Constant(1.0)
	h_phi = dolfin.Constant(2.0)
	rho_s = dolfin.Constant(1.0)

	phi_s_expr = dolfin.Expression("3.0*x[0]", degree=1)
	phi_s_0 = dolfin.interpolate(phi_s_expr, v_scalar)

	test = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)

	op = SaturatedHaptotaxisFlux(
		phi_c=phi_c,  # type:  ignore
		phi_s_0=phi_s_0,
		rho_s=rho_s,
		problem=problem_mock,
		h_phi=h_phi,
		phi_c_max=phi_c_max,
		test=test,
		measure=dx,
	)

	delta_expr = dolfin.Expression("4.0*x[0]", degree=1)
	delta_action = dolfin.interpolate(delta_expr, v_scalar)

	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	assert scalar_residual == pytest.approx(0.0)


def test_haptotaxis_smooth_default_scale_factor_is_backward_compatible() -> None:
	"""scale_factor defaults to 1.0: every pre-existing caller keeps its exact prior residual.

	Reuses the same manufactured setup as test_haptotaxis_smooth_assembly_normal_state
	(unscaled result: -6.0).
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_vec)
	problem_mock = MagicMock()
	problem_mock.kinematics = Kinematics(u)

	phi_c = dolfin.interpolate(dolfin.Constant(0.5), v_scalar)
	phi_c_max = dolfin.Constant(1.0)
	h_phi = dolfin.Constant(2.0)
	rho_s = dolfin.Constant(1.0)
	phi_s_smooth = dolfin.interpolate(dolfin.Expression("3.0*x[0]", degree=1), v_scalar)

	test = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)

	op = SaturatedHaptotaxisFluxSmooth(
		phi_c=phi_c,  # type: ignore
		phi_s_smooth=phi_s_smooth,  # type: ignore
		rho_s=rho_s,
		problem=problem_mock,
		h_phi=h_phi,
		phi_c_max=phi_c_max,
		test=test,
		measure=dx,
	)
	assert op.scale_factor == pytest.approx(1.0)

	delta_action = dolfin.interpolate(dolfin.Expression("4.0*x[0]", degree=1), v_scalar)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	assert scalar_residual == pytest.approx(-6.0)


def test_haptotaxis_smooth_scale_factor_scales_the_assembled_residual() -> None:
	"""Assembling with scale_factor=k reproduces exactly k times the unscaled residual."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_vec)
	problem_mock = MagicMock()
	problem_mock.kinematics = Kinematics(u)

	phi_c = dolfin.interpolate(dolfin.Constant(0.5), v_scalar)
	phi_c_max = dolfin.Constant(1.0)
	h_phi = dolfin.Constant(2.0)
	rho_s = dolfin.Constant(1.0)
	phi_s_smooth = dolfin.interpolate(dolfin.Expression("3.0*x[0]", degree=1), v_scalar)

	test = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)
	k = 8.1e-4

	op = SaturatedHaptotaxisFluxSmooth(
		phi_c=phi_c,  # type: ignore
		phi_s_smooth=phi_s_smooth,  # type: ignore
		rho_s=rho_s,
		problem=problem_mock,
		h_phi=h_phi,
		phi_c_max=phi_c_max,
		test=test,
		measure=dx,
		scale_factor=k,
	)
	assert op.scale_factor == pytest.approx(k)

	delta_action = dolfin.interpolate(dolfin.Expression("4.0*x[0]", degree=1), v_scalar)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	assert scalar_residual == pytest.approx(k * -6.0)


def test_haptotaxis_standard_default_scale_factor_is_backward_compatible() -> None:
	"""scale_factor defaults to 1.0: every pre-existing caller keeps its exact prior residual.

	Reuses the same manufactured setup as test_haptotaxis_standard_assembly_normal_state
	(unscaled result: -6.0).
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_vec)
	problem_mock = MagicMock()
	problem_mock.kinematics = Kinematics(u)

	phi_c = dolfin.interpolate(dolfin.Constant(0.5), v_scalar)
	phi_c_max = dolfin.Constant(1.0)
	h_phi = dolfin.Constant(2.0)
	rho_s = dolfin.Constant(1.0)
	phi_s_0 = dolfin.interpolate(dolfin.Expression("3.0*x[0]", degree=1), v_scalar)

	test = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)

	op = SaturatedHaptotaxisFlux(
		phi_c=phi_c,  # type: ignore
		phi_s_0=phi_s_0,
		rho_s=rho_s,
		problem=problem_mock,
		h_phi=h_phi,
		phi_c_max=phi_c_max,
		test=test,
		measure=dx,
	)
	assert op.scale_factor == pytest.approx(1.0)

	delta_action = dolfin.interpolate(dolfin.Expression("4.0*x[0]", degree=1), v_scalar)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	assert scalar_residual == pytest.approx(-6.0)


def test_haptotaxis_standard_scale_factor_scales_the_assembled_residual() -> None:
	"""Assembling with scale_factor=k reproduces exactly k times the unscaled residual."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_vec)
	problem_mock = MagicMock()
	problem_mock.kinematics = Kinematics(u)

	phi_c = dolfin.interpolate(dolfin.Constant(0.5), v_scalar)
	phi_c_max = dolfin.Constant(1.0)
	h_phi = dolfin.Constant(2.0)
	rho_s = dolfin.Constant(1.0)
	phi_s_0 = dolfin.interpolate(dolfin.Expression("3.0*x[0]", degree=1), v_scalar)

	test = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)
	k = 5.7e-3

	op = SaturatedHaptotaxisFlux(
		phi_c=phi_c,  # type: ignore
		phi_s_0=phi_s_0,
		rho_s=rho_s,
		problem=problem_mock,
		h_phi=h_phi,
		phi_c_max=phi_c_max,
		test=test,
		measure=dx,
		scale_factor=k,
	)
	assert op.scale_factor == pytest.approx(k)

	delta_action = dolfin.interpolate(dolfin.Expression("4.0*x[0]", degree=1), v_scalar)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	assert scalar_residual == pytest.approx(k * -6.0)
