r"""Unit tests for ``SaturatedHaptotaxisFlux`` and ``SaturatedHaptotaxisFluxSmooth``.

:class:`~fenicsoft.operators.cell.SaturatedHaptotaxisFlux`,
:class:`~fenicsoft.operators.cell.SaturatedHaptotaxisFluxSmooth` (requires ``dolfin``, ``dolfin_mech``).

Manufactured case: unit cube, u = 0, :math:`\phi_c = 0.5`, :math:`\phi_{c,max} = 1`, :math:`h_\phi = 2`,
:math:`\rho_s = 1`, substrate :math:`3x`, test :math:`4x`:

.. math::
	\mathbf{Q} = (1 - \phi_c/\phi_{c,max})\, h_\phi \phi_c \mathbf{C}^{-1} \nabla(\rho_s \phi_s) = (1.5, 0, 0),
	\qquad -\mathbf{Q} \cdot \nabla\delta = -6
"""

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
	r"""1x1x1 unit cube mesh."""
	return dolfin.UnitCubeMesh(1, 1, 1)


@pytest.fixture
def mock_problem() -> MagicMock:
	r"""Mocked problem with :math:`J = 1` and :math:`\mathbf{C}^{-1} = \mathbf{I}`."""
	problem = MagicMock()
	kin = MagicMock()
	kin.J = dolfin.Constant(1.0)
	kin.C_inv = dolfin.Identity(3)
	problem.kinematics = kin
	return problem


@pytest.fixture
def mock_dolfin_objects(mesh) -> dict[str, Any]:  # type:ignore
	r"""Constant fields, CG1 test function and ``dx`` on :func:`mesh`."""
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
	r"""``SaturatedHaptotaxisFluxSmooth`` builds ``Q`` with a ``conditional`` and two ``grad`` calls."""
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
	r"""Smooth flux, manufactured case (module docstring): residual -6."""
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

	assert scalar_residual == pytest.approx(-6.0, rel=1e-12, abs=0.0)


def test_haptotaxis_smooth_assembly_saturated_state() -> None:
	r"""Smooth flux with :math:`\phi_c = 1.5 > \phi_{c,max} = 1`: the flux is clipped to 0."""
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
	assert scalar_residual == pytest.approx(0.0, rel=0.0, abs=1e-12)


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
	r"""``SaturatedHaptotaxisFlux`` builds ``Q`` with a ``conditional``."""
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
	r"""Standard flux, manufactured case (module docstring): residual -6."""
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

	assert scalar_residual == pytest.approx(-6.0, rel=1e-12, abs=0.0)


def test_haptotaxis_standard_assembly_saturated_state() -> None:
	r"""Standard flux with :math:`\phi_c = 1.5 > \phi_{c,max} = 1`: the flux is clipped to 0."""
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

	assert scalar_residual == pytest.approx(0.0, rel=0.0, abs=1e-12)


def test_haptotaxis_smooth_default_scale_factor_is_backward_compatible() -> None:
	r"""Smooth flux ``scale_factor`` defaults to 1: unscaled residual -6."""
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
	assert op.scale_factor == pytest.approx(1.0, rel=1e-12, abs=0.0)

	delta_action = dolfin.interpolate(dolfin.Expression("4.0*x[0]", degree=1), v_scalar)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	assert scalar_residual == pytest.approx(-6.0, rel=1e-12, abs=0.0)


def test_haptotaxis_smooth_scale_factor_scales_the_assembled_residual() -> None:
	r"""Smooth flux with ``scale_factor = k`` gives :math:`-6 k`."""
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
	assert op.scale_factor == pytest.approx(k, rel=1e-12, abs=0.0)

	delta_action = dolfin.interpolate(dolfin.Expression("4.0*x[0]", degree=1), v_scalar)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	assert scalar_residual == pytest.approx(k * -6.0, rel=1e-12, abs=0.0)


def test_haptotaxis_standard_default_scale_factor_is_backward_compatible() -> None:
	r"""Standard flux ``scale_factor`` defaults to 1: unscaled residual -6."""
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
	assert op.scale_factor == pytest.approx(1.0, rel=1e-12, abs=0.0)

	delta_action = dolfin.interpolate(dolfin.Expression("4.0*x[0]", degree=1), v_scalar)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	assert scalar_residual == pytest.approx(-6.0, rel=1e-12, abs=0.0)


def test_haptotaxis_standard_scale_factor_scales_the_assembled_residual() -> None:
	r"""Standard flux with ``scale_factor = k`` gives :math:`-6 k`."""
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
	assert op.scale_factor == pytest.approx(k, rel=1e-12, abs=0.0)

	delta_action = dolfin.interpolate(dolfin.Expression("4.0*x[0]", degree=1), v_scalar)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	assert scalar_residual == pytest.approx(k * -6.0, rel=1e-12, abs=0.0)
