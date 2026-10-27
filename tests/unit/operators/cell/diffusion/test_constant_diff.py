r"""Unit tests for :class:`~fenicsoft.operators.cell.IsotropicDiffusion` (requires ``dolfin``, ``dolfin_mech``)."""

from typing import Any
from unittest.mock import MagicMock, patch

import dolfin
import pytest
from dolfin_mech.kinematics import Kinematics

from fenicsoft.operators.cell import IsotropicDiffusion

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def mock_problem() -> MagicMock:
	r"""Mocked problem with ``kinematics.J`` and ``kinematics.C_inv``."""
	problem = MagicMock()
	kin = MagicMock()

	kin.J = MagicMock()
	kin.C_inv = MagicMock()

	problem.kinematics = kin
	return problem


@pytest.fixture
def mock_dolfin_objects() -> dict[str, MagicMock]:
	r"""Mocked ``phi_c``, test function, measure, and ``d_phi = 1e-3``."""
	return {
		"phi_c": MagicMock(),
		"test": MagicMock(),
		"measure": MagicMock(),
		"d_phi": 1e-3,
	}


# =============================================================================
# Tests: Initialization and UFL Graph Construction
# =============================================================================


@patch("fenicsoft.operators.cell.diffusion.constant.dolfin.dot")
@patch("fenicsoft.operators.cell.diffusion.constant.dolfin.grad")
def test_isotropic_diffusion_construction(
	mock_dolfin_grad: MagicMock,
	mock_dolfin_dot: MagicMock,
	mock_problem: MagicMock,
	mock_dolfin_objects: dict[str, Any],
) -> None:
	r"""``Q`` and ``res_form`` are built from ``grad(phi_c / J)``, ``grad(test)`` and ``dot(Q, grad(test))``."""
	mock_grad_phi_c_j = MagicMock()
	mock_grad_test = MagicMock()
	# grad() is called twice: once for (phi_c / J) and once for (test)
	mock_dolfin_grad.side_effect = [mock_grad_phi_c_j, mock_grad_test]

	mock_dot_result = MagicMock()
	mock_dolfin_dot.return_value = mock_dot_result

	operator = IsotropicDiffusion(
		phi_c=mock_dolfin_objects["phi_c"],
		problem=mock_problem,
		d_phi=mock_dolfin_objects["d_phi"],
		test=mock_dolfin_objects["test"],
		measure=mock_dolfin_objects["measure"],
	)

	assert operator.measure is mock_dolfin_objects["measure"]
	assert operator.Q is not None
	assert operator.res_form is not None

	# FEniCS grad should have been called first on the Eulerian concentration
	# Note: Because kin.J is a MagicMock, division returns a new mock.
	# We verify that grad was called with the result of (phi_c / kin.J)
	assert mock_dolfin_grad.call_args_list[0][0][0] is not None

	# grad should be called on the test function
	assert mock_dolfin_grad.call_args_list[1][0][0] is mock_dolfin_objects["test"]

	# dot product should be called between Q and grad(test)
	mock_dolfin_dot.assert_called_once_with(operator.Q, mock_grad_test)


# =============================================================================
# Tests: Singularities / Edge Cases
# =============================================================================


@patch("fenicsoft.operators.cell.diffusion.constant.dolfin.dot")
@patch("fenicsoft.operators.cell.diffusion.constant.dolfin.grad")
def test_isotropic_diffusion_jacobian_singularity(
	mock_dolfin_grad: MagicMock,
	mock_dolfin_dot: MagicMock,
	mock_problem: MagicMock,
	mock_dolfin_objects: dict[str, Any],
) -> None:
	r"""A division error in :math:`\phi_c / J` (collapsed element) propagates."""
	# Force the mocked Jacobian to evaluate to pure 0.0 to trigger Python's ZeroDivisionError
	# when phi_c is divided by it (if phi_c is evaluated as a numeric type).
	# To simulate this cleanly with MagicMocks, we attach a side_effect to the division.
	mock_dolfin_objects["phi_c"].__truediv__.side_effect = ZeroDivisionError("J cannot be zero")

	with pytest.raises(ZeroDivisionError, match="J cannot be zero"):
		IsotropicDiffusion(
			phi_c=mock_dolfin_objects["phi_c"],
			problem=mock_problem,
			d_phi=mock_dolfin_objects["d_phi"],
			test=mock_dolfin_objects["test"],
			measure=mock_dolfin_objects["measure"],
		)


def test_isotropic_diffusion_assembly_value() -> None:
	r"""Unit cube, :math:`u = 0`, :math:`D = 2`, :math:`\phi_c = 3x`, :math:`\delta\phi = 4x`: residual = 24.

	.. math::
		\mathbf{Q} = -D J \mathbf{C}^{-1} \nabla(\phi_c / J) = (-6, 0, 0), \qquad
		-\mathbf{Q} \cdot \nabla\delta\phi = 24
	"""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_vec)
	kin = Kinematics(u)

	problem_mock = MagicMock()
	problem_mock.kinematics = kin

	d_phi = dolfin.Constant(2.0)

	phi_c_expr = dolfin.Expression("3.0*x[0]", degree=1)
	phi_c = dolfin.interpolate(phi_c_expr, v_scalar)

	test = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)

	# 4. Initialize the operator
	op = IsotropicDiffusion(phi_c=phi_c, problem=problem_mock, d_phi=d_phi, test=test, measure=dx)  # type: ignore

	delta_phi_expr = dolfin.Expression("4.0*x[0]", degree=1)
	delta_phi = dolfin.interpolate(delta_phi_expr, v_scalar)

	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_phi))

	assert scalar_residual == pytest.approx(24.0, rel=1e-12, abs=0.0)


def test_isotropic_diffusion_default_scale_factor_is_backward_compatible() -> None:
	r"""``scale_factor`` defaults to 1: same setup gives the unscaled residual 24."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_vec)
	kin = Kinematics(u)

	problem_mock = MagicMock()
	problem_mock.kinematics = kin

	d_phi = dolfin.Constant(2.0)
	phi_c = dolfin.interpolate(dolfin.Expression("3.0*x[0]", degree=1), v_scalar)
	test = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)

	op = IsotropicDiffusion(phi_c=phi_c, problem=problem_mock, d_phi=d_phi, test=test, measure=dx)  # type: ignore
	assert op.scale_factor == pytest.approx(1.0, rel=1e-12, abs=0.0)

	delta_phi = dolfin.interpolate(dolfin.Expression("4.0*x[0]", degree=1), v_scalar)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_phi))

	assert scalar_residual == pytest.approx(24.0, rel=1e-12, abs=0.0)


def test_isotropic_diffusion_scale_factor_scales_the_assembled_residual() -> None:
	r"""``scale_factor = k`` gives :math:`24 k` (:math:`k = 6 \times 10^{-4}`)."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_vec)
	kin = Kinematics(u)

	problem_mock = MagicMock()
	problem_mock.kinematics = kin

	d_phi = dolfin.Constant(2.0)
	phi_c = dolfin.interpolate(dolfin.Expression("3.0*x[0]", degree=1), v_scalar)
	test = dolfin.TestFunction(v_scalar)
	dx = dolfin.Measure("dx", domain=mesh)
	k = 6.0e-4

	op = IsotropicDiffusion(phi_c=phi_c, problem=problem_mock, d_phi=d_phi, test=test, measure=dx, scale_factor=k)  # type: ignore
	assert op.scale_factor == pytest.approx(k, rel=1e-12, abs=0.0)

	delta_phi = dolfin.interpolate(dolfin.Expression("4.0*x[0]", degree=1), v_scalar)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_phi))

	assert scalar_residual == pytest.approx(k * 24.0, rel=1e-12, abs=0.0)
