r"""Unit tests for the triphasic PK2 ``FluidStress``.

:class:`~fenicsoft.operators.fluid_stress.triphasic.pk2.FluidStress` (requires ``dolfin``, ``dolfin_mech``).

Manufactured case: unit cube, u = 0, p = 10, :math:`\phi_c = 0.2`, :math:`\delta\mathbf{u} = (x, y, z)`, so
:math:`\delta\mathbf{C} = \delta\mathbf{F}^T \mathbf{F} + \mathbf{F}^T \delta\mathbf{F} = 2\mathbf{I}`:

.. math::
	\tfrac{1}{2} \mathbf{S}_f : \delta\mathbf{C}, \quad \mathbf{S}_f = -p (J - \phi_c) \mathbf{C}^{-1} = -8\mathbf{I}
	\quad \Rightarrow \quad -24
"""

from typing import Any
from unittest.mock import MagicMock, patch

import dolfin
import pytest
from dolfin_mech.kinematics import Kinematics

from fenicsoft.operators.fluid_stress.triphasic.pk2 import FluidStress

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def mock_problem_objects() -> dict[str, MagicMock]:
	r"""Mocked kinematics, pressure, ``phi_c``, test function and measure."""
	kin = MagicMock()
	kin.F = MagicMock()
	kin.J = MagicMock()
	kin.C_inv = MagicMock()

	return {
		"kinematics": kin,
		"function": MagicMock(),  # Pressure field (p)
		"phi_c": MagicMock(),  # Reference cell volume fraction
		"test": MagicMock(),  # Test function (delta u)
		"measure": MagicMock(),  # dx
	}


# =============================================================================
# Tests: UFL Graph Construction (Mocks)
# =============================================================================


@patch("fenicsoft.operators.fluid_stress.triphasic.pk2.residual.dolfin.inner")
@patch("fenicsoft.operators.fluid_stress.triphasic.pk2.residual.dolfin.grad")
def test_fluid_stress_explicit_pk2_construction(
	mock_dolfin_grad: MagicMock,
	mock_dolfin_inner: MagicMock,
	mock_problem_objects: dict[str, Any],
) -> None:
	r"""The residual builds :math:`\delta\mathbf{C}` from ``grad(test)`` and calls ``inner(S_f, delta_C)``."""
	mock_grad_test = MagicMock()
	mock_dolfin_grad.return_value = mock_grad_test

	mock_inner_result = MagicMock()
	mock_dolfin_inner.return_value = mock_inner_result

	op = FluidStress(
		kinematics=mock_problem_objects["kinematics"],
		function=mock_problem_objects["function"],
		phi_c=mock_problem_objects["phi_c"],
		test=mock_problem_objects["test"],
		measure=mock_problem_objects["measure"],
	)

	assert op.measure is mock_problem_objects["measure"]
	assert op.res_form is not None

	# Verify the spatial gradient of the test function (dF)
	mock_dolfin_grad.assert_called_once_with(mock_problem_objects["test"])

	# Verify the inner product is called.
	# We can't easily assert the exact algebraic tree of overloaded operators (+, *, .T),
	# but we verify that `inner` was called with two arguments (S_fluid, delta_C).
	assert mock_dolfin_inner.call_args_list[0][0][0] is not None
	assert mock_dolfin_inner.call_args_list[0][0][1] is not None


# =============================================================================
# Tests: Manufactured Solutions & Assembly
# =============================================================================


def test_fluid_stress_explicit_pk2_assembly_value() -> None:
	r"""Manufactured case (module docstring): residual -24, as in PK1."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)

	# Setup trivial kinematics (displacement = 0)
	u = dolfin.Function(v_vec)
	kin = Kinematics(u)

	# Setup fields
	p = dolfin.interpolate(dolfin.Constant(10.0), v_scalar)
	phi_c = dolfin.interpolate(dolfin.Constant(0.2), v_scalar)

	test_u = dolfin.TestFunction(v_vec)
	dx = dolfin.Measure("dx", domain=mesh)

	op = FluidStress(
		kinematics=kin,
		function=p,
		phi_c=phi_c,
		test=test_u,
		measure=dx,
	)

	# Apply a controlled test field (delta_u = [x, y, z])
	delta_expr = dolfin.Expression(("x[0]", "x[1]", "x[2]"), degree=1)
	delta_action = dolfin.interpolate(delta_expr, v_vec)

	# action() resolves the weak form into a computable scalar
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	# Expecting -24.0, perfectly matching the physics of the implicit formulations!
	assert scalar_residual == pytest.approx(-24.0, rel=1e-12, abs=0.0)


def test_fluid_stress_explicit_pk2_default_scale_factor_is_backward_compatible() -> None:
	r"""``scale_factor`` defaults to 1: unscaled residual -24."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_vec)
	kin = Kinematics(u)
	p = dolfin.interpolate(dolfin.Constant(10.0), v_scalar)
	phi_c = dolfin.interpolate(dolfin.Constant(0.2), v_scalar)

	test_u = dolfin.TestFunction(v_vec)
	dx = dolfin.Measure("dx", domain=mesh)

	op = FluidStress(kinematics=kin, function=p, phi_c=phi_c, test=test_u, measure=dx)
	assert op.scale_factor == pytest.approx(1.0, rel=1e-12, abs=0.0)

	delta_expr = dolfin.Expression(("x[0]", "x[1]", "x[2]"), degree=1)
	delta_action = dolfin.interpolate(delta_expr, v_vec)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	assert scalar_residual == pytest.approx(-24.0, rel=1e-12, abs=0.0)


def test_fluid_stress_explicit_pk2_scale_factor_scales_the_assembled_residual() -> None:
	r"""``scale_factor = k`` gives :math:`-24 k`."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_vec)
	kin = Kinematics(u)
	p = dolfin.interpolate(dolfin.Constant(10.0), v_scalar)
	phi_c = dolfin.interpolate(dolfin.Constant(0.2), v_scalar)

	test_u = dolfin.TestFunction(v_vec)
	dx = dolfin.Measure("dx", domain=mesh)
	k = 2.8e-3

	op = FluidStress(kinematics=kin, function=p, phi_c=phi_c, test=test_u, measure=dx, scale_factor=k)
	assert op.scale_factor == pytest.approx(k, rel=1e-12, abs=0.0)

	delta_expr = dolfin.Expression(("x[0]", "x[1]", "x[2]"), degree=1)
	delta_action = dolfin.interpolate(delta_expr, v_vec)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	assert scalar_residual == pytest.approx(k * -24.0, rel=1e-12, abs=0.0)
