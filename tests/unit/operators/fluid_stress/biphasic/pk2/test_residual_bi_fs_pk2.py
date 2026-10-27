r"""Unit tests for the biphasic PK2 ``FluidStress``.

:class:`~fenicsoft.operators.fluid_stress.biphasic.pk2.FluidStress` (requires ``dolfin``, ``dolfin_mech``).

Manufactured case: unit cube, u = 0, p = 10, :math:`\delta\mathbf{u} = (x, y, z)`, so
:math:`\delta\mathbf{E} = \mathrm{sym}\,\nabla\delta\mathbf{u} = \mathbf{I}`:

.. math::
	-p J \mathbf{C}^{-1} : \delta\mathbf{E} = -10\, \mathbf{I} : \mathbf{I} = -30
"""

from typing import Any
from unittest.mock import MagicMock, patch

import dolfin
import pytest
from dolfin_mech.kinematics import Kinematics

from fenicsoft.operators.fluid_stress.biphasic.pk2 import FluidStress

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def mock_problem_objects() -> dict[str, MagicMock]:
	r"""Mocked kinematics (``E``, ``J``, ``C_inv``), pressure, displacement, test function and measure."""
	kin = MagicMock()
	kin.E = MagicMock()
	kin.J = MagicMock()
	kin.C_inv = MagicMock()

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


@patch("fenicsoft.operators.fluid_stress.biphasic.pk2.residual.dolfin.inner")
@patch("fenicsoft.operators.fluid_stress.biphasic.pk2.residual.dolfin.derivative")
def test_fluid_stress_construction(
	mock_dolfin_derivative: MagicMock,
	mock_dolfin_inner: MagicMock,
	mock_problem_objects: dict[str, Any],
) -> None:
	r"""The residual is ``inner(p J C_inv, derivative(E, u, test))``."""
	mock_dgreen_strain = MagicMock()
	mock_dolfin_derivative.return_value = mock_dgreen_strain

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

	# Verify the derivative of E w.r.t displacement in the direction of the test function
	mock_dolfin_derivative.assert_called_once_with(
		mock_problem_objects["kinematics"].E,
		mock_problem_objects["displacement"],
		mock_problem_objects["test"],
	)

	# Verify the inner product: inner(p * J * C_inv, dE)
	# The first argument is the compound multiplication (p * J * C_inv)
	assert mock_dolfin_inner.call_args_list[0][0][0] is not None
	assert mock_dolfin_inner.call_args_list[0][0][1] is mock_dgreen_strain


# =============================================================================
# Tests: Manufactured Solutions & Assembly
# =============================================================================


def test_fluid_stress_assembly_value() -> None:
	r"""Manufactured case (module docstring): residual -30."""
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

	assert scalar_residual == pytest.approx(-30.0, rel=1e-12, abs=0.0)


def test_fluid_stress_pk2_default_scale_factor_is_backward_compatible() -> None:
	r"""``scale_factor`` defaults to 1: unscaled residual -30."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_vec)
	kin = Kinematics(u)
	p = dolfin.interpolate(dolfin.Constant(10.0), v_scalar)

	test_u = dolfin.TestFunction(v_vec)
	dx = dolfin.Measure("dx", domain=mesh)

	op = FluidStress(kinematics=kin, function=p, displacement=u, test=test_u, measure=dx)
	assert op.scale_factor == pytest.approx(1.0, rel=1e-12, abs=0.0)

	delta_expr = dolfin.Expression(("x[0]", "x[1]", "x[2]"), degree=1)
	delta_action = dolfin.interpolate(delta_expr, v_vec)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	assert scalar_residual == pytest.approx(-30.0, rel=1e-12, abs=0.0)


def test_fluid_stress_pk2_scale_factor_scales_the_assembled_residual() -> None:
	r"""``scale_factor = k`` gives :math:`-30 k`."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	v_scalar = dolfin.FunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_vec)
	kin = Kinematics(u)
	p = dolfin.interpolate(dolfin.Constant(10.0), v_scalar)

	test_u = dolfin.TestFunction(v_vec)
	dx = dolfin.Measure("dx", domain=mesh)
	k = 6.1e-4

	op = FluidStress(kinematics=kin, function=p, displacement=u, test=test_u, measure=dx, scale_factor=k)
	assert op.scale_factor == pytest.approx(k, rel=1e-12, abs=0.0)

	delta_expr = dolfin.Expression(("x[0]", "x[1]", "x[2]"), degree=1)
	delta_action = dolfin.interpolate(delta_expr, v_vec)
	scalar_residual = dolfin.assemble(dolfin.action(op.res_form, delta_action))

	assert scalar_residual == pytest.approx(k * -30.0, rel=1e-12, abs=0.0)
