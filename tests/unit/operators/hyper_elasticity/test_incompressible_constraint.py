r"""Unit tests for ``VolumetricConstraint``, residual :math:`-(J - 1)\,\delta p`.

:class:`~fenicsoft.operators.hyper_elasticity.VolumetricConstraint` (requires ``dolfin``, ``dolfin_mech``).
"""

from typing import Any, Tuple

import dolfin
import dolfin_mech
import numpy as np
import pytest

from fenicsoft.operators.hyper_elasticity import VolumetricConstraint


@pytest.fixture
def setup_fenics_environment() -> Tuple[
	dolfin.Mesh,
	dolfin.Function,
	dolfin_mech.kinematics.Kinematics,
	Any,
	dolfin.Measure,
]:
	r"""``(mesh, u, kinematics, p_test, dx)`` on a CG1 unit cube."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)

	v_space = dolfin.VectorFunctionSpace(mesh, "CG", 1)
	p_space = dolfin.FunctionSpace(mesh, "CG", 1)

	u = dolfin.Function(v_space)
	kinematics = dolfin_mech.kinematics.Kinematics(U=u)

	p_test = dolfin.TestFunction(p_space)
	dx = dolfin.Measure("dx", domain=mesh)

	return mesh, u, kinematics, p_test, dx


def test_volumetric_constraint_initialization(
	setup_fenics_environment: Tuple[
		dolfin.Mesh,
		dolfin.Function,
		dolfin_mech.kinematics.Kinematics,
		Any,
		dolfin.Measure,
	],
) -> None:
	r"""The operator stores ``measure`` and builds ``res_form``."""
	_, _, kinematics, p_test, dx = setup_fenics_environment

	operator = VolumetricConstraint(kinematics=kinematics, p_test=p_test, measure=dx)

	assert operator.measure == dx
	assert hasattr(operator, "res_form"), "Operator is missing the 'res_form' attribute."
	assert operator.res_form is not None, "Residual form should not be None."


def test_volumetric_constraint_undeformed_state(
	setup_fenics_environment: Tuple[
		dolfin.Mesh,
		dolfin.Function,
		dolfin_mech.kinematics.Kinematics,
		Any,
		dolfin.Measure,
	],
) -> None:
	r"""With u = 0 (:math:`J = 1`) the residual vector is 0."""
	_, u, kinematics, p_test, dx = setup_fenics_environment

	# Ensure displacement is zero
	u.vector()[:] = 0.0

	operator = VolumetricConstraint(kinematics=kinematics, p_test=p_test, measure=dx)
	assembled_res = dolfin.assemble(operator.res_form)

	# The L2 norm of the assembled residual vector should be 0.0
	assert np.isclose(assembled_res.norm("l2"), 0.0, rtol=1e-12, atol=1e-12), "Residual must be zero when J=1."


def test_volumetric_constraint_expanded_state(
	setup_fenics_environment: Tuple[
		dolfin.Mesh,
		dolfin.Function,
		dolfin_mech.kinematics.Kinematics,
		Any,
		dolfin.Measure,
	],
) -> None:
	r"""With :math:`\mathbf{u} = \mathbf{X}` (:math:`J = 8`) the residual entries sum to :math:`-(8 - 1) = -7`."""
	_, u, kinematics, p_test, dx = setup_fenics_environment

	# Apply uniform expansion u = (X, Y, Z)
	expansion_expr = dolfin.Expression(("x[0]", "x[1]", "x[2]"), degree=1)
	u.interpolate(expansion_expr)

	operator = VolumetricConstraint(kinematics=kinematics, p_test=p_test, measure=dx)
	assembled_res = dolfin.assemble(operator.res_form)

	# Sum of the assembled vector should be -(J - 1) * Volume = -(8 - 1) * 1.0 = -7.0
	total_residual_sum = assembled_res.sum()

	assert np.isclose(total_residual_sum, -7.0, rtol=1e-12, atol=0.0), (
		f"Expected residual sum of -7.0, but got {total_residual_sum:.4f}"
	)


def test_volumetric_constraint_default_scale_factor_is_backward_compatible(
	setup_fenics_environment: Tuple[
		dolfin.Mesh,
		dolfin.Function,
		dolfin_mech.kinematics.Kinematics,
		Any,
		dolfin.Measure,
	],
) -> None:
	r"""``scale_factor`` defaults to 1: expanded case sums to -7."""
	_, u, kinematics, p_test, dx = setup_fenics_environment

	expansion_expr = dolfin.Expression(("x[0]", "x[1]", "x[2]"), degree=1)
	u.interpolate(expansion_expr)

	operator = VolumetricConstraint(kinematics=kinematics, p_test=p_test, measure=dx)
	assert operator.scale_factor == pytest.approx(1.0, rel=1e-12, abs=0.0)

	assembled_res = dolfin.assemble(operator.res_form)
	assert np.isclose(assembled_res.sum(), -7.0, rtol=1e-12, atol=0.0)


def test_volumetric_constraint_scale_factor_scales_the_assembled_residual(
	setup_fenics_environment: Tuple[
		dolfin.Mesh,
		dolfin.Function,
		dolfin_mech.kinematics.Kinematics,
		Any,
		dolfin.Measure,
	],
) -> None:
	r"""``scale_factor = k`` gives the sum :math:`-7 k`."""
	_, u, kinematics, p_test, dx = setup_fenics_environment
	k = 2.5e-1

	expansion_expr = dolfin.Expression(("x[0]", "x[1]", "x[2]"), degree=1)
	u.interpolate(expansion_expr)

	operator = VolumetricConstraint(kinematics=kinematics, p_test=p_test, measure=dx, scale_factor=k)
	assert operator.scale_factor == pytest.approx(k, rel=1e-12, abs=0.0)

	assembled_res = dolfin.assemble(operator.res_form)
	assert np.isclose(assembled_res.sum(), -k * 7.0, rtol=1e-12, atol=0.0)


def test_volumetric_constraint_is_the_pressure_derivative_of_the_multiplier_term(
	setup_fenics_environment: Tuple[
		dolfin.Mesh,
		dolfin.Function,
		dolfin_mech.kinematics.Kinematics,
		Any,
		dolfin.Measure,
	],
) -> None:
	r""":math:`R_p = \partial_p \int -p (J - 1)`: same sign as the multiplier term of the incompressible law.

	Checked on a non-homogeneous deformation (:math:`\mathbf{u} = (0.1 x y, 0.2 y z, 0.05 x z)`), so that the
	residual vector is not trivially proportional to the lumped mass.
	"""
	_, u, kinematics, p_test, dx = setup_fenics_environment

	u.interpolate(dolfin.Expression(("0.1*x[0]*x[1]", "0.2*x[1]*x[2]", "0.05*x[0]*x[2]"), degree=2))

	p = dolfin.Function(p_test.function_space())
	multiplier_energy = -p * (kinematics.J - 1.0) * dx

	operator = VolumetricConstraint(kinematics=kinematics, p_test=p_test, measure=dx)
	residual = dolfin.assemble(operator.res_form).get_local()
	expected = dolfin.assemble(dolfin.derivative(multiplier_energy, p, p_test)).get_local()

	assert np.linalg.norm(expected) > 0.0
	np.testing.assert_allclose(residual, expected, rtol=1e-12, atol=1e-14)
