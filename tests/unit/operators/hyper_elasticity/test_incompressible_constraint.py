"""Unit tests for the VolumetricConstraint operator.

This module tests the strict incompressibility constraint residual assembly
using FEniCS and dolfin_mech.
"""

from typing import Any, Tuple

import dolfin
import dolfin_mech
import numpy as np
import pytest

# Adjust this import based on your project's actual structure
from fenicsoft.operators.hyper_elasticity import VolumetricConstraint


@pytest.fixture
def setup_fenics_environment() -> (
	Tuple[
		dolfin.Mesh,
		dolfin.Function,
		dolfin_mech.kinematics.Kinematics,
		Any,
		dolfin.Measure,
	]
):
	r"""Provide a minimal FEniCS environment for testing mechanics operators.

	Creates a 3D unit cube mesh, a vector function space for displacement,
	a scalar function space for pressure, and the integration measure.

	Returns:
	    Tuple containing:
	        - The computational mesh.
	        - The displacement function (:math:`\mathbf{u}`).
	        - The kinematics object.
	        - The pressure test function (:math:`\delta p`).
	        - The integration measure (:math:`dx`).
	"""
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
	"""Verify that the VolumetricConstraint initializes with the correct attributes.

	Args:
	    setup_fenics_environment: The FEniCS fixture.
	"""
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
	r"""Verify that the residual is strictly zero for an undeformed state.

	When displacement :math:`\mathbf{u} = \mathbf{0}`, the deformation gradient
	is the identity :math:`\mathbf{F} = \mathbf{I}`, meaning the Jacobian
	:math:`J = 1`. Consequently, the residual :math:`(J - 1) \delta p` must assemble
	to a null vector.

	Args:
	    setup_fenics_environment: The FEniCS fixture.
	"""
	_, u, kinematics, p_test, dx = setup_fenics_environment

	# Ensure displacement is zero
	u.vector()[:] = 0.0

	operator = VolumetricConstraint(kinematics=kinematics, p_test=p_test, measure=dx)
	assembled_res = dolfin.assemble(operator.res_form)

	# The L2 norm of the assembled residual vector should be 0.0
	assert np.isclose(assembled_res.norm("l2"), 0.0), "Residual must be zero when J=1."


def test_volumetric_constraint_expanded_state(
	setup_fenics_environment: Tuple[
		dolfin.Mesh,
		dolfin.Function,
		dolfin_mech.kinematics.Kinematics,
		Any,
		dolfin.Measure,
	],
) -> None:
	r"""Verify that the residual computes correctly for a volumetric expansion.

	If we apply a uniform displacement field :math:`\mathbf{u}(\mathbf{X}) = \mathbf{X}`,
	the current coordinates become :math:`\mathbf{x} = 2\mathbf{X}`.
	This yields :math:`\mathbf{F} = 2\mathbf{I}` and :math:`J = 8`.
	The residual form integrates to :math:`\int (8 - 1) \delta p \, dx = 7 \int \delta p \, dx`.

	For CG1 elements on a unit volume, the sum of the integrated test functions
	equals the total volume (1.0). Therefore, the sum of the residual vector
	components must equal exactly 7.0.

	Args:
	    setup_fenics_environment: The FEniCS fixture.
	"""
	_, u, kinematics, p_test, dx = setup_fenics_environment

	# Apply uniform expansion u = (X, Y, Z)
	expansion_expr = dolfin.Expression(("x[0]", "x[1]", "x[2]"), degree=1)
	u.interpolate(expansion_expr)

	operator = VolumetricConstraint(kinematics=kinematics, p_test=p_test, measure=dx)
	assembled_res = dolfin.assemble(operator.res_form)

	# Sum of the assembled vector should be (J - 1) * Volume = (8 - 1) * 1.0 = 7.0
	total_residual_sum = assembled_res.sum()

	assert np.isclose(total_residual_sum, 7.0), f"Expected residual sum of 7.0, but got {total_residual_sum:.4f}"


def test_volumetric_constraint_default_scale_factor_is_backward_compatible(
	setup_fenics_environment: Tuple[
		dolfin.Mesh,
		dolfin.Function,
		dolfin_mech.kinematics.Kinematics,
		Any,
		dolfin.Measure,
	],
) -> None:
	"""scale_factor defaults to 1.0: every pre-existing caller keeps its exact prior residual.

	Reuses the same manufactured setup as test_volumetric_constraint_expanded_state
	(unscaled residual sum: 7.0).

	Args:
	    setup_fenics_environment: The FEniCS fixture.
	"""
	_, u, kinematics, p_test, dx = setup_fenics_environment

	expansion_expr = dolfin.Expression(("x[0]", "x[1]", "x[2]"), degree=1)
	u.interpolate(expansion_expr)

	operator = VolumetricConstraint(kinematics=kinematics, p_test=p_test, measure=dx)
	assert operator.scale_factor == pytest.approx(1.0)

	assembled_res = dolfin.assemble(operator.res_form)
	assert np.isclose(assembled_res.sum(), 7.0)


def test_volumetric_constraint_scale_factor_scales_the_assembled_residual(
	setup_fenics_environment: Tuple[
		dolfin.Mesh,
		dolfin.Function,
		dolfin_mech.kinematics.Kinematics,
		Any,
		dolfin.Measure,
	],
) -> None:
	"""Assembling with scale_factor=k reproduces exactly k times the unscaled residual.

	Args:
	    setup_fenics_environment: The FEniCS fixture.
	"""
	_, u, kinematics, p_test, dx = setup_fenics_environment
	k = 2.5e-1

	expansion_expr = dolfin.Expression(("x[0]", "x[1]", "x[2]"), degree=1)
	u.interpolate(expansion_expr)

	operator = VolumetricConstraint(kinematics=kinematics, p_test=p_test, measure=dx, scale_factor=k)
	assert operator.scale_factor == pytest.approx(k)

	assembled_res = dolfin.assemble(operator.res_form)
	assert np.isclose(assembled_res.sum(), k * 7.0)
