r"""Unit tests for the quadratic volumetric penalty. Requires ``dolfin``."""

from typing import Any, Callable

import dolfin
import numpy as np
import pytest
from dolfin_mech.kinematics import Kinematics

from fenicsoft.materials.volumetric import (
	QuadraticVolumetricPenalty,
	VolumetricPenaltyParameters,
)

KAPPA = 1000.0
GRAD_DEF = ((1.1, 0.05, 0.0), (0.02, 0.95, 0.03), (0.0, -0.04, 1.05))  # non-symmetric, J != 1


def _law(state: tuple[Kinematics, Any]) -> tuple[QuadraticVolumetricPenalty, Any]:
	r"""Quadratic penalty (:math:`\kappa = 1000`) on ``state = (kinematics, mesh)``."""
	kin, mesh = state
	return QuadraticVolumetricPenalty(kinematics=kin, parameters=VolumetricPenaltyParameters(kappa=KAPPA)), mesh


# =============================================================================
# Tests: Closed forms on a homogeneous deformation
# =============================================================================


def test_quadratic_penalty_values(
	deform: Callable[..., tuple[Kinematics, Any]],
	ref_kin: Callable[..., Any],
	mean: Callable[..., float],
	tensor_mean: Callable,
) -> None:
	r"""Closed forms on :data:`GRAD_DEF`.

	.. math::
		\Psi = \tfrac{\kappa}{2}(J - 1)^2, \quad \mathbf S = \kappa J(J - 1)\mathbf C^{-1}, \quad
		\mathbf P = \mathbf F\mathbf S, \quad \boldsymbol\sigma = \mathbf P\mathbf F^T/J = \kappa(J - 1)\mathbf I
	"""
	law, mesh = _law(deform(GRAD_DEF))
	ref = ref_kin(GRAD_DEF)
	pk2 = KAPPA * ref.J * (ref.J - 1.0) * ref.C_inv

	assert mean(law.ener, mesh) == pytest.approx(0.5 * KAPPA * (ref.J - 1.0) ** 2, rel=1e-12, abs=0.0)
	np.testing.assert_allclose(tensor_mean(law.pk2, mesh), pk2, rtol=1e-12, atol=1e-12)
	np.testing.assert_allclose(tensor_mean(law.pk1, mesh), ref.F @ pk2, rtol=1e-12, atol=1e-12)
	np.testing.assert_allclose(tensor_mean(law.cauchy, mesh), KAPPA * (ref.J - 1.0) * ref.I, rtol=1e-12, atol=1e-12)


def test_quadratic_penalty_stress_free_reference(
	dilate: Callable[[float], tuple[Kinematics, Any]], mean: Callable[..., float], tensor_mean: Callable
) -> None:
	r""":math:`J = 1`: :math:`\Psi = 0`, :math:`\mathbf S = \mathbf 0`."""
	law, mesh = _law(dilate(1.0))
	assert mean(law.ener, mesh) == pytest.approx(0.0, rel=0.0, abs=1e-12)
	np.testing.assert_allclose(tensor_mean(law.pk2, mesh), np.zeros((3, 3)), rtol=0.0, atol=1e-12)


def test_quadratic_penalty_pk1_derives_from_energy(
	deform: Callable[..., tuple[Kinematics, Any]], virtual_work: Callable
) -> None:
	r""":math:`D\Psi[\mathbf u](\delta\mathbf u) = \int \mathbf P : \nabla\delta\mathbf u` (UFL derivative)."""
	energy_derivative, work = virtual_work(*_law(deform(GRAD_DEF)))
	assert energy_derivative == pytest.approx(work, rel=1e-12, abs=1e-12)


# =============================================================================
# Tests: Manufactured Solutions & Assembly
# =============================================================================


def test_quadratic_penalty_assembly_value() -> None:
	r"""Residual for F = 2I, kappa = 1, du = x is :math:`3\kappa s^2(s^3 - 1) = 84` (s = 2)."""
	mesh = dolfin.UnitCubeMesh(1, 1, 1)
	v_vec = dolfin.VectorFunctionSpace(mesh, "CG", 1)

	kappa_val = 1.0
	params = VolumetricPenaltyParameters(kappa=dolfin.Constant(kappa_val))

	# We double the size of the cube: s = 2.0
	s = 2.0
	u_expr = dolfin.Expression(("(s-1)*x[0]", "(s-1)*x[1]", "(s-1)*x[2]"), s=s, degree=1)
	u_field = dolfin.project(u_expr, v_vec)

	kin = Kinematics(u_field)
	law = QuadraticVolumetricPenalty(kinematics=kin, parameters=params)

	# Internal work: S : dE * dx
	test_u = dolfin.TestFunction(v_vec)
	res_form = dolfin.inner(law.pk2, dolfin.derivative(kin.E, u_field, test_u)) * dolfin.dx

	# Action with delta_u = [x, y, z]
	delta_u = dolfin.interpolate(dolfin.Expression(("x[0]", "x[1]", "x[2]"), degree=1), v_vec)
	val = dolfin.assemble(dolfin.action(res_form, delta_u))

	assert val == pytest.approx(84.0, rel=1e-10)
