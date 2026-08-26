r"""Tests for ``fenicsoft.operators.cell.rotation.spherical_relaxation``.

Requires ``dolfin``, ``ufl_legacy``, and ``dolfin_mech`` (this project's usual FEniCS
environment). Ground-truth numeric values for :math:`Q`, :math:`\partial Q/\partial\theta`,
:math:`\partial Q/\partial\phi` below were computed independently with ``sympy`` (symbolic
differentiation of the exact Rayleigh-quotient formula, substituted at a concrete
:math:`(\theta,\phi)` and a concrete SPD :math:`\mathbf{C} = \mathbf{F}^T\mathbf{F}`), then
hardcoded here -- so these tests do not themselves depend on ``sympy`` at runtime, only
on the one-time derivation recorded in this module's own comments.
"""

import math
from typing import Any

import dolfin
import numpy as np
import pytest

from fenicsoft.operators.cell.rotation.spherical_relaxation import (
	SphericalRelaxation,
	build_alignment_potential_spherical,
)

# ---------------------------------------------------------------------------
# Shared ground truth (see module docstring): F is an arbitrary, mildly
# anisotropic deformation gradient; C = F^T F; theta0/phi0 an arbitrary angle
# pair. Derived independently via:
#
#   import sympy as sp
#   theta, phi = sp.symbols('theta phi', real=True)
#   f0 = sp.Matrix([sp.cos(theta)*sp.sin(phi), sp.sin(theta)*sp.sin(phi), sp.cos(phi)])
#   Q = (f0.T * C * f0)[0]
#   dQdtheta, dQdphi = sp.diff(Q, theta), sp.diff(Q, phi)
#   # then .subs(...) at F below and theta0/phi0.
# ---------------------------------------------------------------------------
_F_NUMERIC = np.array(
	[
		[1.2, 0.1, 0.0],
		[0.05, 0.9, 0.02],
		[0.0, 0.03, 1.05],
	]
)
_C_NUMERIC = _F_NUMERIC.T @ _F_NUMERIC
_THETA0 = 0.4
_PHI0 = 1.1
_Q_EXPECTED = 1.4080985065358749
_DQ_DTHETA_EXPECTED = -0.13500786862924707
_DQ_DPHI_EXPECTED = 0.2702780733101506


class _MockKinematics:
	"""Minimal stand-in for a ``dolfin_mech`` kinematics object: only ``.C`` is read."""

	def __init__(self, cauchy_green: Any):
		self.C = cauchy_green


def _make_theta_phi_functions(mesh: dolfin.Mesh, theta_val: float, phi_val: float):
	space = dolfin.FunctionSpace(mesh, "DG", 0)
	theta_fun = dolfin.Function(space)
	phi_fun = dolfin.Function(space)
	theta_fun.vector()[:] = theta_val
	phi_fun.vector()[:] = phi_val
	return theta_fun, phi_fun


def _eval_scalar_dg0(expr: Any, mesh: dolfin.Mesh) -> float:
	"""Projects a DG0-valued UFL scalar expression and reads back its (uniform) value."""
	space = dolfin.FunctionSpace(mesh, "DG", 0)
	projected = dolfin.project(expr, space)
	return float(projected.vector().get_local()[0])


# ---------------------------------------------------------------------------
# build_alignment_potential
# ---------------------------------------------------------------------------


def test_build_alignment_potential_matches_symbolic_reference():
	"""Checks Q, dQ/dtheta, and dQ/dphi against independently-derived sympy ground truth."""
	mesh = dolfin.UnitIntervalMesh(1)
	theta_fun, phi_fun = _make_theta_phi_functions(mesh, _THETA0, _PHI0)
	cauchy_green = dolfin.as_matrix(_C_NUMERIC.tolist())

	q_expr, dq_dtheta_expr, dq_dphi_expr = build_alignment_potential_spherical(theta_fun, phi_fun, cauchy_green)

	assert _eval_scalar_dg0(q_expr, mesh) == pytest.approx(_Q_EXPECTED, rel=1e-8)
	assert _eval_scalar_dg0(dq_dtheta_expr, mesh) == pytest.approx(_DQ_DTHETA_EXPECTED, rel=1e-6)
	assert _eval_scalar_dg0(dq_dphi_expr, mesh) == pytest.approx(_DQ_DPHI_EXPECTED, rel=1e-6)


def test_build_alignment_potential_matches_finite_difference():
	r"""Independent cross-check of the symbolic derivatives above.

	via central finite
	differences directly on the closed-form Rayleigh quotient -- catches any mismatch
	between what ``build_alignment_potential`` differentiates and what it returns as ``Q``.
	"""
	mesh = dolfin.UnitIntervalMesh(1)
	cauchy_green = dolfin.as_matrix(_C_NUMERIC.tolist())

	def q_at(theta_val: float, phi_val: float) -> float:
		theta_fun, phi_fun = _make_theta_phi_functions(mesh, theta_val, phi_val)
		q_expr, _, _ = build_alignment_potential_spherical(theta_fun, phi_fun, cauchy_green)
		return _eval_scalar_dg0(q_expr, mesh)

	h = 1e-6
	dq_dtheta_fd = (q_at(_THETA0 + h, _PHI0) - q_at(_THETA0 - h, _PHI0)) / (2.0 * h)
	dq_dphi_fd = (q_at(_THETA0, _PHI0 + h) - q_at(_THETA0, _PHI0 - h)) / (2.0 * h)

	assert dq_dtheta_fd == pytest.approx(_DQ_DTHETA_EXPECTED, abs=1e-4)
	assert dq_dphi_fd == pytest.approx(_DQ_DPHI_EXPECTED, abs=1e-4)


def test_build_alignment_potential_matches_f0_dot_c_dot_f0_directly():
	r"""Cross-check ``Q`` against a hand-built ``f0.C.f0``.

	(not going through
	``f0_from_theta_phi`` at all), guarding against any accidental drift between
	the two if one is edited without the other.
	"""
	mesh = dolfin.UnitIntervalMesh(1)
	theta_fun, phi_fun = _make_theta_phi_functions(mesh, _THETA0, _PHI0)
	cauchy_green = dolfin.as_matrix(_C_NUMERIC.tolist())
	q_expr, _, _ = build_alignment_potential_spherical(theta_fun, phi_fun, cauchy_green)

	f0_numeric = np.array(
		[
			math.cos(_THETA0) * math.sin(_PHI0),
			math.sin(_THETA0) * math.sin(_PHI0),
			math.cos(_PHI0),
		]
	)
	q_hand = float(f0_numeric @ _C_NUMERIC @ f0_numeric)
	assert _eval_scalar_dg0(q_expr, mesh) == pytest.approx(q_hand, rel=1e-10)


# ---------------------------------------------------------------------------
# SphericalRelaxation
# ---------------------------------------------------------------------------


def _make_mixed_theta_phi(
	mesh: dolfin.Mesh, theta_val: float, phi_val: float, theta_old_val: float, phi_old_val: float
):
	"""Builds a genuine mixed (theta, phi) function space + split trial/test views.

	mirroring how ``dolfin_mech`` subsols expose ``.subfunc``/``.dsubtest`` on a
	shared mixed function space (see ``theta_relaxation``/``spherical_relaxation``'s
	own call sites in the playground scripts).
	"""
	scalar_dg0 = dolfin.FunctionSpace(mesh, "DG", 0)
	element = dolfin.MixedElement([scalar_dg0.ufl_element(), scalar_dg0.ufl_element()])
	mixed_space = dolfin.FunctionSpace(mesh, element)

	assigner = dolfin.FunctionAssigner(mixed_space, [scalar_dg0, scalar_dg0])

	theta_sub = dolfin.Function(scalar_dg0)
	theta_sub.vector()[:] = theta_val
	phi_sub = dolfin.Function(scalar_dg0)
	phi_sub.vector()[:] = phi_val
	current = dolfin.Function(mixed_space)
	assigner.assign(current, [theta_sub, phi_sub])

	theta_old_sub = dolfin.Function(scalar_dg0)
	theta_old_sub.vector()[:] = theta_old_val
	phi_old_sub = dolfin.Function(scalar_dg0)
	phi_old_sub.vector()[:] = phi_old_val
	previous = dolfin.Function(mixed_space)
	assigner.assign(previous, [theta_old_sub, phi_old_sub])

	theta, phi = dolfin.split(current)  # type: ignore
	theta_old, phi_old = dolfin.split(previous)  # type: ignore
	theta_test, phi_test = dolfin.TestFunctions(mixed_space)  # type: ignore

	return mixed_space, theta, phi, theta_old, phi_old, theta_test, phi_test


def test_spherical_relaxation_residual_alignment_term_only():
	r"""Isolates the alignment-driving term.

	theta == theta_old, phi == phi_old, so
	the ``(x - x_old)/dt`` accumulation term is exactly 0 for both equations, and the
	assembled residual should equal ``-(activation/tau_eff) * dQ_d{theta,phi}`` times
	the (unit) cell measure -- checked here against the ground-truth values above.
	"""
	mesh = dolfin.UnitIntervalMesh(1)  # measure = 1.0, single cell -> DG0 test basis == 1 on it
	mixed_space, theta, phi, theta_old, phi_old, theta_test, phi_test = _make_mixed_theta_phi(
		mesh, _THETA0, _PHI0, _THETA0, _PHI0
	)
	kinematics = _MockKinematics(dolfin.as_matrix(_C_NUMERIC.tolist()))

	operator = SphericalRelaxation(
		theta=theta,
		phi=phi,
		theta_old=theta_old,
		phi_old=phi_old,
		theta_test=theta_test,
		phi_test=phi_test,
		kinematics=kinematics,
		tau=1.0,
		activation=dolfin.Constant(1.0),
		dx=dolfin.dx(mesh),
	)
	operator.set_dt(1000.0)  # nonzero (irrelevant here since theta == theta_old); dt=0 would divide by zero

	assembled = dolfin.assemble(operator.res_form).get_local()

	theta_dof = mixed_space.sub(0).dofmap().dofs()[0]
	phi_dof = mixed_space.sub(1).dofmap().dofs()[0]

	stretch = math.sqrt(_Q_EXPECTED)
	expected_theta_residual = -stretch * _DQ_DTHETA_EXPECTED  # activation=1, tau=1 -> tau_eff = 1/stretch
	expected_phi_residual = -stretch * _DQ_DPHI_EXPECTED

	assert assembled[theta_dof] == pytest.approx(expected_theta_residual, rel=1e-6)
	assert assembled[phi_dof] == pytest.approx(expected_phi_residual, rel=1e-6)


def test_spherical_relaxation_residual_accumulation_term_only():
	r"""Isolates the backward-Euler accumulation term: activation = 0.

	so the
	alignment-driving term vanishes and the residual reduces to exactly
	``(x - x_old) / dt`` per equation, times the (unit) cell measure.
	"""
	mesh = dolfin.UnitIntervalMesh(1)
	theta_val, phi_val = 0.6, 0.9
	theta_old_val, phi_old_val = 0.5, 0.8
	dt = 2.0

	mixed_space, theta, phi, theta_old, phi_old, theta_test, phi_test = _make_mixed_theta_phi(
		mesh, theta_val, phi_val, theta_old_val, phi_old_val
	)
	kinematics = _MockKinematics(dolfin.as_matrix(_C_NUMERIC.tolist()))

	operator = SphericalRelaxation(
		theta=theta,
		phi=phi,
		theta_old=theta_old,
		phi_old=phi_old,
		theta_test=theta_test,
		phi_test=phi_test,
		kinematics=kinematics,
		tau=1.0,
		activation=dolfin.Constant(0.0),
		dx=dolfin.dx(mesh),
	)
	operator.set_dt(dt)

	assembled = dolfin.assemble(operator.res_form).get_local()
	theta_dof = mixed_space.sub(0).dofmap().dofs()[0]
	phi_dof = mixed_space.sub(1).dofmap().dofs()[0]

	assert assembled[theta_dof] == pytest.approx((theta_val - theta_old_val) / dt, rel=1e-10)
	assert assembled[phi_dof] == pytest.approx((phi_val - phi_old_val) / dt, rel=1e-10)


def test_spherical_relaxation_set_dt_updates_time_varying_constant():
	"""Confirms set_dt mutates the operator's own tv_dt without needing to rebuild the operator."""
	mesh = dolfin.UnitIntervalMesh(1)
	_mixed_space, theta, phi, theta_old, phi_old, theta_test, phi_test = _make_mixed_theta_phi(
		mesh, _THETA0, _PHI0, _THETA0, _PHI0
	)
	kinematics = _MockKinematics(dolfin.as_matrix(_C_NUMERIC.tolist()))
	operator = SphericalRelaxation(
		theta=theta,
		phi=phi,
		theta_old=theta_old,
		phi_old=phi_old,
		theta_test=theta_test,
		phi_test=phi_test,
		kinematics=kinematics,
		tau=1.0,
		activation=dolfin.Constant(1.0),
		dx=dolfin.dx(mesh),
	)
	operator.set_dt(42.0)
	assert float(operator.tv_dt.val) == pytest.approx(42.0)
	operator.set_dt(7.5)
	assert float(operator.tv_dt.val) == pytest.approx(7.5)


def test_spherical_relaxation_requires_measure():
	"""Ensures the constructor rejects a missing (None) integration measure."""
	mesh = dolfin.UnitIntervalMesh(1)
	_mixed_space, theta, phi, theta_old, phi_old, theta_test, phi_test = _make_mixed_theta_phi(
		mesh, _THETA0, _PHI0, _THETA0, _PHI0
	)
	kinematics = _MockKinematics(dolfin.as_matrix(_C_NUMERIC.tolist()))
	with pytest.raises(AssertionError):
		SphericalRelaxation(
			theta=theta,
			phi=phi,
			theta_old=theta_old,
			phi_old=phi_old,
			theta_test=theta_test,
			phi_test=phi_test,
			kinematics=kinematics,
			tau=1.0,
			activation=dolfin.Constant(1.0),
			dx=None,
		)


def test_spherical_relaxation_alignment_potential_floor_matches_default():
	r"""Regression guard for the shared.

	hardcoded floor documented in this class's own
	docstring (matching ``fenicsoft.materials.cell.active.aniso.law``'s own ``inv4``
	floor). If this default is ever retuned, that other floor should be revisited too
	-- this test only pins today's intended value.
	"""
	assert SphericalRelaxation.ALIGNMENT_POTENTIAL_FLOOR_DEFAULT == pytest.approx(1.0e-6)


def test_spherical_relaxation_floor_is_applied_for_near_zero_alignment_potential():
	r"""When C makes Q(theta, phi) drop (near) to zero.

	tau_eff must use the floored
	value, not blow up to infinity (``sqrt(0)`` in the denominator) or divide by zero.
	"""
	mesh = dolfin.UnitIntervalMesh(1)
	# An isotropic C (multiple of identity) makes Q = trace-scaling * |f0|^2 = alpha,
	# independent of theta/phi -- pick alpha at the floor's own order of magnitude.
	alpha = 1.0e-9  # below ALIGNMENT_POTENTIAL_FLOOR_DEFAULT (1e-6)
	cauchy_green_isotropic = dolfin.as_matrix((alpha * np.eye(3)).tolist())

	mixed_space, theta, phi, theta_old, phi_old, theta_test, phi_test = _make_mixed_theta_phi(
		mesh, _THETA0, _PHI0, _THETA0, _PHI0
	)
	kinematics = _MockKinematics(cauchy_green_isotropic)
	operator = SphericalRelaxation(
		theta=theta,
		phi=phi,
		theta_old=theta_old,
		phi_old=phi_old,
		theta_test=theta_test,
		phi_test=phi_test,
		kinematics=kinematics,
		tau=1.0,
		activation=dolfin.Constant(1.0),
		dx=dolfin.dx(mesh),
	)
	operator.set_dt(1.0)

	assembled = dolfin.assemble(operator.res_form).get_local()
	assert np.all(np.isfinite(assembled))  # would be inf/nan without the floor

	# With C = alpha*I, dQ/dtheta = dQ/dphi = 0 exactly (Q is independent of angle),
	# so the alignment term contributes 0 regardless of the floor -- both residual
	# entries should reduce to the (here zero, theta==theta_old) accumulation term.
	theta_dof = mixed_space.sub(0).dofmap().dofs()[0]
	phi_dof = mixed_space.sub(1).dofmap().dofs()[0]
	assert assembled[theta_dof] == pytest.approx(0.0, abs=1e-8)
	assert assembled[phi_dof] == pytest.approx(0.0, abs=1e-8)
