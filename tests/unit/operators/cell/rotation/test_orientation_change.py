r"""Tests for ``fenicsoft.operators.cell.rotation.orientation_change``.

Requires ``dolfin``, ``ufl_legacy``, and ``dolfin_mech`` (this project's usual FEniCS
environment).

Two groups of tests live here:

* The single-angle (2D, purely in-plane) behavior of :class:`OrientationChange`,
  using its default ``f0_builder`` (:func:`fenicsoft.materials.orientation.planar.f0_from_theta`)
  -- this is exactly what the now-removed ``ThetaRelaxation`` class used to be.
* The 3D, two-instance usage documented in the module's own docstring (section 5):
  building one ``OrientationChange`` for ``theta`` and one for ``phi``, each with a
  custom ``f0_builder`` closing over :func:`fenicsoft.materials.orientation.spherical.f0_from_theta_phi`
  and the *other* angle's current value. Ground-truth numeric values for ``Q``,
  ``dQ/dtheta``, ``dQ/dphi`` below were computed independently with ``sympy``
  (symbolic differentiation of the exact Rayleigh-quotient formula, substituted at a
  concrete ``(theta, phi)`` and a concrete SPD ``C = F^T F``), matching the ones the
  now-removed, monolithic ``SphericalRelaxation`` operator's own tests used to pin --
  proving the two-instance split is termwise identical to that removed operator, not
  merely a documentation-level analogy.
"""

import math

import dolfin
import numpy as np
import pytest

import fenicsoft.materials.orientation.spherical as spherical_mod
import fenicsoft.operators.cell.rotation.orientation_change as orientation_change_op


@pytest.fixture
def basic_setup() -> tuple:  # type: ignore
	"""Minimal FEniCS setup mirroring test_change_rate_unit.py's own fixture.

	Returns:
	    tuple: (theta, theta_old, test_function, measure), all on a DG0 scalar
	    space over a 1x1-cell UnitSquareMesh.
	"""
	mesh = dolfin.UnitSquareMesh(1, 1)
	space = dolfin.FunctionSpace(mesh, "DG", 0)
	theta = dolfin.Function(space)
	theta_old = dolfin.Function(space)
	delta_theta = dolfin.TestFunction(space)
	dx = dolfin.Measure("dx", domain=mesh)
	return theta, theta_old, delta_theta, dx


class _FakeKinematics:
	"""Stand-in for a dolfin_mech kinematics object exposing only .C."""

	def __init__(self, cauchy_green: object) -> None:
		self.C = cauchy_green


# ---------------------------------------------------------------------------
# Single-angle (2D, default f0_builder) behavior
# ---------------------------------------------------------------------------


def test_orientation_change_initialization(basic_setup: tuple) -> None:  # type: ignore
	"""Verify OrientationChange builds a residual form and a TimeVaryingConstant, mirroring ChangeRate."""
	from dolfin_mech import core

	theta, theta_old, delta_theta, dx = basic_setup

	op = orientation_change_op.OrientationChange(
		angle=theta,
		angle_old=theta_old,
		test=delta_theta,
		kinematics=_FakeKinematics(dolfin.Identity(3)),
		tau=3600.0,
		activation=dolfin.Constant(1.0),
		dx=dx,
	)
	assert hasattr(op.res_form, "integrals")
	assert isinstance(op.tv_dt, core.TimeVaryingConstant)


def test_orientation_change_missing_dx(basic_setup: tuple) -> None:  # type: ignore
	"""Verify the same dx-required assertion as ChangeRate/DarcyGradient."""
	theta, theta_old, delta_theta, _ = basic_setup

	with pytest.raises(AssertionError, match="You must provide a global measure dx"):
		orientation_change_op.OrientationChange(
			angle=theta,
			angle_old=theta_old,
			test=delta_theta,
			kinematics=_FakeKinematics(dolfin.Identity(3)),
			tau=3600.0,
			activation=dolfin.Constant(1.0),
			dx=None,
		)


def test_orientation_change_zero_residual_at_equilibrium() -> None:
	"""Residual should vanish when theta already equals its own value and C is isotropic.

	Under C=Identity, Q(theta) = 1 for every theta (isotropic in-plane block), so
	dQ/dtheta = 0 everywhere; with theta == theta_old (no time change either), the
	whole residual should assemble to zero.
	"""
	mesh = dolfin.UnitSquareMesh(2, 2)
	space = dolfin.FunctionSpace(mesh, "DG", 0)
	dx = dolfin.Measure("dx", domain=mesh)

	theta = dolfin.interpolate(dolfin.Constant(0.7), space)
	theta_old = dolfin.interpolate(dolfin.Constant(0.7), space)
	delta_theta = dolfin.TestFunction(space)

	op = orientation_change_op.OrientationChange(
		angle=theta,
		angle_old=theta_old,
		test=delta_theta,
		kinematics=_FakeKinematics(dolfin.Identity(3)),
		tau=3600.0,
		activation=dolfin.Constant(1.0),
		dx=dx,
	)
	op.set_dt(100.0)
	res_vector = dolfin.assemble(op.res_form)
	assert res_vector.norm("l2") == pytest.approx(0.0, abs=1e-10)


def test_alignment_potential_floor_default_matches_class_constant(basic_setup: tuple) -> None:  # type: ignore
	"""Default alignment_potential_floor must come from, and stay pinned to, the class constant.

	Regression guard: if ALIGNMENT_POTENTIAL_FLOOR_DEFAULT is ever retuned without
	also retuning law.py's own `inv4` floor, this test's failure is the tripwire
	that should force that cross-check.
	"""
	theta, theta_old, delta_theta, dx = basic_setup

	op = orientation_change_op.OrientationChange(
		angle=theta,
		angle_old=theta_old,
		test=delta_theta,
		kinematics=_FakeKinematics(dolfin.Identity(3)),
		tau=3600.0,
		activation=dolfin.Constant(1.0),
		dx=dx,
	)
	assert op.alignment_potential_floor == orientation_change_op.OrientationChange.ALIGNMENT_POTENTIAL_FLOOR_DEFAULT
	assert orientation_change_op.OrientationChange.ALIGNMENT_POTENTIAL_FLOOR_DEFAULT == pytest.approx(1.0e-6)


def test_alignment_potential_floor_is_overridable(basic_setup: tuple) -> None:  # type: ignore
	"""A custom floor must be stored as-given, not silently coerced back to the default."""
	theta, theta_old, delta_theta, dx = basic_setup
	custom_floor = 1.0e-3

	op = orientation_change_op.OrientationChange(
		angle=theta,
		angle_old=theta_old,
		test=delta_theta,
		kinematics=_FakeKinematics(dolfin.Identity(3)),
		tau=3600.0,
		activation=dolfin.Constant(1.0),
		dx=dx,
		alignment_potential_floor=custom_floor,
	)
	assert op.alignment_potential_floor == custom_floor
	# Overriding a per-instance float must not mutate the shared class default.
	assert orientation_change_op.OrientationChange.ALIGNMENT_POTENTIAL_FLOOR_DEFAULT == pytest.approx(1.0e-6)


def _degenerate_cauchy_green_with_negative_q() -> object:
	"""A 3x3 tensor engineered so Q(theta=0) = f0.C.f0 is negative.

	Not a physically valid Cauchy-Green tensor (C should be SPD) -- deliberately
	degenerate, the same way law.py's own
	`test_f_force_length_floors_non_positive_inv4` drives `inv4` to 0 via an
	unphysical F_xx=0 field: the point is to isolate the floor guard's numerics,
	not to model a real deformation. With theta=0, f0=(1,0,0), so only C[0,0]
	(=Q) and C[0,1]/C[1,0] (=dQ/dtheta contribution, see the module docstring's
	section 2 formula dQ/dtheta = 2*C12 at theta=0) matter; C[2,*]/C[*,2] are
	irrelevant since f0's z-component is 0.
	"""
	return dolfin.as_matrix([[-1.0, 0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 1.0]])


def test_orientation_change_floors_negative_alignment_potential() -> None:
	"""Assembling the residual must not NaN/Inf when Q(theta) goes negative.

	Exercises the `alignment_potential <= floor` branch of the
	`dolfin.conditional` guard: without the floor, `sqrt` of a negative
	argument is exactly the failure mode that guard exists to prevent.
	"""
	mesh = dolfin.UnitSquareMesh(1, 1)
	space = dolfin.FunctionSpace(mesh, "DG", 0)
	dx = dolfin.Measure("dx", domain=mesh)

	theta = dolfin.interpolate(dolfin.Constant(0.0), space)
	theta_old = dolfin.interpolate(dolfin.Constant(0.0), space)
	delta_theta = dolfin.TestFunction(space)

	op = orientation_change_op.OrientationChange(
		angle=theta,
		angle_old=theta_old,
		test=delta_theta,
		kinematics=_FakeKinematics(_degenerate_cauchy_green_with_negative_q()),
		tau=3600.0,
		activation=dolfin.Constant(1.0),
		dx=dx,
	)
	op.set_dt(100.0)
	res_vector = dolfin.assemble(op.res_form)
	values = res_vector.get_local()
	assert np.all(np.isfinite(values)), "Residual should be floored, not NaN/Inf, when Q(theta) < 0"

	# theta == theta_old (time term vanishes); dQ/dtheta = 2*C12 = 1.0 at theta=0
	# (module docstring, section 2); tau_eff = tau / sqrt(floor) since Q was
	# floored. R = -(activation/tau_eff) * dQ/dtheta, integrated per-cell.
	expected_dq_dtheta = 1.0
	expected_tau_eff = 3600.0 / np.sqrt(op.alignment_potential_floor)
	expected_density = -(1.0 / expected_tau_eff) * expected_dq_dtheta
	cell_volume = 0.5  # each UnitSquareMesh(1, 1) triangle
	assert values == pytest.approx(expected_density * cell_volume, abs=1e-8)


def test_orientation_change_custom_floor_changes_residual_when_engaged() -> None:
	"""A different floor must actually change the assembled residual, not just self.alignment_potential_floor.

	Guards against a regression where the constructor argument is stored but
	never actually threaded into `safe_alignment_potential`'s own conditional.
	"""
	mesh = dolfin.UnitSquareMesh(1, 1)
	space = dolfin.FunctionSpace(mesh, "DG", 0)
	dx = dolfin.Measure("dx", domain=mesh)

	def build(floor: float) -> object:
		theta = dolfin.interpolate(dolfin.Constant(0.0), space)
		theta_old = dolfin.interpolate(dolfin.Constant(0.0), space)
		delta_theta = dolfin.TestFunction(space)
		op = orientation_change_op.OrientationChange(
			angle=theta,
			angle_old=theta_old,
			test=delta_theta,
			kinematics=_FakeKinematics(_degenerate_cauchy_green_with_negative_q()),
			tau=3600.0,
			activation=dolfin.Constant(1.0),
			dx=dx,
			alignment_potential_floor=floor,
		)
		op.set_dt(100.0)
		return op

	res_default = dolfin.assemble(build(1.0e-6).res_form).get_local()
	res_larger_floor = dolfin.assemble(build(1.0e-2).res_form).get_local()
	assert not np.allclose(res_default, res_larger_floor)


# ---------------------------------------------------------------------------
# 3D usage: two OrientationChange instances via a custom f0_builder
# (module docstring, section 5) -- reproduces the removed SphericalRelaxation.
# ---------------------------------------------------------------------------

# Ground truth, independently derived via sympy (see the module docstring above
# and the former ``test_spherical_relaxation.py``'s own derivation comment):
#
#   import sympy as sp
#   theta, phi = sp.symbols('theta phi', real=True)
#   f0 = sp.Matrix([sp.cos(theta)*sp.sin(phi), sp.sin(theta)*sp.sin(phi), sp.cos(phi)])
#   Q = (f0.T * C * f0)[0]
#   dQdtheta, dQdphi = sp.diff(Q, theta), sp.diff(Q, phi)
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


def _eval_scalar_dg0(expr: object, mesh: dolfin.Mesh) -> float:
	"""Projects a DG0-valued UFL scalar expression and reads back its (uniform) value."""
	space = dolfin.FunctionSpace(mesh, "DG", 0)
	projected = dolfin.project(expr, space)
	return float(projected.vector().get_local()[0])


def test_build_alignment_potential_theta_matches_spherical_reference() -> None:
	"""dQ/dtheta at fixed phi (custom f0_builder) matches the sympy ground truth."""
	mesh = dolfin.UnitIntervalMesh(1)
	space = dolfin.FunctionSpace(mesh, "DG", 0)
	theta_fun = dolfin.Function(space)
	theta_fun.vector()[:] = _THETA0
	phi_fun = dolfin.Function(space)
	phi_fun.vector()[:] = _PHI0
	cauchy_green = dolfin.as_matrix(_C_NUMERIC.tolist())

	q_expr, dq_dtheta_expr = orientation_change_op.build_alignment_potential(
		theta_fun, cauchy_green, f0_builder=lambda th: spherical_mod.f0_from_theta_phi(th, phi_fun)
	)

	assert _eval_scalar_dg0(q_expr, mesh) == pytest.approx(_Q_EXPECTED, rel=1e-8)
	assert _eval_scalar_dg0(dq_dtheta_expr, mesh) == pytest.approx(_DQ_DTHETA_EXPECTED, rel=1e-6)


def test_build_alignment_potential_phi_matches_spherical_reference() -> None:
	"""dQ/dphi at fixed theta (custom f0_builder) matches the sympy ground truth."""
	mesh = dolfin.UnitIntervalMesh(1)
	space = dolfin.FunctionSpace(mesh, "DG", 0)
	theta_fun = dolfin.Function(space)
	theta_fun.vector()[:] = _THETA0
	phi_fun = dolfin.Function(space)
	phi_fun.vector()[:] = _PHI0
	cauchy_green = dolfin.as_matrix(_C_NUMERIC.tolist())

	q_expr, dq_dphi_expr = orientation_change_op.build_alignment_potential(
		phi_fun, cauchy_green, f0_builder=lambda ph: spherical_mod.f0_from_theta_phi(theta_fun, ph)
	)

	assert _eval_scalar_dg0(q_expr, mesh) == pytest.approx(_Q_EXPECTED, rel=1e-8)
	assert _eval_scalar_dg0(dq_dphi_expr, mesh) == pytest.approx(_DQ_DPHI_EXPECTED, rel=1e-6)


def _make_mixed_theta_phi(
	mesh: dolfin.Mesh, theta_val: float, phi_val: float, theta_old_val: float, phi_old_val: float
):
	"""Builds a genuine mixed (theta, phi) function space + split trial/test views.

	Mirrors how ``dolfin_mech`` subsols expose ``.subfunc``/``.dsubtest`` on a shared
	mixed function space (see the two-instance usage in the module docstring's own
	section 5, and its call sites in the spherical demo playground scripts).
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


def test_two_orientation_change_instances_reproduce_spherical_residual() -> None:
	r"""Two ``OrientationChange`` instances (theta, phi) must reproduce the removed ``SphericalRelaxation``.

	Isolates the alignment-driving term (theta == theta_old, phi == phi_old, so the
	``(x - x_old)/dt`` accumulation term is exactly 0 for both equations) and checks
	the assembled residual, per subsol block, against the same sympy ground truth the
	former monolithic operator's own tests pinned -- i.e. the split is termwise exact,
	not merely equivalent in spirit.
	"""
	mesh = dolfin.UnitIntervalMesh(1)  # measure = 1.0, single cell -> DG0 test basis == 1 on it
	mixed_space, theta, phi, theta_old, phi_old, theta_test, phi_test = _make_mixed_theta_phi(
		mesh, _THETA0, _PHI0, _THETA0, _PHI0
	)
	kinematics = _FakeKinematics(dolfin.as_matrix(_C_NUMERIC.tolist()))

	op_theta = orientation_change_op.OrientationChange(
		angle=theta,
		angle_old=theta_old,
		test=theta_test,
		kinematics=kinematics,
		tau=1.0,
		activation=dolfin.Constant(1.0),
		dx=dolfin.dx(mesh),
		f0_builder=lambda th: spherical_mod.f0_from_theta_phi(th, phi),
	)
	op_phi = orientation_change_op.OrientationChange(
		angle=phi,
		angle_old=phi_old,
		test=phi_test,
		kinematics=kinematics,
		tau=1.0,
		activation=dolfin.Constant(1.0),
		dx=dolfin.dx(mesh),
		f0_builder=lambda ph: spherical_mod.f0_from_theta_phi(theta, ph),
	)
	op_theta.set_dt(1000.0)  # nonzero (irrelevant here since theta == theta_old)
	op_phi.set_dt(1000.0)

	assembled = dolfin.assemble(op_theta.res_form + op_phi.res_form).get_local()

	theta_dof = mixed_space.sub(0).dofmap().dofs()[0]
	phi_dof = mixed_space.sub(1).dofmap().dofs()[0]

	stretch = math.sqrt(_Q_EXPECTED)
	expected_theta_residual = -stretch * _DQ_DTHETA_EXPECTED  # activation=1, tau=1 -> tau_eff = 1/stretch
	expected_phi_residual = -stretch * _DQ_DPHI_EXPECTED

	assert assembled[theta_dof] == pytest.approx(expected_theta_residual, rel=1e-6)
	assert assembled[phi_dof] == pytest.approx(expected_phi_residual, rel=1e-6)


def test_two_orientation_change_instances_accumulation_term_only() -> None:
	r"""Isolates the backward-Euler accumulation term: activation = 0.

	So the alignment-driving term vanishes and each residual reduces to exactly
	``(x - x_old) / dt``, times the (unit) cell measure -- mirrors the former
	``SphericalRelaxation``'s own equivalent regression test.
	"""
	mesh = dolfin.UnitIntervalMesh(1)
	theta_val, phi_val = 0.6, 0.9
	theta_old_val, phi_old_val = 0.5, 0.8
	dt = 2.0

	mixed_space, theta, phi, theta_old, phi_old, theta_test, phi_test = _make_mixed_theta_phi(
		mesh, theta_val, phi_val, theta_old_val, phi_old_val
	)
	kinematics = _FakeKinematics(dolfin.as_matrix(_C_NUMERIC.tolist()))

	op_theta = orientation_change_op.OrientationChange(
		angle=theta,
		angle_old=theta_old,
		test=theta_test,
		kinematics=kinematics,
		tau=1.0,
		activation=dolfin.Constant(0.0),
		dx=dolfin.dx(mesh),
		f0_builder=lambda th: spherical_mod.f0_from_theta_phi(th, phi),
	)
	op_phi = orientation_change_op.OrientationChange(
		angle=phi,
		angle_old=phi_old,
		test=phi_test,
		kinematics=kinematics,
		tau=1.0,
		activation=dolfin.Constant(0.0),
		dx=dolfin.dx(mesh),
		f0_builder=lambda ph: spherical_mod.f0_from_theta_phi(theta, ph),
	)
	op_theta.set_dt(dt)
	op_phi.set_dt(dt)

	assembled = dolfin.assemble(op_theta.res_form + op_phi.res_form).get_local()
	theta_dof = mixed_space.sub(0).dofmap().dofs()[0]
	phi_dof = mixed_space.sub(1).dofmap().dofs()[0]

	assert assembled[theta_dof] == pytest.approx((theta_val - theta_old_val) / dt, rel=1e-10)
	assert assembled[phi_dof] == pytest.approx((phi_val - phi_old_val) / dt, rel=1e-10)


# ---------------------------------------------------------------------------
# scale_factor
# ---------------------------------------------------------------------------


def test_orientation_change_default_scale_factor_is_backward_compatible() -> None:
	"""scale_factor defaults to 1.0: every pre-existing caller keeps its exact prior residual.

	Isolates the backward-Euler accumulation term (activation=0, mirroring
	test_two_orientation_change_instances_accumulation_term_only) for a clean,
	closed-form baseline: density = (theta - theta_old) / dt, integrated over the
	whole (unit-area) mesh with a unit weight.
	"""
	mesh = dolfin.UnitSquareMesh(2, 2)
	space = dolfin.FunctionSpace(mesh, "DG", 0)
	dx = dolfin.Measure("dx", domain=mesh)

	theta = dolfin.interpolate(dolfin.Constant(0.7), space)
	theta_old = dolfin.interpolate(dolfin.Constant(0.5), space)
	delta_theta = dolfin.TestFunction(space)
	w = dolfin.interpolate(dolfin.Constant(1.0), space)

	op = orientation_change_op.OrientationChange(
		angle=theta,
		angle_old=theta_old,
		test=delta_theta,
		kinematics=_FakeKinematics(dolfin.Identity(3)),
		tau=1.0,
		activation=dolfin.Constant(0.0),
		dx=dx,
	)
	op.set_dt(2.0)
	assert op.scale_factor == pytest.approx(1.0)

	assembled_val = dolfin.assemble(dolfin.action(op.res_form, w))
	assert assembled_val == pytest.approx(0.1, rel=1e-10)


def test_orientation_change_scale_factor_scales_the_assembled_residual() -> None:
	"""Assembling with scale_factor=k reproduces exactly k times the unscaled residual."""
	mesh = dolfin.UnitSquareMesh(2, 2)
	space = dolfin.FunctionSpace(mesh, "DG", 0)
	dx = dolfin.Measure("dx", domain=mesh)

	theta = dolfin.interpolate(dolfin.Constant(0.7), space)
	theta_old = dolfin.interpolate(dolfin.Constant(0.5), space)
	delta_theta = dolfin.TestFunction(space)
	w = dolfin.interpolate(dolfin.Constant(1.0), space)
	k = 2.4e-3

	op = orientation_change_op.OrientationChange(
		angle=theta,
		angle_old=theta_old,
		test=delta_theta,
		kinematics=_FakeKinematics(dolfin.Identity(3)),
		tau=1.0,
		activation=dolfin.Constant(0.0),
		dx=dx,
		scale_factor=k,
	)
	op.set_dt(2.0)
	assert op.scale_factor == pytest.approx(k)

	assembled_val = dolfin.assemble(dolfin.action(op.res_form, w))
	assert assembled_val == pytest.approx(k * 0.1, rel=1e-10)
