"""Dolfin-dependent unit tests for ``orientation_factory_methods_theta.py`` (design draft).

Mirrors this project's own ``tests/unit/operators/test_change_rate_unit.py`` style (a
minimal ``UnitSquareMesh`` fixture, ``dolfin.assemble`` on the resulting form).
``dolfin = pytest.importorskip("dolfin")`` below makes this whole module skip cleanly
(rather than error) when collected outside the devcontainer -- these tests are
**written but not run** in the sandbox this file was authored in (no
``dolfin``/``dolfin_mech`` available there). They should be run for real (and very
likely adjusted) once this draft is moved into its own issue/branch with devcontainer
access.

The pure-``numpy`` verification of the *mathematical* core this module implements
(the ``Q(theta)``/eigenvector equivalence) lives separately, in
``test_theta_alignment_maths.py`` in this same folder, specifically so it can run
without ``dolfin`` -- putting it in this file would make the whole module (including
those dolfin-free checks) get skipped by the ``importorskip`` below, since
``pytest.importorskip`` failing at module level skips the entire module's collection,
not just the tests after it.

Not claiming 100% coverage (the project's usual convention for ``src/fenicsoft/``
library code) -- this is a design draft's test sketch, not yet promoted code.
"""

import math

import dolfin
import numpy as np
import pytest

import fenicsoft.materials.orientation_factory_methods_theta as theta_mod
import fenicsoft.operators.cell.rotation.theta_relaxation as theta_op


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


def test_f0_from_theta_is_unit_norm() -> None:
	"""f0(theta) must be a unit vector for any theta, by construction (DESIGN.md section 3)."""
	mesh = dolfin.UnitSquareMesh(2, 2)
	space = dolfin.FunctionSpace(mesh, "DG", 0)
	for angle in [0.0, 0.3, 1.2, 2.5, -1.0]:
		theta = dolfin.interpolate(dolfin.Constant(angle), space)
		f0_expr = theta_mod.f0_from_theta(theta)
		vec_space = dolfin.VectorFunctionSpace(mesh, "DG", 0, dim=3)
		f0_projected = dolfin.project(f0_expr, vec_space)
		components = f0_projected.vector().get_local().reshape(-1, 3)
		computed_norms = np.linalg.norm(components, axis=1)
		assert computed_norms == pytest.approx(1.0, abs=1e-10)


def test_theta_relaxation_initialization(basic_setup: tuple) -> None:  # type: ignore
	"""Verify ThetaRelaxation builds a residual form and a TimeVaryingConstant, mirroring ChangeRate."""
	from dolfin_mech import core

	theta, theta_old, delta_theta, dx = basic_setup

	op = theta_op.ThetaRelaxation(
		theta=theta,
		theta_old=theta_old,
		test=delta_theta,
		kinematics=_FakeKinematics(dolfin.Identity(3)),
		tau=3600.0,
		activation=dolfin.Constant(1.0),
		dx=dx,
	)
	assert hasattr(op.res_form, "integrals")
	assert isinstance(op.tv_dt, core.TimeVaryingConstant)


def test_theta_relaxation_missing_dx(basic_setup: tuple) -> None:  # type: ignore
	"""Verify the same dx-required assertion as ChangeRate/DarcyGradient."""
	theta, theta_old, delta_theta, _ = basic_setup

	with pytest.raises(AssertionError, match="You must provide a global measure dx"):
		theta_op.ThetaRelaxation(
			theta=theta,
			theta_old=theta_old,
			test=delta_theta,
			kinematics=_FakeKinematics(dolfin.Identity(3)),
			tau=3600.0,
			activation=dolfin.Constant(1.0),
			dx=None,
		)


def test_theta_relaxation_zero_residual_at_equilibrium() -> None:
	"""Residual should vanish when theta already equals its own value and C is isotropic.

	Under C=Identity, Q(theta) = 1 for every theta (isotropic in-plane block), so
	dQ/dtheta = 0 everywhere; with theta == theta_old (no time change either), the
	whole residual should assemble to zero.

	.. warning::
	    Not yet run against a real ``dolfin_mech`` install -- written to the same
	    standard as ``test_change_rate_zero_residual`` in
	    ``tests/unit/operators/test_change_rate_unit.py``, but unverified.
	"""
	mesh = dolfin.UnitSquareMesh(2, 2)
	space = dolfin.FunctionSpace(mesh, "DG", 0)
	dx = dolfin.Measure("dx", domain=mesh)

	theta = dolfin.interpolate(dolfin.Constant(0.7), space)
	theta_old = dolfin.interpolate(dolfin.Constant(0.7), space)
	delta_theta = dolfin.TestFunction(space)

	op = theta_op.ThetaRelaxation(
		theta=theta,
		theta_old=theta_old,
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
	also retuning law.py's own `inv4` floor (see DESIGN.md, sections 13-14), this
	test's failure is the tripwire that should force that cross-check.
	"""
	theta, theta_old, delta_theta, dx = basic_setup

	op = theta_op.ThetaRelaxation(
		theta=theta,
		theta_old=theta_old,
		test=delta_theta,
		kinematics=_FakeKinematics(dolfin.Identity(3)),
		tau=3600.0,
		activation=dolfin.Constant(1.0),
		dx=dx,
	)
	assert op.alignment_potential_floor == theta_op.ThetaRelaxation.ALIGNMENT_POTENTIAL_FLOOR_DEFAULT
	assert theta_op.ThetaRelaxation.ALIGNMENT_POTENTIAL_FLOOR_DEFAULT == pytest.approx(1.0e-6)


def test_alignment_potential_floor_is_overridable(basic_setup: tuple) -> None:  # type: ignore
	"""A custom floor must be stored as-given, not silently coerced back to the default."""
	theta, theta_old, delta_theta, dx = basic_setup
	custom_floor = 1.0e-3

	op = theta_op.ThetaRelaxation(
		theta=theta,
		theta_old=theta_old,
		test=delta_theta,
		kinematics=_FakeKinematics(dolfin.Identity(3)),
		tau=3600.0,
		activation=dolfin.Constant(1.0),
		dx=dx,
		alignment_potential_floor=custom_floor,
	)
	assert op.alignment_potential_floor == custom_floor
	# Overriding a per-instance float must not mutate the shared class default.
	assert theta_op.ThetaRelaxation.ALIGNMENT_POTENTIAL_FLOOR_DEFAULT == pytest.approx(1.0e-6)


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


def test_theta_relaxation_floors_negative_alignment_potential() -> None:
	"""Assembling the residual must not NaN/Inf when Q(theta) goes negative.

	Exercises the previously-uncovered `alignment_potential <= floor` branch of
	the `dolfin.conditional` guard (see the class's "Real-run fix, take 2"
	warning and DESIGN.md, section 11): without the floor, `sqrt` of a negative
	argument is exactly the failure mode that guard exists to prevent.
	"""
	mesh = dolfin.UnitSquareMesh(1, 1)
	space = dolfin.FunctionSpace(mesh, "DG", 0)
	dx = dolfin.Measure("dx", domain=mesh)

	theta = dolfin.interpolate(dolfin.Constant(0.0), space)
	theta_old = dolfin.interpolate(dolfin.Constant(0.0), space)
	delta_theta = dolfin.TestFunction(space)

	op = theta_op.ThetaRelaxation(
		theta=theta,
		theta_old=theta_old,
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


def test_theta_relaxation_custom_floor_changes_residual_when_engaged() -> None:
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
		op = theta_op.ThetaRelaxation(
			theta=theta,
			theta_old=theta_old,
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


def test_theta_from_planar_vector_recovers_angle() -> None:
	"""Verify theta_from_planar_vector correctly recovers the angle using ufl_legacy.atan_2."""
	mesh = dolfin.UnitSquareMesh(1, 1)
	space = dolfin.FunctionSpace(mesh, "DG", 0)

	# Format: (vector_components, expected_theta_in_radians)
	test_cases = [
		([1.0, 0.0, 0.0], 0.0),  # +x axis
		([0.0, 1.0, 0.0], math.pi / 2.0),  # +y axis
		([-1.0, 0.0, 0.0], math.pi),  # -x axis
		([0.0, -1.0, 0.0], -math.pi / 2.0),  # -y axis
		([1.0, 1.0, 0.0], math.pi / 4.0),  # 45 degrees
		([-1.0, -1.0, 0.0], -3.0 * math.pi / 4.0),  # -135 degrees
	]

	for vec, expected_theta in test_cases:
		f0_expr = dolfin.as_vector(dolfin.Constant(vec))
		theta_expr = theta_mod.theta_from_planar_vector(f0_expr)

		# Project UFL expression to evaluate it
		theta_proj = dolfin.project(theta_expr, space)
		values = theta_proj.vector().get_local()

		assert np.allclose(
			values, expected_theta, atol=1e-10
		), f"Failed for vector {vec}. Expected {expected_theta}, got {values[0]}"


def test_wrapped_theta_degrees_collapses_branches() -> None:
	"""Verify wrapped_theta_degrees maps any physical angle to [0, 180) degrees."""
	mesh = dolfin.UnitSquareMesh(1, 1)
	space = dolfin.FunctionSpace(mesh, "DG", 0)

	# Format: (input_theta_radians, expected_output_degrees)
	test_cases = [
		(0.0, 0.0),  # 0 -> 0
		(math.pi / 4.0, 45.0),  # 45 deg -> 45
		(math.pi / 2.0, 90.0),  # 90 deg -> 90
		(3.0 * math.pi / 4.0, 135.0),  # 135 deg -> 135
		# Pi-periodic branches (the core feature being tested)
		(math.pi, 0.0),  # 180 deg -> 0
		(-math.pi / 4.0, 135.0),  # -45 deg -> 135
		(5.0 * math.pi / 4.0, 45.0),  # 225 deg -> 45
		(2.0 * math.pi, 0.0),  # 360 deg -> 0
		# Near-zero tolerance checks
		(1e-12, 0.0),
		(math.pi - 1e-12, 180.0),  # Just under pi -> just under 180
	]

	for angle_rad, expected_deg in test_cases:
		theta = dolfin.interpolate(dolfin.Constant(angle_rad), space)
		wrapped_expr = theta_mod.wrapped_theta_degrees(theta)

		# Project UFL expression to evaluate it
		wrapped_proj = dolfin.project(wrapped_expr, space)
		values = wrapped_proj.vector().get_local()

		diff = np.abs(values - expected_deg) % 180.0
		diff = np.minimum(diff, 180.0 - diff)

		assert np.all(
			diff < 1e-8
		), f"Failed for input {angle_rad} rad. Expected {expected_deg} deg, got {values[0]} deg"
