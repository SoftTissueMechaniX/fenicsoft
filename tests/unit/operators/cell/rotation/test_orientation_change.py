r"""Unit tests for :mod:`fenicsoft.operators.cell.rotation.orientation_change`.

Requires ``dolfin``, ``ufl_legacy``, ``dolfin_mech``. Single in-plane angle with the default ``f0_builder``, and the
3D (theta, phi) pair of instances checked against sympy ground truth for ``Q``, ``dQ/dtheta``, ``dQ/dphi``.
"""

import math

import dolfin
import numpy as np
import pytest

import fenicsoft.materials.orientation.spherical as spherical_mod
import fenicsoft.operators.cell.rotation.orientation_change as orientation_change_op


@pytest.fixture
def basic_setup() -> tuple:  # type: ignore
	r"""``(theta, theta_old, test, dx)`` on a DG0 space over ``UnitSquareMesh(1, 1)``."""
	mesh = dolfin.UnitSquareMesh(1, 1)
	space = dolfin.FunctionSpace(mesh, "DG", 0)
	theta = dolfin.Function(space)
	theta_old = dolfin.Function(space)
	delta_theta = dolfin.TestFunction(space)
	dx = dolfin.Measure("dx", domain=mesh)
	return theta, theta_old, delta_theta, dx


class _FakeKinematics:
	r"""Kinematics stand-in exposing only ``.C``."""

	def __init__(self, cauchy_green: object) -> None:
		self.C = cauchy_green


# ---------------------------------------------------------------------------
# Single-angle (2D, default f0_builder) behavior
# ---------------------------------------------------------------------------


def test_orientation_change_initialization(basic_setup: tuple) -> None:  # type: ignore
	r"""``OrientationChange`` builds a residual form and a ``TimeVaryingConstant``."""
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
	r"""Missing ``dx`` raises ``AssertionError``."""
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
	r"""With :math:`\mathbf{C} = \mathbf{I}` (:math:`dQ/d\theta = 0`) and :math:`\theta = \theta_{old}`: residual 0."""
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
	r"""Default floor is ``ALIGNMENT_POTENTIAL_FLOOR_DEFAULT = 1e-6`` (keep in sync with law.py's ``inv4`` floor)."""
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
	assert orientation_change_op.OrientationChange.ALIGNMENT_POTENTIAL_FLOOR_DEFAULT == pytest.approx(
		1.0e-6, rel=1e-12, abs=0.0
	)


def test_alignment_potential_floor_is_overridable(basic_setup: tuple) -> None:  # type: ignore
	r"""A custom floor is stored as given; the class default is unchanged."""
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
	assert orientation_change_op.OrientationChange.ALIGNMENT_POTENTIAL_FLOOR_DEFAULT == pytest.approx(
		1.0e-6, rel=1e-12, abs=0.0
	)


def _degenerate_cauchy_green_with_negative_q() -> object:
	r"""Non-SPD :math:`\mathbf{C}` with :math:`Q(\theta = 0) = C_{11} = -1` and :math:`dQ/d\theta = 2 C_{12} = 1`."""
	return dolfin.as_matrix([[-1.0, 0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 1.0]])


def test_orientation_change_floors_negative_alignment_potential() -> None:
	r"""With :math:`Q < 0` the residual is finite and equals :math:`-(\sqrt{Q_{floor}}/\tau)\, dQ/d\theta` per cell."""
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
	# (module docstring); tau_eff = tau / sqrt(floor) since Q was
	# floored. R = -(activation/tau_eff) * dQ/dtheta, integrated per-cell.
	expected_dq_dtheta = 1.0
	expected_tau_eff = 3600.0 / np.sqrt(op.alignment_potential_floor)
	expected_density = -(1.0 / expected_tau_eff) * expected_dq_dtheta
	cell_volume = 0.5  # each UnitSquareMesh(1, 1) triangle
	assert values == pytest.approx(expected_density * cell_volume, abs=1e-8)


def test_orientation_change_custom_floor_changes_residual_when_engaged() -> None:
	r"""Floors 1e-6 and 1e-2 give different residuals when the floor is active."""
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
	assert not np.allclose(res_default, res_larger_floor, rtol=1e-05, atol=1e-08)


# ---------------------------------------------------------------------------
# 3D usage: two OrientationChange instances via a custom f0_builder
# (module docstring): coupled (theta, phi) relaxation.
# ---------------------------------------------------------------------------

# Ground truth, independently derived via sympy:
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
	r"""Value of a uniform scalar expression projected on DG0."""
	space = dolfin.FunctionSpace(mesh, "DG", 0)
	projected = dolfin.project(expr, space)
	return float(projected.vector().get_local()[0])


def test_build_alignment_potential_theta_matches_spherical_reference() -> None:
	r""":math:`dQ/d\theta` at fixed :math:`\phi` (custom ``f0_builder``) matches the sympy ground truth."""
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
	r""":math:`dQ/d\phi` at fixed :math:`\theta` (custom ``f0_builder``) matches the sympy ground truth."""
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
	r"""Mixed (theta, phi) space with split trial/test views, as ``dolfin_mech`` subsols expose them."""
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
	r"""With no time change, the (theta, phi) residual blocks match the sympy alignment terms."""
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
	r"""With activation = 0, each block reduces to :math:`(x - x_{old})/\Delta t`."""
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
	r"""``scale_factor`` defaults to 1: activation = 0 gives :math:`(0.7 - 0.5)/2 = 0.1` on the unit square."""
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
	assert op.scale_factor == pytest.approx(1.0, rel=1e-12, abs=0.0)

	assembled_val = dolfin.assemble(dolfin.action(op.res_form, w))
	assert assembled_val == pytest.approx(0.1, rel=1e-10)


def test_orientation_change_scale_factor_scales_the_assembled_residual() -> None:
	r"""``scale_factor = k`` gives :math:`0.1 k`."""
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
	assert op.scale_factor == pytest.approx(k, rel=1e-12, abs=0.0)

	assembled_val = dolfin.assemble(dolfin.action(op.res_form, w))
	assert assembled_val == pytest.approx(k * 0.1, rel=1e-10)
