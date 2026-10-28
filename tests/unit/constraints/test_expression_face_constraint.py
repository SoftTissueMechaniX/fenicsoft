r"""Unit tests for :class:`~fenicsoft.constraints.ExpressionFaceConstraint` (requires ``dolfin``).

Imposed values are checked by point evaluation at vertices of a CG1 ``UnitCubeMesh(4, 4, 4)``.
"""

import math
from types import SimpleNamespace

import dolfin
import pytest
from dolfin_mech.core.timevaryingconstant import TimeVaryingConstant

from fenicsoft.constraints import ExpressionFaceConstraint, add_expression_constraint

# =============================================================================
# Fixtures / helpers
# =============================================================================


class _BottomFace(dolfin.SubDomain):
	r"""The z=0 face of the unit cube."""

	def inside(self, x: object, on_boundary: bool) -> bool:  # noqa: D102
		return on_boundary and dolfin.near(x[2], 0.0)  # type: ignore[index]


@pytest.fixture
def mesh() -> dolfin.Mesh:
	r"""Unit-cube mesh, 4 divisions per side (vertex grid step 0.25)."""
	return dolfin.UnitCubeMesh(4, 4, 4)


@pytest.fixture
def vector_space(mesh: dolfin.Mesh) -> dolfin.FunctionSpace:
	r"""CG1 vector displacement space over the unit cube."""
	return dolfin.VectorFunctionSpace(mesh, "CG", 1)


@pytest.fixture
def boundary_markers(mesh: dolfin.Mesh) -> dolfin.MeshFunction:
	r"""Facet markers with the bottom face (z=0) tagged ``1``."""
	markers = dolfin.MeshFunction("size_t", mesh, mesh.topology().dim() - 1, 0)
	_BottomFace().mark(markers, 1)
	return markers


@pytest.fixture
def problem() -> SimpleNamespace:
	r"""Stand-in for a ``dolfin_mech`` problem: two steps with empty ``constraints``."""
	return SimpleNamespace(steps=[SimpleNamespace(constraints=[]) for _ in range(2)])


# Exact mesh vertices lying on the z=0 face of UnitCubeMesh(4, 4, 4) (grid step 0.25).
_BOTTOM_FACE_POINTS = [(0.25, 0.0, 0.0), (0.25, 0.5, 0.0), (0.25, 1.0, 0.0)]


def _make_constraint(
	function_space: dolfin.FunctionSpace,
	cppcode: str = "dtau*x[1]",
	tau_ini: float = 0.0,
	tau_fin: float = 1.0,
	**spatial_kwargs: float,
) -> ExpressionFaceConstraint:
	r"""Builds the Expression (``dtau = 0``), its bottom-face BC and the ramp :math:`\tau_{ini} \to \tau_{fin}`."""
	expression = dolfin.Expression(cppcode, degree=1, dtau=0.0, **spatial_kwargs)
	bc = dolfin.DirichletBC(function_space, expression, _BottomFace())
	tau = TimeVaryingConstant(val_ini=tau_ini, val_fin=tau_fin)
	return ExpressionFaceConstraint(expression=expression, bc=bc, tau=tau)


def _apply_and_evaluate(
	constraint: ExpressionFaceConstraint,
	function_space: dolfin.FunctionSpace,
	points: list[tuple[float, float, float]],
	component_index: int,
) -> list[float]:
	r"""Applies ``constraint.bc`` to a zero Function and point-evaluates one component."""
	u = dolfin.Function(function_space)
	constraint.bc.apply(u.vector())
	return [float(u(dolfin.Point(*point))[component_index]) for point in points]


# =============================================================================
# Construction / interface
# =============================================================================


def test_stores_the_given_objects(vector_space: dolfin.FunctionSpace) -> None:
	r"""``expression``, ``bc`` and ``tau`` are the objects passed in, untouched (``dtau`` stays 0)."""
	expression = dolfin.Expression("dtau*x[1]", degree=1, dtau=0.0)
	bc = dolfin.DirichletBC(vector_space.sub(1), expression, _BottomFace())
	tau = TimeVaryingConstant(val_ini=1.0, val_fin=1.0)

	constraint = ExpressionFaceConstraint(expression=expression, bc=bc, tau=tau)

	assert constraint.expression is expression
	assert constraint.bc is bc
	assert constraint.tau is tau
	assert constraint.expression.dtau == pytest.approx(0.0, rel=0.0, abs=1e-12)


# =============================================================================
# Field genuinely varies over the face (the whole point of this class)
# =============================================================================


def test_field_varies_with_y_not_uniform(vector_space: dolfin.FunctionSpace) -> None:
	r"""Imposed field varies over the face: :math:`u_y = \Delta\tau\, y` with :math:`\Delta\tau = 1`."""
	constraint = _make_constraint(vector_space.sub(1))
	constraint.set_value_at_t_step(1.0)  # increment 0 -> 1: dtau == 1.0

	values = _apply_and_evaluate(constraint, vector_space, _BOTTOM_FACE_POINTS, component_index=1)
	expected = [point[1] for point in _BOTTOM_FACE_POINTS]  # dtau=1, so u_y == y

	assert values == pytest.approx(expected, rel=0.0, abs=1e-10)
	# Genuinely position-dependent: not every constrained point has the same value.
	assert len({round(v, 10) for v in values}) > 1


def test_expression_parameters_are_used(vector_space: dolfin.FunctionSpace) -> None:
	r"""Expression parameters (``theta0``) act as constants: :math:`u_z = -\Delta\tau\, y \sin\theta_0`."""
	theta0 = math.pi / 6.0
	constraint = _make_constraint(vector_space.sub(2), cppcode="-dtau*x[1]*sin(theta0)", theta0=theta0)
	constraint.set_value_at_t_step(1.0)

	values = _apply_and_evaluate(constraint, vector_space, _BOTTOM_FACE_POINTS, component_index=2)
	expected = [-point[1] * math.sin(theta0) for point in _BOTTOM_FACE_POINTS]

	assert values == pytest.approx(expected, rel=0.0, abs=1e-10)


# =============================================================================
# Ramp / increment / homogenize / restore mechanics
# =============================================================================


def test_first_substep_applies_the_full_increment_from_tau_ini(vector_space: dolfin.FunctionSpace) -> None:
	r"""First ``set_value_at_t_step(0.4)`` gives ``dtau = tau(0.4) - tau_ini = 0.4``."""
	constraint = _make_constraint(vector_space.sub(1))
	constraint.set_value_at_t_step(0.4)
	assert constraint.expression.dtau == pytest.approx(0.4, rel=1e-12, abs=0.0)  # 0.4 - 0.0


def test_second_substep_applies_only_the_new_increment(vector_space: dolfin.FunctionSpace) -> None:
	r"""A second call (0.4 then 0.7) gives the increment ``dtau = 0.3``, not the absolute value."""
	constraint = _make_constraint(vector_space.sub(1))
	constraint.set_value_at_t_step(0.4)
	constraint.set_value_at_t_step(0.7)
	assert constraint.expression.dtau == pytest.approx(0.3, rel=1e-12, abs=0.0)  # 0.7 - 0.4, not 0.7


def test_restore_old_value_rewinds_bookkeeping_for_a_retry(vector_space: dolfin.FunctionSpace) -> None:
	r"""After ``restore_old_value``, a retry at 0.5 gives ``dtau`` from the last accepted state (0.1)."""
	constraint = _make_constraint(vector_space.sub(1))
	constraint.set_value_at_t_step(0.4)  # accepted
	constraint.set_value_at_t_step(0.7)  # about to fail
	constraint.restore_old_value()
	constraint.set_value_at_t_step(0.5)  # retry at a smaller dt
	assert constraint.expression.dtau == pytest.approx(0.1, rel=1e-12, abs=0.0)  # 0.5 - 0.4


def test_homogenize_zeroes_dtau(vector_space: dolfin.FunctionSpace) -> None:
	r"""``homogenize`` sets ``dtau = 0`` (Newton iterations 2+)."""
	constraint = _make_constraint(vector_space.sub(1))
	constraint.set_value_at_t_step(0.4)
	constraint.homogenize()
	assert constraint.expression.dtau == pytest.approx(0.0, rel=0.0, abs=1e-12)


def test_held_step_never_applies_a_further_increment(vector_space: dolfin.FunctionSpace) -> None:
	r"""``tau_ini == tau_fin`` gives ``dtau = 0`` at every step."""
	constraint = _make_constraint(vector_space.sub(1), tau_ini=1.0, tau_fin=1.0)
	for t_step in (0.1, 0.5, 0.9, 1.0):
		constraint.set_value_at_t_step(t_step)
		assert constraint.expression.dtau == pytest.approx(0.0, rel=0.0, abs=1e-12)


# =============================================================================
# add_expression_constraint (Problem.add_constraint counterpart)
# =============================================================================


def test_add_appends_to_the_given_step_only(
	vector_space: dolfin.FunctionSpace, boundary_markers: dolfin.MeshFunction, problem: SimpleNamespace
) -> None:
	r"""The returned constraint is appended to ``steps[k_step]`` and nowhere else."""
	constraint = add_expression_constraint(
		problem, vector_space.sub(1), "dtau*x[1]", boundary_markers, 1, k_step=1, val_ini=0.0, val_fin=1.0
	)
	assert isinstance(constraint, ExpressionFaceConstraint)
	assert problem.steps[1].constraints == [constraint]
	assert problem.steps[0].constraints == []


def test_add_imposes_the_field_on_the_marker(
	vector_space: dolfin.FunctionSpace, boundary_markers: dolfin.MeshFunction, problem: SimpleNamespace
) -> None:
	r"""Marker 1, ramp 0 -> 1, ``theta0``: :math:`u_z = -\Delta\tau\, y \sin\theta_0`, :math:`\Delta\tau = 1`."""
	theta0 = math.pi / 6.0
	constraint = add_expression_constraint(
		problem,
		vector_space.sub(2),
		"-dtau*x[1]*sin(theta0)",
		boundary_markers,
		1,
		k_step=0,
		parameters={"theta0": theta0},
		val_ini=0.0,
		val_fin=1.0,
	)
	constraint.set_value_at_t_step(1.0)

	values = _apply_and_evaluate(constraint, vector_space, _BOTTOM_FACE_POINTS, component_index=2)
	expected = [-point[1] * math.sin(theta0) for point in _BOTTOM_FACE_POINTS]

	assert values == pytest.approx(expected, rel=0.0, abs=1e-10)


def test_add_with_val_holds_the_field(
	vector_space: dolfin.FunctionSpace, boundary_markers: dolfin.MeshFunction, problem: SimpleNamespace
) -> None:
	r"""``val`` alone holds :math:`\tau`: ``dtau = 0`` at every step."""
	constraint = add_expression_constraint(
		problem, vector_space.sub(1), "dtau*x[1]", boundary_markers, 1, k_step=0, val=1.0
	)
	for t_step in (0.5, 1.0):
		constraint.set_value_at_t_step(t_step)
		assert constraint.expression.dtau == pytest.approx(0.0, rel=0.0, abs=1e-12)
