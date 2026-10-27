r"""Unit tests for :class:`~fenicsoft.constraints.ExpressionFaceConstraint` (requires ``dolfin``).

Imposed values are checked by point evaluation at vertices of a CG1 ``UnitCubeMesh(4, 4, 4)``.
"""

import math

import dolfin
import pytest

from fenicsoft.constraints import ExpressionFaceConstraint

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


# Exact mesh vertices lying on the z=0 face of UnitCubeMesh(4, 4, 4) (grid step 0.25).
_BOTTOM_FACE_POINTS = [(0.25, 0.0, 0.0), (0.25, 0.5, 0.0), (0.25, 1.0, 0.0)]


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


def test_bc_is_a_real_dirichletbc_via_sub_domain(vector_space: dolfin.FunctionSpace) -> None:
	r"""With ``sub_domain``, ``.bc`` is a ``dolfin.DirichletBC``."""
	constraint = ExpressionFaceConstraint(
		function_space=vector_space.sub(1),
		cppcode="dtau*x[1]",
		spatial_kwargs={},
		sub_domain=_BottomFace(),
	)
	assert isinstance(constraint.bc, dolfin.DirichletBC)


def test_bc_is_a_real_dirichletbc_via_sub_domains_marker(
	vector_space: dolfin.FunctionSpace, boundary_markers: dolfin.MeshFunction
) -> None:
	r"""With ``sub_domains``/``sub_domain_id``, ``.bc`` is a ``dolfin.DirichletBC``."""
	constraint = ExpressionFaceConstraint(
		function_space=vector_space.sub(1),
		cppcode="dtau*x[1]",
		spatial_kwargs={},
		sub_domains=boundary_markers,
		sub_domain_id=1,
	)
	assert isinstance(constraint.bc, dolfin.DirichletBC)


def test_raises_without_any_domain_spec(vector_space: dolfin.FunctionSpace) -> None:
	r"""No domain specification raises ``AssertionError``."""
	with pytest.raises(AssertionError):
		ExpressionFaceConstraint(
			function_space=vector_space.sub(1),
			cppcode="dtau*x[1]",
			spatial_kwargs={},
		)


def test_raises_with_both_domain_specs(
	vector_space: dolfin.FunctionSpace, boundary_markers: dolfin.MeshFunction
) -> None:
	r"""Both ``sub_domain`` and ``sub_domains``/``sub_domain_id`` raise ``AssertionError``."""
	with pytest.raises(AssertionError):
		ExpressionFaceConstraint(
			function_space=vector_space.sub(1),
			cppcode="dtau*x[1]",
			spatial_kwargs={},
			sub_domain=_BottomFace(),
			sub_domains=boundary_markers,
			sub_domain_id=1,
		)


# =============================================================================
# Field genuinely varies over the face (the whole point of this class)
# =============================================================================


def test_field_varies_with_y_not_uniform(vector_space: dolfin.FunctionSpace) -> None:
	r"""Imposed field varies over the face: :math:`u_y = \Delta\tau\, y` with :math:`\Delta\tau = 1`."""
	constraint = ExpressionFaceConstraint(
		function_space=vector_space.sub(1),
		cppcode="dtau*x[1]",
		spatial_kwargs={},
		sub_domain=_BottomFace(),
		tau_ini=0.0,
		tau_fin=1.0,
	)
	constraint.set_value_at_t_step(1.0)  # increment 0 -> 1: dtau == 1.0

	values = _apply_and_evaluate(constraint, vector_space, _BOTTOM_FACE_POINTS, component_index=1)
	expected = [point[1] for point in _BOTTOM_FACE_POINTS]  # dtau=1, so u_y == y

	assert values == pytest.approx(expected, abs=1e-10)
	# Genuinely position-dependent: not every constrained point has the same value.
	assert len({round(v, 10) for v in values}) > 1


def test_spatial_kwargs_are_baked_in(vector_space: dolfin.FunctionSpace) -> None:
	r"""``spatial_kwargs`` (``theta0``) act as constants in ``cppcode``: :math:`u_z = -\Delta\tau\, y \sin\theta_0`."""
	theta0 = math.pi / 6.0
	constraint = ExpressionFaceConstraint(
		function_space=vector_space.sub(2),
		cppcode="-dtau*x[1]*sin(theta0)",
		spatial_kwargs={"theta0": theta0},
		sub_domain=_BottomFace(),
		tau_ini=0.0,
		tau_fin=1.0,
	)
	constraint.set_value_at_t_step(1.0)

	values = _apply_and_evaluate(constraint, vector_space, _BOTTOM_FACE_POINTS, component_index=2)
	expected = [-point[1] * math.sin(theta0) for point in _BOTTOM_FACE_POINTS]

	assert values == pytest.approx(expected, abs=1e-10)


# =============================================================================
# Ramp / increment / homogenize / restore mechanics
# =============================================================================


def test_first_substep_applies_the_full_increment_from_tau_ini(vector_space: dolfin.FunctionSpace) -> None:
	r"""First ``set_value_at_t_step(0.4)`` gives ``dtau = tau(0.4) - tau_ini = 0.4``."""
	constraint = ExpressionFaceConstraint(
		function_space=vector_space.sub(1),
		cppcode="dtau*x[1]",
		spatial_kwargs={},
		sub_domain=_BottomFace(),
		tau_ini=0.0,
		tau_fin=1.0,
	)
	constraint.set_value_at_t_step(0.4)
	assert constraint.expression.dtau == pytest.approx(0.4, rel=1e-12, abs=0.0)  # 0.4 - 0.0


def test_second_substep_applies_only_the_new_increment(vector_space: dolfin.FunctionSpace) -> None:
	r"""A second call (0.4 then 0.7) gives the increment ``dtau = 0.3``, not the absolute value."""
	constraint = ExpressionFaceConstraint(
		function_space=vector_space.sub(1),
		cppcode="dtau*x[1]",
		spatial_kwargs={},
		sub_domain=_BottomFace(),
		tau_ini=0.0,
		tau_fin=1.0,
	)
	constraint.set_value_at_t_step(0.4)
	constraint.set_value_at_t_step(0.7)
	assert constraint.expression.dtau == pytest.approx(0.3, rel=1e-12, abs=0.0)  # 0.7 - 0.4, not 0.7


def test_restore_old_value_rewinds_bookkeeping_for_a_retry(vector_space: dolfin.FunctionSpace) -> None:
	r"""After ``restore_old_value``, a retry at 0.5 gives ``dtau`` from the last accepted state (0.1)."""
	constraint = ExpressionFaceConstraint(
		function_space=vector_space.sub(1),
		cppcode="dtau*x[1]",
		spatial_kwargs={},
		sub_domain=_BottomFace(),
		tau_ini=0.0,
		tau_fin=1.0,
	)
	constraint.set_value_at_t_step(0.4)  # accepted
	constraint.set_value_at_t_step(0.7)  # about to fail
	constraint.restore_old_value()
	constraint.set_value_at_t_step(0.5)  # retry at a smaller dt
	assert constraint.expression.dtau == pytest.approx(0.1, rel=1e-12, abs=0.0)  # 0.5 - 0.4


def test_homogenize_zeroes_dtau(vector_space: dolfin.FunctionSpace) -> None:
	r"""``homogenize`` sets ``dtau = 0`` (Newton iterations 2+)."""
	constraint = ExpressionFaceConstraint(
		function_space=vector_space.sub(1),
		cppcode="dtau*x[1]",
		spatial_kwargs={},
		sub_domain=_BottomFace(),
		tau_ini=0.0,
		tau_fin=1.0,
	)
	constraint.set_value_at_t_step(0.4)
	constraint.homogenize()
	assert constraint.expression.dtau == pytest.approx(0.0, rel=0.0, abs=1e-12)


def test_held_step_never_applies_a_further_increment(vector_space: dolfin.FunctionSpace) -> None:
	r"""``tau_ini == tau_fin`` gives ``dtau = 0`` at every step."""
	constraint = ExpressionFaceConstraint(
		function_space=vector_space.sub(1),
		cppcode="dtau*x[1]",
		spatial_kwargs={},
		sub_domain=_BottomFace(),
		tau_ini=1.0,
		tau_fin=1.0,
	)
	for t_step in (0.1, 0.5, 0.9, 1.0):
		constraint.set_value_at_t_step(t_step)
		assert constraint.expression.dtau == pytest.approx(0.0, rel=0.0, abs=1e-12)
