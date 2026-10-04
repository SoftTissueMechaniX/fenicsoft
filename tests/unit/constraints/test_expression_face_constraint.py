"""Unit tests for ExpressionFaceConstraint.

These tests build real ``dolfin`` meshes/function spaces/DirichletBCs (no
mocking of ``dolfin`` internals), since the whole point of this class is its
interaction with genuine ``dolfin.Expression``/``dolfin.DirichletBC``
machinery. They must run inside the project's FEniCS devcontainer.

Applied boundary values are checked via point evaluation (``u(point)``) at
exact mesh vertices of a coarse, regular ``UnitCubeMesh``, rather than by
indexing into raw dof arrays: since the displacement space is CG1
(nodal/Lagrange), a point evaluation at a mesh vertex equals the nodal value
there, without any need to reason about dof-to-coordinate index mappings.
"""

import math

import dolfin
import pytest

from fenicsoft.constraints import ExpressionFaceConstraint

# =============================================================================
# Fixtures / helpers
# =============================================================================


class _BottomFace(dolfin.SubDomain):
	"""The z=0 face of the unit cube."""

	def inside(self, x: object, on_boundary: bool) -> bool:  # noqa: D102
		return on_boundary and dolfin.near(x[2], 0.0)  # type: ignore[index]


@pytest.fixture
def mesh() -> dolfin.Mesh:
	"""A unit-cube mesh with vertices on a regular 0.25 grid (4 divisions per side)."""
	return dolfin.UnitCubeMesh(4, 4, 4)


@pytest.fixture
def vector_space(mesh: dolfin.Mesh) -> dolfin.FunctionSpace:
	"""A CG1 vector displacement space over the unit cube."""
	return dolfin.VectorFunctionSpace(mesh, "CG", 1)


@pytest.fixture
def boundary_markers(mesh: dolfin.Mesh) -> dolfin.MeshFunction:
	"""A facet MeshFunction with the bottom face (z=0) tagged ``1``."""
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
	"""Applies `constraint.bc` to a fresh zero Function and point-evaluates one component."""
	u = dolfin.Function(function_space)
	constraint.bc.apply(u.vector())
	return [float(u(dolfin.Point(*point))[component_index]) for point in points]


# =============================================================================
# Construction / interface
# =============================================================================


def test_bc_is_a_real_dirichletbc_via_sub_domain(vector_space: dolfin.FunctionSpace) -> None:
	"""With `sub_domain`, `.bc` must be a genuine `dolfin.DirichletBC` consumable by `assemble_system`."""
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
	"""With `sub_domains`/`sub_domain_id` (the path used by the flexion demo), `.bc` is also a real DirichletBC."""
	constraint = ExpressionFaceConstraint(
		function_space=vector_space.sub(1),
		cppcode="dtau*x[1]",
		spatial_kwargs={},
		sub_domains=boundary_markers,
		sub_domain_id=1,
	)
	assert isinstance(constraint.bc, dolfin.DirichletBC)


def test_raises_without_any_domain_spec(vector_space: dolfin.FunctionSpace) -> None:
	"""Neither `sub_domain` nor (`sub_domains`, `sub_domain_id`) provided must fail loudly."""
	with pytest.raises(AssertionError):
		ExpressionFaceConstraint(
			function_space=vector_space.sub(1),
			cppcode="dtau*x[1]",
			spatial_kwargs={},
		)


def test_raises_with_both_domain_specs(
	vector_space: dolfin.FunctionSpace, boundary_markers: dolfin.MeshFunction
) -> None:
	"""Providing both `sub_domain` and `sub_domains`/`sub_domain_id` at once must also fail loudly."""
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
	"""Boundary points at different y must get different imposed values, matching u_y = dtau * y exactly."""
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
	"""`spatial_kwargs` (e.g. `theta0`) must be usable as ordinary constants inside `cppcode`."""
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
	"""The very first `set_value_at_t_step` call must yield `dtau = tau(t_step) - tau_ini`."""
	constraint = ExpressionFaceConstraint(
		function_space=vector_space.sub(1),
		cppcode="dtau*x[1]",
		spatial_kwargs={},
		sub_domain=_BottomFace(),
		tau_ini=0.0,
		tau_fin=1.0,
	)
	constraint.set_value_at_t_step(0.4)
	assert constraint.expression.dtau == pytest.approx(0.4)  # 0.4 - 0.0


def test_second_substep_applies_only_the_new_increment(vector_space: dolfin.FunctionSpace) -> None:
	"""A later call must yield the *increment* since the previous call, not the absolute ramped value."""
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
	assert constraint.expression.dtau == pytest.approx(0.3)  # 0.7 - 0.4, not 0.7


def test_restore_old_value_rewinds_bookkeeping_for_a_retry(vector_space: dolfin.FunctionSpace) -> None:
	"""After a failed substep, the next (smaller) retry must compute its increment from the last accepted state."""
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
	assert constraint.expression.dtau == pytest.approx(0.1)  # 0.5 - 0.4


def test_homogenize_zeroes_dtau(vector_space: dolfin.FunctionSpace) -> None:
	"""`homogenize` must zero the live increment (used for Newton iterations 2+ within a substep)."""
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
	assert constraint.expression.dtau == pytest.approx(0.0)


def test_held_step_never_applies_a_further_increment(vector_space: dolfin.FunctionSpace) -> None:
	"""`tau_ini == tau_fin` (mirroring a plain Constraint's `val=...`) must never move the field again."""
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
		assert constraint.expression.dtau == pytest.approx(0.0)
