r"""Unit tests for the cellular volume fraction (:math:`\phi_c`) factory methods.

This module validates the pure-Python C++ snippet builder
(:func:`fenicsoft.materials.cell_fraction_factory_methods._min_distance_cpp_expression`)
and both projected spatial field factories
(:func:`fenicsoft.materials.cell_fraction_factory_methods.from_distance_to_points`,
:func:`fenicsoft.materials.cell_fraction_factory_methods.from_distance_to_rectangle_interior`),
mirroring the conventions of ``test_orientation_fabrics.py`` (real
:class:`dolfin.Mesh`/:class:`dolfin.Expression` objects, evaluated at exact
points via ``.eval()``, rather than mocked).

.. warning::
    This module's ``dolfin``-executing tests have not yet been run against a
    real dolfin installation (unavailable in the sandbox this module was
    written in -- see ``ISSUE_64_description.md``). Run them in the
    devcontainer before trusting the rest of the microtissue pipeline against
    the spatial :math:`\phi_c(\mathbf{x})` design.
"""

import dolfin
import numpy as np
import pytest

from fenicsoft.materials import cell_fraction_factory_methods as cell_fraction

# =============================================================================
# Tests: _min_distance_cpp_expression (pure Python, no dolfin needed)
# =============================================================================


def test_min_distance_expression_empty_points_raises() -> None:
	"""An empty point set is not a valid distance field: there is nothing to be far from."""
	with pytest.raises(ValueError, match="non-empty"):
		cell_fraction._min_distance_cpp_expression([])


def test_min_distance_expression_single_point() -> None:
	"""Verify the exact C++ snippet generated for a single point (no std::min wrapping)."""
	expr = cell_fraction._min_distance_cpp_expression([(0.5, 0.25)])
	assert expr == "sqrt((x[0]-(0.5))*(x[0]-(0.5)) + (x[1]-(0.25))*(x[1]-(0.25)))"
	assert "std::min(" not in expr


def test_min_distance_expression_multiple_points_nested_min() -> None:
	"""Verify N points produce N-1 left-associated, nested std::min(...) wraps."""
	points = [(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)]
	expr = cell_fraction._min_distance_cpp_expression(points)

	# 3 points -> 2 nested wraps: std::min(std::min(p0, p1), p2).
	assert expr.count("std::min(") == 2
	assert expr.startswith("std::min(std::min(")

	for x, y in points:
		assert f"({x!r})" in expr
		assert f"({y!r})" in expr


def test_min_distance_expression_bakes_in_exact_float_repr() -> None:
	"""Verify each point's coordinates are baked in via repr(), not passed as runtime parameters."""
	expr = cell_fraction._min_distance_cpp_expression([(1.0 / 3.0, -2.5)])
	assert repr(1.0 / 3.0) in expr
	assert repr(-2.5) in expr


# =============================================================================
# Tests: from_distance_to_points -- input validation
# =============================================================================


@pytest.mark.parametrize("bad_eps", [0.0, -1e-6])
def test_from_distance_to_points_non_positive_eps_raises(bad_eps: float) -> None:
	"""transition_eps must be strictly positive to avoid a division by zero in the tanh argument."""
	mesh = dolfin.UnitCubeMesh(2, 2, 2)
	with pytest.raises(ValueError, match="transition_eps"):
		cell_fraction.from_distance_to_points(
			mesh, [(0.5, 0.5)], max_val=1.0, transition_radius=0.1, transition_eps=bad_eps
		)


def test_from_distance_to_points_empty_points_raises() -> None:
	"""An empty point set propagates the same ValueError as _min_distance_cpp_expression."""
	mesh = dolfin.UnitCubeMesh(2, 2, 2)
	with pytest.raises(ValueError, match="non-empty"):
		cell_fraction.from_distance_to_points(mesh, [], max_val=1.0, transition_radius=0.1, transition_eps=0.01)


# =============================================================================
# Tests: from_distance_to_points -- projected field shape (dolfin-dependent)
# =============================================================================


def test_from_distance_to_points_near_and_far_values() -> None:
	"""Verify phi_c is near 0 right at a point and near max_val far away from it."""
	mesh = dolfin.UnitCubeMesh(8, 8, 8)
	max_val = 0.8
	phi_c = cell_fraction.from_distance_to_points(
		mesh,
		[(0.5, 0.5)],
		max_val=max_val,
		transition_radius=0.1,
		transition_eps=0.01,
		family="CG",
		degree=1,
	)

	val_near = np.zeros(1)
	phi_c.eval(val_near, np.array([0.5, 0.5, 0.5]))
	assert val_near[0] == pytest.approx(0.0, abs=0.05)

	val_far = np.zeros(1)
	phi_c.eval(val_far, np.array([0.0, 0.0, 0.5]))
	assert val_far[0] == pytest.approx(max_val, abs=0.05)


def test_from_distance_to_points_ignores_z_coordinate() -> None:
	"""Verify the field is constant along z: a point's whole through-thickness column is suppressed."""
	mesh = dolfin.UnitCubeMesh(8, 8, 8)
	phi_c = cell_fraction.from_distance_to_points(
		mesh,
		[(0.5, 0.5)],
		max_val=1.0,
		transition_radius=0.1,
		transition_eps=0.01,
		family="CG",
		degree=1,
	)

	val_bottom = np.zeros(1)
	phi_c.eval(val_bottom, np.array([0.5, 0.5, 0.0]))
	val_top = np.zeros(1)
	phi_c.eval(val_top, np.array([0.5, 0.5, 1.0]))

	assert val_bottom[0] == pytest.approx(val_top[0], abs=0.02)


def test_from_distance_to_points_multiple_points_each_suppress_locally() -> None:
	"""Verify phi_c is suppressed near *every* given point, not just the first in the list."""
	mesh = dolfin.UnitCubeMesh(10, 10, 10)
	points = [(0.2, 0.2), (0.8, 0.8)]
	max_val = 1.0
	phi_c = cell_fraction.from_distance_to_points(
		mesh,
		points,
		max_val=max_val,
		transition_radius=0.05,
		transition_eps=0.01,
		family="CG",
		degree=1,
	)

	for x, y in points:
		val = np.zeros(1)
		phi_c.eval(val, np.array([x, y, 0.5]))
		assert val[0] == pytest.approx(0.0, abs=0.05)

	# Far from both points (roughly equidistant, well beyond the transition radius).
	val_far = np.zeros(1)
	phi_c.eval(val_far, np.array([0.5, 0.0, 0.5]))
	assert val_far[0] == pytest.approx(max_val, abs=0.05)


def test_from_distance_to_points_default_family_is_dg0_and_strictly_bounded() -> None:
	"""Verify the default (DG0) family/degree produce a field strictly within [0, max_val].

	Since :func:`from_distance_to_points` now interpolates (direct nodal
	evaluation of an expression already bounded in ``(0, max_val)``) rather
	than projecting (an L2 best-fit, which can overshoot/undershoot near a
	sharp transition), the returned field can never leave its analytic range
	-- no tolerance margin needed, unlike the old project-based version.
	"""
	mesh = dolfin.UnitCubeMesh(4, 4, 4)
	max_val = 0.3
	phi_c = cell_fraction.from_distance_to_points(
		mesh, [(0.5, 0.5)], max_val=max_val, transition_radius=0.1, transition_eps=0.02
	)

	assert str(phi_c.function_space().ufl_element().family()) in ("Discontinuous Lagrange", "DQ")
	assert phi_c.function_space().ufl_element().degree() == 0

	values = phi_c.vector().get_local()
	assert values.min() >= 0.0
	assert values.max() <= max_val


# =============================================================================
# Tests: from_distance_to_rectangle_interior -- input validation
# =============================================================================


@pytest.mark.parametrize("bad_eps", [0.0, -1e-6])
def test_from_distance_to_rectangle_interior_non_positive_eps_raises(bad_eps: float) -> None:
	"""transition_eps must be strictly positive to avoid a division by zero in the tanh argument."""
	mesh = dolfin.UnitCubeMesh(2, 2, 2)
	with pytest.raises(ValueError, match="transition_eps"):
		cell_fraction.from_distance_to_rectangle_interior(
			mesh, x_bounds=(0.2, 0.8), y_bounds=(0.2, 0.8), max_val=1.0, transition_eps=bad_eps
		)


def test_from_distance_to_rectangle_interior_non_increasing_x_bounds_raises() -> None:
	"""x_bounds must satisfy x0 < x1."""
	mesh = dolfin.UnitCubeMesh(2, 2, 2)
	with pytest.raises(ValueError, match="x_bounds"):
		cell_fraction.from_distance_to_rectangle_interior(
			mesh, x_bounds=(0.8, 0.2), y_bounds=(0.2, 0.8), max_val=1.0, transition_eps=0.01
		)


def test_from_distance_to_rectangle_interior_non_increasing_y_bounds_raises() -> None:
	"""y_bounds must satisfy y0 < y1."""
	mesh = dolfin.UnitCubeMesh(2, 2, 2)
	with pytest.raises(ValueError, match="y_bounds"):
		cell_fraction.from_distance_to_rectangle_interior(
			mesh, x_bounds=(0.2, 0.8), y_bounds=(0.5, 0.5), max_val=1.0, transition_eps=0.01
		)


# =============================================================================
# Tests: from_distance_to_rectangle_interior -- projected field shape (dolfin-dependent)
# =============================================================================


def test_from_distance_to_rectangle_interior_center_and_edge_values() -> None:
	"""Verify phi_c saturates to max_val at the rectangle's center and falls to ~0 at the domain's edges."""
	mesh = dolfin.UnitCubeMesh(10, 10, 10)
	max_val = 0.2
	phi_c = cell_fraction.from_distance_to_rectangle_interior(
		mesh,
		x_bounds=(0.3, 0.7),
		y_bounds=(0.3, 0.7),
		max_val=max_val,
		transition_eps=0.01,
		family="CG",
		degree=1,
	)

	val_center = np.zeros(1)
	phi_c.eval(val_center, np.array([0.5, 0.5, 0.5]))
	assert val_center[0] == pytest.approx(max_val, abs=0.01)

	# Every one of the four outer domain edges should be suppressed, not just one.
	for edge_point in ((0.0, 0.5, 0.5), (1.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 1.0, 0.5)):
		val_edge = np.zeros(1)
		phi_c.eval(val_edge, np.array(edge_point))
		assert val_edge[0] == pytest.approx(0.0, abs=0.01)


def test_from_distance_to_rectangle_interior_ignores_z_coordinate() -> None:
	"""Verify the field is constant along z: the interior rectangle's whole through-thickness is populated."""
	mesh = dolfin.UnitCubeMesh(8, 8, 8)
	phi_c = cell_fraction.from_distance_to_rectangle_interior(
		mesh, x_bounds=(0.3, 0.7), y_bounds=(0.3, 0.7), max_val=1.0, transition_eps=0.01, family="CG", degree=1
	)

	val_bottom = np.zeros(1)
	phi_c.eval(val_bottom, np.array([0.5, 0.5, 0.0]))
	val_top = np.zeros(1)
	phi_c.eval(val_top, np.array([0.5, 0.5, 1.0]))

	assert val_bottom[0] == pytest.approx(val_top[0], abs=0.02)


def test_from_distance_to_rectangle_interior_default_family_is_dg0_and_strictly_bounded() -> None:
	"""Verify the default (DG0) family/degree produce a field strictly within [0, max_val]."""
	mesh = dolfin.UnitCubeMesh(6, 6, 6)
	max_val = 0.15
	phi_c = cell_fraction.from_distance_to_rectangle_interior(
		mesh, x_bounds=(0.25, 0.75), y_bounds=(0.25, 0.75), max_val=max_val, transition_eps=0.02
	)

	assert str(phi_c.function_space().ufl_element().family()) in ("Discontinuous Lagrange", "DQ")
	assert phi_c.function_space().ufl_element().degree() == 0

	values = phi_c.vector().get_local()
	assert values.min() >= 0.0
	assert values.max() <= max_val
