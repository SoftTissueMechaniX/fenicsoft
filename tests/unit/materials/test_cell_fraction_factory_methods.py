r"""Unit tests for :mod:`fenicsoft.materials.cell_fraction_factory_methods` (:math:`\phi_c` fields).

Real meshes and expressions, evaluated pointwise. Requires ``dolfin``.
"""

import dolfin
import numpy as np
import pytest

from fenicsoft.materials import cell_fraction_factory_methods as cell_fraction

REL_TOL = 1e-12
ABS_TOL = 1e-12


def _ref_points(x: np.ndarray, y: np.ndarray, points: list, max_val: float, radius: float, eps: float) -> np.ndarray:
	r"""Reference :math:`\frac{\phi_{max}}{2}(1 + \tanh\frac{d_{min} - r_0}{\varepsilon})`, nearest-point distance."""
	d_min = np.min([np.hypot(np.asarray(x) - px, np.asarray(y) - py) for px, py in points], axis=0)
	return 0.5 * max_val * (1.0 + np.tanh((d_min - radius) / eps))


def _ref_rectangle(
	x: np.ndarray, y: np.ndarray, x_bounds: tuple, y_bounds: tuple, max_val: float, eps: float
) -> np.ndarray:
	r"""Reference :math:`\frac{\phi_{max}}{2}(1 + \tanh\frac{d}{\varepsilon})`, d signed distance to the edges."""
	x, y = np.asarray(x), np.asarray(y)
	d = np.minimum(np.minimum(x - x_bounds[0], x_bounds[1] - x), np.minimum(y - y_bounds[0], y_bounds[1] - y))
	return 0.5 * max_val * (1.0 + np.tanh(d / eps))


def _eval(phi_c: dolfin.Function, point: tuple) -> float:
	r"""Value of a scalar Function at a 3D point."""
	val = np.zeros(1)
	phi_c.eval(val, np.array(point, dtype=float))
	return float(val[0])


# =============================================================================
# Tests: _min_distance_cpp_expression (pure Python, no dolfin needed)
# =============================================================================


def test_min_distance_expression_empty_points_raises() -> None:
	r"""An empty point set raises ValueError."""
	with pytest.raises(ValueError, match="non-empty"):
		cell_fraction._min_distance_cpp_expression([])


def test_min_distance_expression_single_point() -> None:
	r"""One point gives a plain ``std::sqrt`` distance (no ``std::min``)."""
	expr = cell_fraction._min_distance_cpp_expression([(0.5, 0.25)])
	assert expr == "std::sqrt((x[0]-(0.5))*(x[0]-(0.5)) + (x[1]-(0.25))*(x[1]-(0.25)))"
	assert "std::min(" not in expr


def test_min_distance_expression_multiple_points_nested_min() -> None:
	r"""N points give N-1 nested ``std::min`` containing every coordinate."""
	points = [(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)]
	expr = cell_fraction._min_distance_cpp_expression(points)

	# 3 points -> 2 nested wraps: std::min(std::min(p0, p1), p2).
	assert expr.count("std::min(") == 2
	assert expr.startswith("std::min(std::min(")

	for x, y in points:
		assert f"({x!r})" in expr
		assert f"({y!r})" in expr


def test_min_distance_expression_bakes_in_exact_float_repr() -> None:
	r"""Coordinates are written with ``repr()``."""
	expr = cell_fraction._min_distance_cpp_expression([(1.0 / 3.0, -2.5)])
	assert repr(1.0 / 3.0) in expr
	assert repr(-2.5) in expr


def test_min_distance_expression_casts_numpy_coordinates_to_float() -> None:
	r"""NumPy coordinates give the same plain literals as floats."""
	expr = cell_fraction._min_distance_cpp_expression(np.array([[0.5, 0.25]]))
	assert "np." not in expr
	assert expr == cell_fraction._min_distance_cpp_expression([(0.5, 0.25)])


# =============================================================================
# Tests: from_distance_to_points -- input validation
# =============================================================================


def test_from_distance_to_points_matches_analytic_at_dofs() -> None:
	r"""Every CG1 dof equals the reference at its coordinates."""
	mesh = dolfin.UnitCubeMesh(8, 8, 8)
	points = [(0.5, 0.5)]
	max_val, radius, eps = 0.8, 0.125, 0.05
	phi_c = cell_fraction.from_distance_to_points(
		mesh,
		points,
		max_val=max_val,
		transition_radius=radius,
		transition_eps=eps,
		family="CG",
		degree=1,
	)

	coords = phi_c.function_space().tabulate_dof_coordinates()
	expected = _ref_points(coords[:, 0], coords[:, 1], points, max_val, radius, eps)
	np.testing.assert_allclose(phi_c.vector().get_local(), expected, rtol=REL_TOL, atol=ABS_TOL)


@pytest.mark.parametrize("bad_eps", [0.0, -1e-6])
def test_from_distance_to_points_non_positive_eps_raises(bad_eps: float) -> None:
	r"""``transition_eps <= 0`` raises ValueError."""
	mesh = dolfin.UnitCubeMesh(2, 2, 2)
	with pytest.raises(ValueError, match="transition_eps"):
		cell_fraction.from_distance_to_points(
			mesh, [(0.5, 0.5)], max_val=1.0, transition_radius=0.1, transition_eps=bad_eps
		)


def test_from_distance_to_points_empty_points_raises() -> None:
	r"""An empty point set raises ValueError."""
	mesh = dolfin.UnitCubeMesh(2, 2, 2)
	with pytest.raises(ValueError, match="non-empty"):
		cell_fraction.from_distance_to_points(mesh, [], max_val=1.0, transition_radius=0.1, transition_eps=0.01)


# =============================================================================
# Tests: from_distance_to_points -- projected field shape (dolfin-dependent)
# =============================================================================


def test_from_distance_to_points_near_and_far_values() -> None:
	r""":math:`\phi_c` is ~0 at the point, :math:`\phi_{max}` far away and :math:`\phi_{max}/2` at :math:`d = r_0`."""
	mesh = dolfin.UnitCubeMesh(8, 8, 8)
	max_val = 0.8
	phi_c = cell_fraction.from_distance_to_points(
		mesh,
		[(0.5, 0.5)],
		max_val=max_val,
		transition_radius=0.125,
		transition_eps=0.01,
		family="CG",
		degree=1,
	)

	near = _ref_points(0.5, 0.5, [(0.5, 0.5)], max_val, 0.125, 0.01)
	assert _eval(phi_c, (0.5, 0.5, 0.5)) == pytest.approx(near, rel=REL_TOL, abs=ABS_TOL)
	assert _eval(phi_c, (0.0, 0.0, 0.5)) == pytest.approx(max_val, rel=REL_TOL)
	assert _eval(phi_c, (0.625, 0.5, 0.5)) == pytest.approx(0.5 * max_val, rel=REL_TOL)


def test_from_distance_to_points_ignores_z_coordinate() -> None:
	r"""The field is independent of z (:math:`\phi_{max}/2` at :math:`d = r_0` for z = 0 and 1)."""
	mesh = dolfin.UnitCubeMesh(8, 8, 8)
	max_val = 1.0
	phi_c = cell_fraction.from_distance_to_points(
		mesh,
		[(0.5, 0.5)],
		max_val=max_val,
		transition_radius=0.125,
		transition_eps=0.05,
		family="CG",
		degree=1,
	)
	val_bottom = _eval(phi_c, (0.625, 0.5, 0.0))
	val_top = _eval(phi_c, (0.625, 0.5, 1.0))
	assert val_bottom == pytest.approx(0.5 * max_val, rel=REL_TOL)
	assert val_top == pytest.approx(val_bottom, rel=REL_TOL)


def test_from_distance_to_points_multiple_points_each_suppress_locally() -> None:
	r""":math:`\phi_c` is suppressed near every point."""
	mesh = dolfin.UnitCubeMesh(10, 10, 10)
	points = [(0.2, 0.2), (0.8, 0.8)]
	max_val, radius, eps = 1.0, 0.05, 0.01
	phi_c = cell_fraction.from_distance_to_points(
		mesh,
		points,
		max_val=max_val,
		transition_radius=radius,
		transition_eps=eps,
		family="CG",
		degree=1,
	)

	for x, y in points:
		expected = _ref_points(x, y, points, max_val, radius, eps)
		assert _eval(phi_c, (x, y, 0.5)) == pytest.approx(expected, rel=REL_TOL, abs=ABS_TOL)

	assert _eval(phi_c, (0.5, 0.0, 0.5)) == pytest.approx(max_val, rel=REL_TOL)


def test_from_distance_to_points_default_family_is_dg0_and_strictly_bounded() -> None:
	r"""The default space is DG0 and values lie in :math:`[0, \phi_{max}]`."""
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


def test_from_distance_to_rectangle_interior_matches_analytic_at_dofs() -> None:
	r"""Every CG1 dof equals the reference at its coordinates."""
	mesh = dolfin.UnitCubeMesh(8, 8, 8)
	x_bounds, y_bounds, max_val, eps = (0.25, 0.75), (0.25, 0.75), 0.2, 0.05
	phi_c = cell_fraction.from_distance_to_rectangle_interior(
		mesh,
		x_bounds=x_bounds,
		y_bounds=y_bounds,
		max_val=max_val,
		transition_eps=eps,
		family="CG",
		degree=1,
	)

	coords = phi_c.function_space().tabulate_dof_coordinates()
	expected = _ref_rectangle(coords[:, 0], coords[:, 1], x_bounds, y_bounds, max_val, eps)
	np.testing.assert_allclose(phi_c.vector().get_local(), expected, rtol=REL_TOL, atol=ABS_TOL)


@pytest.mark.parametrize("bad_eps", [0.0, -1e-6])
def test_from_distance_to_rectangle_interior_non_positive_eps_raises(bad_eps: float) -> None:
	r"""``transition_eps <= 0`` raises ValueError."""
	mesh = dolfin.UnitCubeMesh(2, 2, 2)
	with pytest.raises(ValueError, match="transition_eps"):
		cell_fraction.from_distance_to_rectangle_interior(
			mesh, x_bounds=(0.2, 0.8), y_bounds=(0.2, 0.8), max_val=1.0, transition_eps=bad_eps
		)


def test_from_distance_to_rectangle_interior_non_increasing_x_bounds_raises() -> None:
	r"""``x0 >= x1`` raises ValueError."""
	mesh = dolfin.UnitCubeMesh(2, 2, 2)
	with pytest.raises(ValueError, match="x_bounds"):
		cell_fraction.from_distance_to_rectangle_interior(
			mesh, x_bounds=(0.8, 0.2), y_bounds=(0.2, 0.8), max_val=1.0, transition_eps=0.01
		)


def test_from_distance_to_rectangle_interior_non_increasing_y_bounds_raises() -> None:
	r"""``y0 >= y1`` raises ValueError."""
	mesh = dolfin.UnitCubeMesh(2, 2, 2)
	with pytest.raises(ValueError, match="y_bounds"):
		cell_fraction.from_distance_to_rectangle_interior(
			mesh, x_bounds=(0.2, 0.8), y_bounds=(0.5, 0.5), max_val=1.0, transition_eps=0.01
		)


# =============================================================================
# Tests: from_distance_to_rectangle_interior -- projected field shape (dolfin-dependent)
# =============================================================================


def test_from_distance_to_rectangle_interior_center_and_edge_values() -> None:
	r""":math:`\phi_c = \phi_{max}` at the center and matches the reference on the domain edges."""
	mesh = dolfin.UnitCubeMesh(10, 10, 10)
	x_bounds, y_bounds, max_val, eps = (0.3, 0.7), (0.3, 0.7), 0.2, 0.01
	phi_c = cell_fraction.from_distance_to_rectangle_interior(
		mesh,
		x_bounds=x_bounds,
		y_bounds=y_bounds,
		max_val=max_val,
		transition_eps=eps,
		family="CG",
		degree=1,
	)

	assert _eval(phi_c, (0.5, 0.5, 0.5)) == pytest.approx(max_val, rel=REL_TOL)

	for x, y, z in ((0.0, 0.5, 0.5), (1.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 1.0, 0.5)):
		expected = _ref_rectangle(x, y, x_bounds, y_bounds, max_val, eps)
		assert _eval(phi_c, (x, y, z)) == pytest.approx(expected, rel=REL_TOL, abs=ABS_TOL)


def test_from_distance_to_rectangle_interior_ignores_z_coordinate() -> None:
	r"""The field is independent of z (:math:`\phi_{max}/2` on the rectangle edge for z = 0 and 1)."""
	mesh = dolfin.UnitCubeMesh(8, 8, 8)
	max_val = 1.0
	phi_c = cell_fraction.from_distance_to_rectangle_interior(
		mesh,
		x_bounds=(0.375, 0.625),
		y_bounds=(0.375, 0.625),
		max_val=max_val,
		transition_eps=0.05,
		family="CG",
		degree=1,
	)

	val_bottom = _eval(phi_c, (0.375, 0.5, 0.0))
	val_top = _eval(phi_c, (0.375, 0.5, 1.0))

	assert val_bottom == pytest.approx(0.5 * max_val, rel=REL_TOL)
	assert val_top == pytest.approx(val_bottom, rel=REL_TOL)


def test_from_distance_to_rectangle_interior_default_family_is_dg0_and_strictly_bounded() -> None:
	r"""The default space is DG0 and values lie in :math:`[0, \phi_{max}]`."""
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
