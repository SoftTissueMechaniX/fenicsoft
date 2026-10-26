r"""Prescribed cell fraction :math:`\phi_c(\mathbf{x})`: smoothed :math:`\tanh` steps of an in-plane distance.

* :func:`from_distance_to_points`: no cells near 2D points (e.g. pillar axes).
* :func:`from_distance_to_rectangle_interior`: cells inside a rectangle only.

:math:`0 \le \phi_c \le \phi_{max}`, preserved by ``dolfin.interpolate`` (``project`` undershoots across steep steps).
Both fields are constant along :math:`z`.
"""

from typing import Sequence, Tuple

import dolfin


def _min_distance_cpp_expression(points: Sequence[Tuple[float, float]]) -> str:
	r"""C++ code of :math:`\min_i \lVert (x, y) - (x_i, y_i) \rVert` (points baked in as ``float`` literals).

	Args:
	    points: Non-empty 2D points :math:`(x_i, y_i)`.

	Returns:
	    C++ snippet for a ``dolfin.Expression``.

	Raises:
	    ValueError: If ``points`` is empty.
	"""
	if len(points) == 0:
		raise ValueError("'points' must be non-empty: at least one 2D point is required.")

	terms = [
		f"std::sqrt((x[0]-({float(px)!r}))*(x[0]-({float(px)!r})) + (x[1]-({float(py)!r}))*(x[1]-({float(py)!r})))"
		for px, py in points
	]

	expr = terms[0]
	for term in terms[1:]:
		expr = f"std::min({expr}, {term})"
	return expr


def from_distance_to_points(
	mesh: dolfin.Mesh,
	points: Sequence[Tuple[float, float]],
	max_val: float,
	transition_radius: float,
	transition_eps: float,
	family: str = "DG",
	degree: int = 0,
) -> dolfin.Function:
	r"""Cell fraction suppressed near 2D points.

	.. math::
		\phi_c = \frac{\phi_{max}}{2}\Big[1 + \tanh\frac{d_{min} - r_0}{\epsilon}\Big], \qquad
		d_{min} = \min_i \lVert (x, y) - (x_i, y_i) \rVert

	Args:
	    mesh: Mesh.
	    points: Points :math:`(x_i, y_i)`.
	    max_val: :math:`\phi_{max}`.
	    transition_radius: :math:`r_0`.
	    transition_eps: :math:`\epsilon > 0`.
	    family: Element family.
	    degree: Element degree.

	Returns:
	    :math:`\phi_c`, interpolated.

	Raises:
	    ValueError: If ``points`` is empty or :math:`\epsilon \le 0`.
	"""
	if transition_eps <= 0.0:
		raise ValueError(f"'transition_eps' must be strictly positive (got {transition_eps}).")

	min_dist_cpp = _min_distance_cpp_expression(points)
	cppcode = f"max_val * 0.5 * (1.0 + tanh((({min_dist_cpp}) - r0) / eps))"

	phi_c_expr = dolfin.Expression(
		cppcode,
		max_val=max_val,
		r0=transition_radius,
		eps=transition_eps,
		degree=2,
	)

	space = dolfin.FunctionSpace(mesh, family, degree)
	phi_c = dolfin.interpolate(phi_c_expr, space)
	return phi_c


def from_distance_to_rectangle_interior(
	mesh: dolfin.Mesh,
	x_bounds: Tuple[float, float],
	y_bounds: Tuple[float, float],
	max_val: float,
	transition_eps: float,
	family: str = "DG",
	degree: int = 0,
) -> dolfin.Function:
	r"""Cell fraction confined to the rectangle :math:`[x_0, x_1] \times [y_0, y_1]`.

	.. math::
		\phi_c = \frac{\phi_{max}}{2}\Big[1 + \tanh\frac{d}{\epsilon}\Big], \qquad
		d = \min(x - x_0,\ x_1 - x,\ y - y_0,\ y_1 - y)

	(:math:`d > 0` inside, :math:`d < 0` outside).

	Args:
	    mesh: Mesh.
	    x_bounds: :math:`(x_0, x_1)`, :math:`x_0 < x_1`.
	    y_bounds: :math:`(y_0, y_1)`, :math:`y_0 < y_1`.
	    max_val: :math:`\phi_{max}`.
	    transition_eps: :math:`\epsilon > 0`.
	    family: Element family.
	    degree: Element degree.

	Returns:
	    :math:`\phi_c`, interpolated.

	Raises:
	    ValueError: If :math:`\epsilon \le 0` or the bounds are not increasing.
	"""
	if transition_eps <= 0.0:
		raise ValueError(f"'transition_eps' must be strictly positive (got {transition_eps}).")

	x0, x1 = x_bounds
	if not (x0 < x1):
		raise ValueError(f"'x_bounds' must satisfy x0 < x1 (got {x_bounds}).")

	y0, y1 = y_bounds
	if not (y0 < y1):
		raise ValueError(f"'y_bounds' must satisfy y0 < y1 (got {y_bounds}).")

	cppcode = (
		"max_val * 0.5 * (1.0 + tanh(std::min(std::min(x[0] - x0, x1 - x[0]), std::min(x[1] - y0, y1 - x[1])) / eps))"
	)

	phi_c_expr = dolfin.Expression(
		cppcode,
		max_val=max_val,
		x0=x0,
		x1=x1,
		y0=y0,
		y1=y1,
		eps=transition_eps,
		degree=2,
	)

	space = dolfin.FunctionSpace(mesh, family, degree)
	phi_c = dolfin.interpolate(phi_c_expr, space)
	return phi_c
