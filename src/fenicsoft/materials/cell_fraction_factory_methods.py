r"""Cellular volume fraction (:math:`\phi_c`) factory methods.

This module builds *spatially varying*, prescribed cellular volume fraction
fields :math:`\phi_c(\mathbf{x})` (e.g. to seed
:class:`fenicsoft.materials.cell.active.aniso.law.Parameters.phi_c`) as
smoothed :math:`\tanh` steps of an in-plane distance:

- :func:`from_distance_to_points`: cells suppressed near a set of 2D points
  (e.g. micropillar axes);
- :func:`from_distance_to_rectangle_interior`: cells confined to an interior
  rectangle, away from the whole domain perimeter.

Both fields satisfy :math:`0 \le \phi_c(\mathbf{x}) \le \phi_{max}` by
construction. They are placed on the target space with
:func:`dolfin.interpolate` (nodal evaluation), which preserves these bounds,
rather than :func:`dolfin.project`, whose :math:`L^2` fit can undershoot below
zero across a steep transition.
"""

from typing import Sequence, Tuple

import dolfin


def _min_distance_cpp_expression(points: Sequence[Tuple[float, float]]) -> str:
	r"""Build a C++ expression computing :math:`\min_i \lVert (x,y) - (x_i,y_i) \rVert_2`.

	Args:
	    points: Non-empty sequence of :math:`(x_i, y_i)` 2D point coordinates.

	Returns:
	    str: A C++ snippet (using nested ``std::min`` calls over one
	    ``std::sqrt(...)`` term per point) suitable for embedding inside a
	    :class:`dolfin.Expression` ``cppcode`` string. Each coordinate is
	    cast to a Python :class:`float` and baked in as an exact literal (via
	    ``repr``), not passed as a runtime parameter -- acceptable since the
	    point set is fixed at construction time and never varies during a
	    solve. The cast keeps the literal valid C++ for NumPy scalars (whose
	    ``repr`` is e.g. ``np.float64(0.5)`` with NumPy >= 2).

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
	r"""Build a cell-fraction field, smoothly suppressed near a set of 2D points.

	Constructs the field

	.. math::

	    \phi_c(\mathbf{x}) = \frac{\phi_{max}}{2} \left[ 1 + \tanh\left(
	    \frac{d_{min}(\mathbf{x}) - r_0}{\epsilon} \right) \right], \quad
	    d_{min}(\mathbf{x}) = \min_{i} \left\lVert (x, y) - (x_i, y_i)
	    \right\rVert_2

	as a :class:`dolfin.Expression` and interpolates it onto a scalar
	:class:`dolfin.FunctionSpace` on ``mesh`` (see the module docstring for
	why ``interpolate``, not ``project``, is used). Only the in-plane
	:math:`(x, y)` coordinates enter :math:`d_{min}`: the field is constant
	along :math:`z`, so a point's full through-thickness column is
	suppressed, not just its immediate neighborhood.

	Suitable when the cell-populated region is "everywhere except a set of
	small local disks" (e.g. small point-like obstacles scattered through an
	otherwise cell-populated domain). If instead cells should be confined to
	a single, shrunken *interior* region away from the domain's entire outer
	perimeter (e.g. a tissue whose whole clamped edge, not just discrete
	points on it, should be cell-free), use
	:func:`from_distance_to_rectangle_interior` instead.

	Examples:
	    .. code-block:: python

	        import dolfin
	        from fenicsoft.materials import cell_fraction

	        mesh = dolfin.UnitCubeMesh(10, 10, 10)
	        pillar_centers = [(0.2, 0.2), (0.8, 0.8)]
	        phi_c = cell_fraction.from_distance_to_points(
	            mesh,
	            pillar_centers,
	            max_val=0.15,
	            transition_radius=0.1,
	            transition_eps=0.02,
	        )

	Args:
	    mesh: The dolfin mesh to interpolate the function space onto.
	    points: Non-empty sequence of :math:`(x_i, y_i)` 2D point coordinates
	        (e.g. micropillar in-plane centers) to suppress :math:`\phi_c` around.
	    max_val: The cell fraction :math:`\phi_{max}` far from every point.
	    transition_radius: The radius :math:`r_0` of the (smoothed) cell-free
	        zone around each point.
	    transition_eps: The transition width :math:`\epsilon` controlling how
	        sharply :math:`\phi_c` rises from 0 to :math:`\phi_{max}` around
	        :math:`d_{min} = r_0`. Smaller values approach a sharp indicator
	        function; must be strictly positive to avoid a division by zero.
	    family: The finite element family for the returned field. Defaults to
	        "DG" (Discontinuous Galerkin).
	    degree: The finite element degree for the returned field. Defaults to
	        0 (constant per element).

	Returns:
	    dolfin.Function: The interpolated, spatially varying cell-fraction
	    field, with values strictly within :math:`[0, \phi_{max}]`.

	Raises:
	    ValueError: If ``points`` is empty or ``transition_eps`` is not
	        strictly positive.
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
	r"""Build a cell-fraction field, confined to a shrunken interior rectangle.

	Constructs the field

	.. math::

	    \phi_c(\mathbf{x}) = \frac{\phi_{max}}{2} \left[ 1 + \tanh\left(
	    \frac{d(\mathbf{x})}{\epsilon} \right) \right], \quad
	    d(\mathbf{x}) = \min(x - x_0,\ x_1 - x,\ y - y_0,\ y_1 - y)

	as a :class:`dolfin.Expression` and interpolates it onto a scalar
	:class:`dolfin.FunctionSpace` on ``mesh`` (see the module docstring for
	why ``interpolate``, not ``project``, is used). :math:`d(\mathbf{x})` is
	an axis-aligned (:math:`L^\infty`-style) approximate signed distance to
	the rectangle :math:`[x_0, x_1] \times [y_0, y_1]`: positive (and equal
	to the true Euclidean distance to the nearest edge) for points well
	inside the rectangle, negative outside it, and exactly :math:`0` on its
	boundary. As with :func:`from_distance_to_points`, only the in-plane
	:math:`(x, y)` coordinates enter :math:`d`: the field is constant along
	:math:`z`.

	Suitable when the cell-populated region is the tissue's own *interior*,
	away from its entire clamped/supported perimeter -- e.g. a
	micropillar-constrained microtissue whose pillars line every outer edge
	(as in
	:class:`fenicsoft.mesh_geometries.microtissue_pillars.MicrotissuePillarsGeometry`),
	where cells are expected to populate only a shrunken central region, not
	merely avoid small disks around each individual pillar (that finer
	distinction is what :func:`from_distance_to_points` is for).

	Examples:
	    .. code-block:: python

	        import dolfin
	        from fenicsoft.materials import cell_fraction

	        mesh = dolfin.UnitCubeMesh(10, 10, 10)
	        phi_c = cell_fraction.from_distance_to_rectangle_interior(
	            mesh,
	            x_bounds=(0.2, 0.8),
	            y_bounds=(0.2, 0.8),
	            max_val=0.15,
	            transition_eps=0.02,
	        )

	Args:
	    mesh: The dolfin mesh to interpolate the function space onto.
	    x_bounds: The :math:`(x_0, x_1)` extent of the interior (cell-populated)
	        rectangle, with :math:`x_0 < x_1`.
	    y_bounds: The :math:`(y_0, y_1)` extent of the interior (cell-populated)
	        rectangle, with :math:`y_0 < y_1`.
	    max_val: The cell fraction :math:`\phi_{max}` deep inside the rectangle.
	    transition_eps: The transition width :math:`\epsilon` controlling how
	        sharply :math:`\phi_c` falls from :math:`\phi_{max}` to 0 across
	        the rectangle's own boundary. Smaller values approach a sharp
	        indicator function; must be strictly positive to avoid a division
	        by zero.
	    family: The finite element family for the returned field. Defaults to
	        "DG" (Discontinuous Galerkin).
	    degree: The finite element degree for the returned field. Defaults to
	        0 (constant per element).

	Returns:
	    dolfin.Function: The interpolated, spatially varying cell-fraction
	    field, with values strictly within :math:`[0, \phi_{max}]`.

	Raises:
	    ValueError: If ``transition_eps`` is not strictly positive, or if
	        ``x_bounds``/``y_bounds`` are not strictly increasing pairs.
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
