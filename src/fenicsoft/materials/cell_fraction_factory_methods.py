r"""Cellular volume fraction (:math:`\phi_c`) factory methods.

This module provides functional methods to build a *spatially varying*
cellular volume fraction field :math:`\phi_c(\mathbf{x})`, suitable for
seeding :class:`fenicsoft.materials.cell.active.aniso.law.Parameters.phi_c`
in the monophasic simplification (where :math:`\phi_c` is a prescribed field
rather than a solved PDE unknown -- see that class's own docstring for the
type annotation permitting either).

Rationale: geometric subdomain vs. spatial field
-----------------------------------------------------
An earlier design excluded cells near a rigid support (e.g. a micropillar)
by carving out a genuine, separately tagged, purely-passive OCC volume
around it (a hard geometric partition). This has two problems: (1) it
requires meshing an often razor-thin sliver of material (the buffer's own
width, which can be smaller than the mesh's minimum element size), a known
source of degenerate/inverted elements and solver divergence; and (2) it is
architecturally inconsistent with the eventual triphasic upgrade, where
:math:`\phi_c` becomes a *solved* field (see
``demos/smooth_muscle_cells/porous_hydrogel``) -- a hard-coded geometric
on/off switch has no natural analogue once :math:`\phi_c` is itself an
unknown of the problem, whereas a smooth, purely *prescribed* function of
position is just an initial condition for that same field.

This module instead follows the pattern already established in
``demos/smooth_muscle_cells/monophasic_environment/hill_cylinder_remodelling``
(a smoothed flat-top step in :math:`z`, keeping cells away from clamped
faces), generalized to the plane in two different ways:
:func:`from_distance_to_points` (cells suppressed near a set of 2D points,
e.g. individual micropillar axes) and :func:`from_distance_to_rectangle_interior`
(cells confined to a shrunken *interior* rectangle, suppressed near *every*
outer edge of the domain at once -- the appropriate choice whenever the
cell-populated region is the tissue's core, away from its whole clamped
perimeter, rather than merely a set of small local exclusion disks; see that
function's own docstring).

Exact bounds via ``interpolate``, not ``project``
-----------------------------------------------------
Both factory functions below build a bounded analytic expression --
:math:`0 \le \phi_c(\mathbf{x}) \le \phi_{max}` everywhere, by construction,
since :math:`0.5 (1 + \tanh(\cdot)) \in (0, 1)` for any finite argument -- and
then place it onto a :class:`dolfin.FunctionSpace` via :func:`dolfin.interpolate`
(direct nodal evaluation of the expression), **not** :func:`dolfin.project`
(an :math:`L^2` best-fit). A cellular volume fraction is a physical quantity
that cannot be negative; :func:`dolfin.project`'s :math:`L^2` minimization can
overshoot/undershoot a sharply-varying target locally (Gibbs-like ringing),
which -- for a field this steep near the transition -- can and does produce
small but strictly negative values acceptable to no downstream user of
:math:`\phi_c`. Direct interpolation instead evaluates the (already-bounded)
expression itself at each degree of freedom, so the projected field can never
leave the expression's own analytic range, at the cost of only being exactly
representable at the underlying space's nodes/cell-centers rather than being
an :math:`L^2`-optimal fit -- an acceptable trade for a field that is only
ever used as a prescribed material coefficient, never differentiated or
solved for.
"""

from typing import Sequence, Tuple

import dolfin


def _min_distance_cpp_expression(points: Sequence[Tuple[float, float]]) -> str:
	r"""Build a C++ expression computing :math:`\min_i \lVert (x,y) - (x_i,y_i) \rVert_2`.

	Args:
	    points: Non-empty sequence of :math:`(x_i, y_i)` 2D point coordinates.

	Returns:
	    str: A C++ snippet (using nested ``std::min`` calls over one
	    ``sqrt(...)`` term per point) suitable for embedding inside a
	    :class:`dolfin.Expression` ``cppcode`` string. Each point's exact
	    floating-point value is baked in as a literal (via ``repr``), not
	    passed as a runtime parameter -- acceptable since the point set is
	    fixed at construction time (e.g. the mesh's own pillar centers) and
	    never varies during a solve.

	Raises:
	    ValueError: If ``points`` is empty.
	"""
	if len(points) == 0:
		raise ValueError("'points' must be non-empty: at least one 2D point is required.")

	terms = [f"sqrt((x[0]-({x!r}))*(x[0]-({x!r})) + (x[1]-({y!r}))*(x[1]-({y!r})))" for x, y in points]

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
