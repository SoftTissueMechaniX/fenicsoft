r"""Cornea: elliptical frustum meshed flat, then deformed so its faces follow two biconic surfaces.

The frustum (ellipse :math:`(a_0, b_0)` at :math:`z = 0`, ellipse :math:`(a_1, b_1)` at :math:`z = s`) is lofted
and meshed; each node is then shifted along z by the linear interpolation in :math:`z/s` of the bottom and top
bicone heights. Nodal ``normals`` (interpolated bicone normals) are written with the mesh.

.. image:: /_static/resources/cornea_geometry.png
   :align: center
   :alt: Cornea Geometry
   :width: 600px
"""

from dataclasses import dataclass
from enum import auto, unique
from typing import ClassVar, Dict, Sequence, Tuple

import gmsh
import numpy

from .mesh_geometries import (
	CenterOfMass,
	Everything,
	FieldFunction,
	Geometry,
	Marker,
	MeshGenerator,
	NumberOfEdges,
	Tagger,
)


@unique
class CorneaMarker(Marker):
	r"""Cornea markers (tagged on the undeformed frustum).

	Attributes:
	    BOTTOM: Bottom face (center of mass at the origin).
	    TOP: Top face (center of mass at :math:`(0, 0, s)`).
	    WALL: Lateral face (the surface with 2 boundary edges).
	    DOMAIN: Whole volume (3D).
	"""

	BOTTOM = auto()  # Face facing -z (2D)
	TOP = auto()  # Face facing +z (2D)
	WALL = auto()  # Wall face (x, y) (2D)

	DOMAIN = auto()  # Whole object (3D)


@dataclass(slots=True, frozen=True)
class Bicone:
	r"""Biconic surface :math:`z = f(x, y)`.

	.. math::
		f(x, y) = \frac{x^2/r_x + y^2/r_y}{1 + \sqrt{1 - (1 + q_x)(x/r_x)^2 - (1 + q_y)(y/r_y)^2}}

	Args:
	    r_x: Radius of curvature in x (> 0).
	    r_y: Radius of curvature in y (> 0).
	    q_x: Asphericity in x, in :math:`(-1, 0]` (:math:`q \le -1` gives no finite ellipse where the square root
	        vanishes, see :meth:`get_ellipse_radius`).
	    q_y: Asphericity in y, in :math:`(-1, 0]`.
	"""

	r_x: float
	r_y: float
	q_x: float
	q_y: float

	def __post_init__(self) -> None:
		r"""Check the parameters.

		Raises:
		    ValueError: If a radius is <= 0 or an asphericity is > 0 or <= -1.
		"""
		if self.r_x <= 0 or self.r_y <= 0:
			raise ValueError(f"The radiuses of the bicone must be strictly positive ({self})")
		if self.q_x > 0 or self.q_y > 0:
			raise ValueError(f"The asphericities (q_x, q_y) must be negative or zero ({self})")
		if self.q_x <= -1 or self.q_y <= -1:
			raise ValueError(f"The asphericities (q_x, q_y) must be strictly greater than -1 ({self})")

		return

	def get_ellipse_radius(self) -> tuple[float, float]:
		r"""Return the semi-axes of the ellipse where the square root vanishes.

		.. math::
			\left(\frac{r_x}{\sqrt{1 + q_x}}, \frac{r_y}{\sqrt{1 + q_y}}\right)
		"""
		return (self.r_x / numpy.sqrt(1 + self.q_x), self.r_y / numpy.sqrt(1 + self.q_y))

	def get_z(self, x: float, y: float) -> float:
		r"""Return :math:`f(x, y)` (class docstring).

		Args:
		    x: X coordinate.
		    y: Y coordinate.

		Returns:
		    Height z.
		"""
		return ((x**2 / self.r_x) + (y**2 / self.r_y)) / (
			1 + numpy.sqrt(1 - (1 + self.q_x) * (x / self.r_x) ** 2 - (1 + self.q_y) * (y / self.r_y) ** 2)
		)

	def get_surface_normal(self, x: float, y: float) -> Tuple[float, float, float]:
		r"""Return the unit vector :math:`(\partial_x f, \partial_y f, 1)/\lVert\cdot\rVert` at (x, y).

		With :math:`n_x = \partial_x f` and :math:`n_y = \partial_y f` (closed forms below), this is the upward (+z)
		unit normal of the deformed face :math:`z = -f(x, y)` (the mesh nodes are shifted by :math:`-f`, see
		:meth:`CorneaGeometry.get_displaced_coordinates`).

		.. math::
			n_x = r_y x \left(2 r_x^2 r_y^2 + 2 r_x r_y U + (1 + q_x) r_x r_y y^2 - (1 + q_x) r_y^2 x^2
			- 2 (1 + q_y) r_x^2 y^2\right) / V

			n_y = r_x y \left(2 r_x^2 r_y^2 + 2 r_y r_x U + (1 + q_y) r_y r_x x^2 - (1 + q_y) r_x^2 y^2
			- 2 (1 + q_x) r_y^2 x^2\right) / V

			U = \sqrt{r_x^2 r_y^2 - (1 + q_x) r_y^2 x^2 - (1 + q_y) r_x^2 y^2}, \qquad V = (r_x r_y + U)^2 U

		Args:
		    x: X coordinate.
		    y: Y coordinate.

		Returns:
		    Unit vector (n_x, n_y, n_z).
		"""
		u = numpy.sqrt(
			self.r_x**2 * self.r_y**2 - (1 + self.q_x) * self.r_y**2 * x**2 - (1 + self.q_y) * self.r_x**2 * y**2
		)

		v = (self.r_x * self.r_y + u) ** 2 * u

		n_x = (
			self.r_y
			* x
			* (
				2 * self.r_x**2 * self.r_y**2
				+ 2 * self.r_x * self.r_y * u
				+ (1 + self.q_x) * self.r_x * self.r_y * y**2
				- (1 + self.q_x) * self.r_y**2 * x**2
				- 2 * (1 + self.q_y) * self.r_x**2 * y**2
			)
			/ v
		)

		n_y = (
			self.r_x
			* y
			* (
				2 * self.r_x**2 * self.r_y**2
				+ 2 * self.r_y * self.r_x * u
				+ (1 + self.q_y) * self.r_y * self.r_x * x**2
				- (1 + self.q_y) * self.r_x**2 * y**2
				- 2 * (1 + self.q_x) * self.r_y**2 * x**2
			)
			/ v
		)

		n_z = 1

		norm = numpy.sqrt(n_x**2 + n_y**2 + n_z**2)

		return n_x / norm, n_y / norm, n_z / norm


@dataclass(slots=True, frozen=True)
class CorneaGeometry(Geometry):
	r"""Cornea dimensions: frustum ellipses, spacing and the two bicones (module docstring).

	Args:
	    bicone_bot: Bicone of the bottom face.
	    bicone_top: Bicone of the top face.
	    a0: x semi-axis of the bottom ellipse.
	    b0: y semi-axis of the bottom ellipse.
	    a1: x semi-axis of the top ellipse.
	    b1: y semi-axis of the top ellipse.
	    spacing: :math:`s`, frustum height.
	"""

	dimension: ClassVar[int] = 3

	bicone_bot: Bicone
	bicone_top: Bicone

	a0: float
	b0: float
	a1: float
	b1: float

	spacing: float

	def __post_init__(self) -> None:
		r"""Check dimensions.

		Raises:
		    ValueError: If a semi-axis or ``spacing`` is <= 0.
		"""
		if self.a0 <= 0 or self.a1 <= 0 or self.b0 <= 0 or self.b1 <= 0:
			raise ValueError(f"The radiuses must be strictly positive ({self})")
		if self.spacing <= 0:
			raise ValueError(f"The spacing between the two faces must be strictly positive ({self})")

		return

	@property
	def identifiers(self) -> Sequence[Tagger]:
		r"""Return the taggers (center of mass for the faces, edge count for the wall)."""
		return [
			# Surfaces
			Tagger(CorneaMarker.BOTTOM, 2, CenterOfMass(0.0, 0.0, 0.0)),
			Tagger(CorneaMarker.TOP, 2, CenterOfMass(0.0, 0.0, self.spacing)),
			Tagger(CorneaMarker.WALL, 2, NumberOfEdges(2)),
			# Domain
			Tagger(CorneaMarker.DOMAIN, 3, Everything()),
		]

	@property
	def ref_lengths(self) -> Tuple[float, float, float]:
		r"""Return ``(min(a0, a1), min(b0, b1), spacing)``."""
		return (min(self.a0, self.a1), min(self.b0, self.b1), self.spacing)

	@property
	def fields(self) -> Dict[str, FieldFunction]:
		r"""Return ``{"normals": get_normal}``."""
		return {"normals": self.get_normal}

	def get_bot_top_coordinates(self, x: float, y: float, z: float) -> Tuple[float, float, float, float]:
		r"""Map (x, y) at height z onto the bottom and top bicone ellipses.

		With :math:`h = z/s` and the bicone ellipse semi-axes :math:`(a, b)` interpolated linearly in :math:`h`,
		the point keeps its elliptic coordinates :math:`(r, \theta)` (:math:`x = r a \cos\theta`,
		:math:`y = r b \sin\theta`) on both ellipses.

		Returns:
		    ``(x_bot, y_bot, x_top, y_top)``.
		"""
		a_bot, b_bot = self.bicone_bot.get_ellipse_radius()
		a_top, b_top = self.bicone_top.get_ellipse_radius()

		height = z / self.spacing

		a_curr = a_bot + height * (a_top - a_bot)
		b_curr = b_bot + height * (b_top - b_bot)

		r = numpy.sqrt((x / a_curr) ** 2 + (y / b_curr) ** 2)
		theta = numpy.arctan2(y / b_curr, x / a_curr)

		x_bot = r * a_bot * numpy.cos(theta)
		y_bot = r * b_bot * numpy.sin(theta)

		x_top = r * a_top * numpy.cos(theta)
		y_top = r * b_top * numpy.sin(theta)

		return x_bot, y_bot, x_top, y_top

	def get_displaced_coordinates(self, x: float, y: float, z: float) -> Tuple[float, float, float]:
		r"""Return :math:`(x, y, z - [h f_{top} + (1 - h) f_{bot}])`, :math:`h = z/s`, from undeformed coordinates."""
		x_bot, y_bot, x_top, y_top = self.get_bot_top_coordinates(x, y, z)

		height = z / self.spacing

		z_bot = self.bicone_bot.get_z(x_bot, y_bot)
		z_top = self.bicone_top.get_z(x_top, y_top)

		d_z = (height * z_top) + ((1 - height) * z_bot)

		return x, y, z - d_z

	def get_normal(self, x: float, y: float, z: float) -> Tuple[float, float, float]:
		r"""Return the unit interpolation :math:`h\,\mathbf{n}_{top} + (1-h)\,\mathbf{n}_{bot}` at undeformed (x, y, z).

		Returns (0, 0, 0) if the interpolated vector vanishes.
		"""
		x_bot, y_bot, x_top, y_top = self.get_bot_top_coordinates(x, y, z)

		n_bot = numpy.array(self.bicone_bot.get_surface_normal(x_bot, y_bot))
		n_top = numpy.array(self.bicone_top.get_surface_normal(x_top, y_top))

		height = z / self.spacing

		normal = (height * n_top) + ((1 - height) * n_bot)
		norm = numpy.sqrt(normal[0] ** 2 + normal[1] ** 2 + normal[2] ** 2)

		return (0, 0, 0) if norm == 0 else tuple(normal / norm)


class CorneaMeshGenerator(MeshGenerator):
	r"""Mesh a :class:`CorneaGeometry`: loft the frustum, then deform it (module docstring)."""

	geometry: CorneaGeometry

	def initialize(self) -> None:
		r"""Loft (OCC ThruSections) the ellipses at :math:`z = 0` and :math:`z = s` into a solid."""

		def create_ellipse(r_x: float, r_y: float, z: float) -> int:
			r"""Add an ellipse centered on the z axis; swaps the axes when ``r_x < r_y`` (Gmsh needs major >= minor).

			Args:
			    r_x: Semi-axis in x.
			    r_y: Semi-axis in y.
			    z: Height of the ellipse plane.

			Returns:
			    Gmsh tag of the ellipse.
			"""
			x_axis = [1, 0, 0]
			z_axis = [0, 0, 1]
			angle1 = 0
			angle2 = 2 * numpy.pi

			if r_x < r_y:
				r_x, r_y = r_y, r_x
				x_axis = [0, 1, 0]
				angle1 = numpy.pi * (-1 / 2)
				angle2 = numpy.pi * (3 / 2)

			return gmsh.model.occ.addEllipse(
				0, 0, z, r_x, r_y, angle1=angle1, angle2=angle2, zAxis=z_axis, xAxis=x_axis
			)

		gmsh.model.occ.addThruSections(
			[
				gmsh.model.occ.addWire([create_ellipse(self.geometry.a0, self.geometry.b0, 0.0)]),
				gmsh.model.occ.addWire([create_ellipse(self.geometry.a1, self.geometry.b1, self.geometry.spacing)]),
			],
			makeSolid=True,
		)

		return

	def deform(self) -> None:
		r"""Move every node to :meth:`CorneaGeometry.get_displaced_coordinates`."""
		node_tags, coords, _ = gmsh.model.mesh.getNodes(returnParametricCoord=False)

		for i in range(len(node_tags)):
			tag = node_tags[i]

			gmsh.model.mesh.setNode(
				tag,
				self.geometry.get_displaced_coordinates(coords[3 * i], coords[3 * i + 1], coords[3 * i + 2]),
				[],
			)

		return
