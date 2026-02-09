from dataclasses import dataclass
from enum import auto, unique
from typing import ClassVar, Sequence, Tuple

import gmsh
import numpy

from .mesh_geometries import CenterOfMass, Everything, Geometry, Identifier, Marker, MeshGenerator, NumberOfEdges

# ----------------------------------- #
#           Configuration             #
# ----------------------------------- #


@unique
class CorneaMarker(Marker):
	"""
	Markers of the rectangle geometry
	"""

	BOTTOM = auto()  # Face facing -z (2D)
	TOP = auto()  # Face facing +z (2D)
	WALL = auto()  # Wall face (x, y) (2D)

	DOMAIN = auto()  # Whole object (3D)


@dataclass(slots=True, frozen=True)
class Bicone:
	"""
	Helper class that contains a bicone.

	Used to define the geometry of a cornea.

	Attributes:
		r_x (float): x-radius (:math:`mm`)
		r_y (float): y-radius (:math:`mm`)
		q_x (float): x-asphericity
		q_y (float): y-asphericity
	"""

	r_x: float
	r_y: float
	q_x: float
	q_y: float

	def __post_init__(self) -> None:
		if self.r_x <= 0 or self.r_y <= 0:
			raise ValueError(f"The radiuses of the bicone must be strictly positive ({self})")
		if self.q_x <= -1 or self.q_y <= -1:
			raise ValueError(f"The asphericities (q_x, q_y) must be strictly greater than -1 ({self})")

		return

	def get_z(self, x: float, y: float) -> float:
		"""
		Returns the biconic function evaluated at x, y.

		We recall that the biconic function is defined as:

		.. math::
			f(x, y, r_x, r_y, q_x, q_y) = \\frac{\\frac{x^2}{r_x} + \\frac{y^2}{r_y}}{1 + \\sqrt{1 - (1 + q_x) \\left(\\frac{x}{r_x}\\right)^2 - (1 + q_y) \\left(\\frac{y}{r_y}\\right)^2}}
		"""

		return ((x**2 / self.r_x) + (y**2 / self.r_y)) / (
			1 + numpy.sqrt(1 - (1 + self.q_x) * (x / self.r_x) ** 2 - (1 + self.q_y) * (y / self.r_y) ** 2)
		)

	def get_ellipse_radius(self) -> tuple[float, float]:
		"""
		The biconic function is defined over an ellipse.

		This method returns the radiuses of the said ellipse.
		"""

		return (self.r_x / numpy.sqrt(1 + self.q_x), self.r_y / numpy.sqrt(1 + self.q_y))


@dataclass(slots=True, frozen=True)
class CorneaGeometry(Geometry):
	"""
	Defines the dimensions and markers for a cornea.

	Attributes:
		dimension (int): The dimension of the object

		bicone_bot (Bicone): Bicone of the bottom face
		bicone_top (Bicone): Bicone of the top face

		a0 (float): x-radius of the bottom face (:math:`mm`)
		b0 (float): y-radius of the bottom face (:math:`mm`)
		a1 (float): x-radius of the top face (:math:`mm`)
		b1 (float): y-radius of the top face (:math:`mm`)

		spacing (float): Spacing between the two faces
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
		if self.a0 <= 0 or self.a1 <= 0 or self.b0 <= 0 or self.b1 <= 0:
			raise ValueError(f"The radiuses must be strictly positive ({self})")
		if self.spacing <= 0:
			raise ValueError(f"The spacing between the two faces must be strictly positive ({self})")

		return

	@property
	def identifiers(self) -> Sequence[Tuple[Marker, int, Identifier]]:
		return [
			# Surfaces
			(CorneaMarker.BOTTOM, 2, CenterOfMass(0.0, 0.0, 0.0)),
			(CorneaMarker.TOP, 2, CenterOfMass(0.0, 0.0, self.spacing)),
			(CorneaMarker.WALL, 2, NumberOfEdges(2)),
			# Domain
			(CorneaMarker.DOMAIN, 3, Everything()),
		]

	@property
	def ref_lengths(self) -> Tuple[float, float, float]:
		return (min(self.a0, self.a1), min(self.b0, self.b1), self.spacing)


class CorneaMeshGenerator(MeshGenerator):
	geometry: CorneaGeometry

	def initialize(self) -> None:
		"""
		Initialisation of a Elliptical frustum geometry.

		The cornea can be seen as an Elliptical frustum (a cylinder defined by two elliptical faces, with the two faces not
		being necessarily equal), defomed on both its surfaces by two biconic functions.
		"""

		def create_ellipse(r_x: float, r_y: float, z: float) -> int:
			"""
			Helper function to create an ellipse in gmsh.

			`gmsh.model.occ.addEllipse` assumes that r_1 >= r_2.
			However, that might not always be the case (depending on the cornea geometry).
			This function does such that this still work (by changing the angle/referencial plane)
			It also does not change the initial angle

			Returns the tag of the created ellipse.
			"""

			xAxis = [1, 0, 0]
			zAxis = [0, 0, 1]
			angle1 = 0
			angle2 = 2 * numpy.pi

			if r_x < r_y:
				r_x, r_y = r_y, r_x
				xAxis = [0, 1, 0]
				angle1 = numpy.pi * (-1 / 2)
				angle2 = numpy.pi * (3 / 2)

			return gmsh.model.occ.addEllipse(0, 0, z, r_x, r_y, angle1=angle1, angle2=angle2, zAxis=zAxis, xAxis=xAxis)

		gmsh.model.occ.addThruSections(
			[
				gmsh.model.occ.addWire([create_ellipse(self.geometry.a0, self.geometry.b0, 0.0)]),
				gmsh.model.occ.addWire([create_ellipse(self.geometry.a1, self.geometry.b1, self.geometry.spacing)]),
			],
			makeSolid=True,
		)

		return

	def deform(self) -> None:
		"""
		Deformation of the Elliptical frustum into a cornea.

		Each node is displaced along the z-axis, by linearly interpolating the displacements between the top and bottom surface.
		Also takes into account the change in shape of the two ellipses.
		"""

		node_tags, coords, _ = gmsh.model.mesh.getNodes(returnParametricCoord=False)

		a_bot, b_bot = self.geometry.bicone_bot.get_ellipse_radius()
		a_top, b_top = self.geometry.bicone_top.get_ellipse_radius()

		for i in range(len(node_tags)):
			tag = node_tags[i]
			x, y, z = coords[3 * i], coords[3 * i + 1], coords[3 * i + 2]

			height = z / self.geometry.spacing

			a_curr = a_bot + height * (a_top - a_bot)
			b_curr = b_bot + height * (b_top - b_bot)

			r = numpy.sqrt((x / a_curr) ** 2 + (y / b_curr) ** 2)
			theta = numpy.arctan2(y / b_curr, x / a_curr)

			x_bot = r * a_bot * numpy.cos(theta)
			y_bot = r * b_bot * numpy.sin(theta)

			x_top = r * a_top * numpy.cos(theta)
			y_top = r * b_top * numpy.sin(theta)

			z_bot = self.geometry.bicone_bot.get_z(x_bot, y_bot)
			z_top = self.geometry.bicone_top.get_z(x_top, y_top)

			d_z = (height * z_top) + ((1 - height) * z_bot)

			gmsh.model.mesh.setNode(tag, [x, y, z - d_z], [])

		return
