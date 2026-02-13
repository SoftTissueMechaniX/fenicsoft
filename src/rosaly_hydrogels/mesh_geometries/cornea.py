"""Cornea geometry and mesh generation for ANR ROSALY.

This module defines biconic surface primitives, cornea-specific geometric
parameters, and the mesh generation logic required to model elliptical
frustums with biconic surface deformations.

.. image:: /_static/resources/cornea_geometry.png
   :align: center
   :alt: Cornea Geometry
   :width: 600px

Author:
    Gaspard Deremble (LMS, Polytechnique)
"""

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
	"""Represent boundary and domain markers for cornea geometry.

	Attributes:
	    BOTTOM: Face facing -z (2D surface).
	    TOP: Face facing +z (2D surface).
	    WALL: The lateral wall face (2D surface).
	    DOMAIN: The entire 3D volume.

	"""

	BOTTOM = auto()  # Face facing -z (2D)
	TOP = auto()  # Face facing +z (2D)
	WALL = auto()  # Wall face (x, y) (2D)

	DOMAIN = auto()  # Whole object (3D)


@dataclass(slots=True, frozen=True)
class Bicone:
	"""Provide helper methods for biconic surface calculations.

	Used to define the mathematical curvature of cornea surfaces.

	Args:
	    r_x (float): Radius in the x-direction.
	    r_y (float): Radius in the y-direction.
	    q_x (float): Asphericity constant in the x-direction.
	    q_y (float): Asphericity constant in the y-direction.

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
		"""Validate bicone parameters upon initialization."""
		if self.r_x <= 0 or self.r_y <= 0:
			raise ValueError(f"The radiuses of the bicone must be strictly positive ({self})")
		if self.q_x <= -1 or self.q_y <= -1:
			raise ValueError(f"The asphericities (q_x, q_y) must be strictly greater than -1 ({self})")

		return

	def get_z(self, x: float, y: float) -> float:
		r"""Calculate the biconic function value at (x, y).

		The biconic function is defined as:

		.. math::
		    f(x, y, r_x, r_y, q_x, q_y) = \frac{\frac{x^2}{r_x} + \frac{y^2}{r_y}}{1 + \sqrt{1 - (1 + q_x)
		    \left(\frac{x}{r_x}\right)^2 - (1 + q_y) \left(\frac{y}{r_y}\right)^2}}

		Args:
		    x (float): X-coordinate.
		    y (float): Y-coordinate.

		Returns:
		    float: The calculated height (z-value).

		"""
		return ((x**2 / self.r_x) + (y**2 / self.r_y)) / (
			1 + numpy.sqrt(1 - (1 + self.q_x) * (x / self.r_x) ** 2 - (1 + self.q_y) * (y / self.r_y) ** 2)
		)

	def get_ellipse_radius(self) -> tuple[float, float]:
		"""Calculate the radii of the ellipse over which the bicone is defined.

		Returns:
		    Tuple[float, float]: (radius_x, radius_y).

		"""
		return (self.r_x / numpy.sqrt(1 + self.q_x), self.r_y / numpy.sqrt(1 + self.q_y))


@dataclass(slots=True, frozen=True)
class CorneaGeometry(Geometry):
	"""Define the dimensions and markers for a cornea.

	A cornea is represented as an elliptical frustum defined by two biconic surfaces.

	Args:
	    bicone_bot (Bicone): Bicone definition for the bottom face.
	    bicone_top (Bicone): Bicone definition for the top face.
	    a0 (float): x-radius of the bottom face boundary.
	    b0 (float): y-radius of the bottom face boundary.
	    a1 (float): x-radius of the top face boundary.
	    b1 (float): y-radius of the top face boundary.
	    spacing (float): Vertical distance between the two faces.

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
		"""Validate cornea dimensions upon initialization."""
		if self.a0 <= 0 or self.a1 <= 0 or self.b0 <= 0 or self.b1 <= 0:
			raise ValueError(f"The radiuses must be strictly positive ({self})")
		if self.spacing <= 0:
			raise ValueError(f"The spacing between the two faces must be strictly positive ({self})")

		return

	@property
	def identifiers(self) -> Sequence[Tuple[Marker, int, Identifier]]:
		"""Return the mapping of markers to geometric identifiers.

		Returns:
		    Sequence[Tuple[Marker, int, Identifier]]: Marker mapping for
		        BOTTOM, TOP, WALL, and DOMAIN.

		"""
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
		"""Return the reference lengths for mesh scaling.

		Returns:
		    Tuple[float, float, float]: Minimum (x_radius, y_radius, spacing).

		"""
		return (min(self.a0, self.a1), min(self.b0, self.b1), self.spacing)


class CorneaMeshGenerator(MeshGenerator):
	"""Generate a mesh for an elliptical frustum deformed into a cornea.

	Attributes:
	    geometry (CorneaGeometry): The cornea definition used for generation.

	"""

	geometry: CorneaGeometry

	def initialize(self) -> None:
		"""Initialize the elliptical frustum geometry using GMSH/OCC.

		The geometry is created by lofting (ThruSections) between two
		elliptical wires defined at z=0 and z=spacing.
		"""

		def create_ellipse(r_x: float, r_y: float, z: float) -> int:
			"""Create an ellipse in GMSH handling r_x < r_y cases.

			Args:
			    r_x (float): Radius in x.
			    r_y (float): Radius in y.
			    z (float): Z-coordinate of the ellipse plane.

			Returns:
			    int: The GMSH tag of the created ellipse.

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
		"""Deform the elliptical frustum into a cornea shape.

		Displace each node along the z-axis by linearly interpolating
		the displacements between the top and bottom biconic surfaces.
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
