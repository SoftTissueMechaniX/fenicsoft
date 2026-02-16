"""Cylinder-subtracted cube geometry and mesh generation.

This module provides the 3D primitives and GMSH logic to generate a mesh
for a box scaffold containing a cylindrical hole.

.. image:: /_static/resources/cubeminuscylinder_geometry.png
   :align: center
   :alt: Cylinder Substracted Cube Geometry
   :width: 600px

"""

from dataclasses import dataclass
from enum import auto, unique
from typing import ClassVar, Sequence, Tuple

import gmsh

from .mesh_geometries import BoundingBox, Everything, Geometry, Identifier, Marker, MeshGenerator, NumberOfEdges


@unique
class CubeMinusCylinderMarker(Marker):
	"""Represent boundary and domain markers for a cube with a cylindrical hole.

	Attributes:
	    LEFT: Face facing -x.
	    RIGHT: Face facing +x.
	    FRONT: Face facing -y.
	    BACK: Face facing +y.
	    BOTTOM: Face facing -z.
	    TOP: Face facing +z.
	    CYL_WALL: The internal curved surface created by the cylindrical cut.
	    DOMAIN: The remaining 3D volume of the cube.
	"""

	LEFT = auto()  # -x
	RIGHT = auto()  # +x
	FRONT = auto()  # -y
	BACK = auto()  # +y
	BOTTOM = auto()  # -z
	TOP = auto()  # +z
	CYL_WALL = auto()  # Internal hole
	DOMAIN = auto()


@dataclass(slots=True, frozen=True)
class CubeMinusCylinderGeometry(Geometry):
	"""Define the dimensions and identifiers for a cube minus a cylindrical volume.

	Args:
	    length (float): Dimension of the cube along the x-axis.
	    width (float): Dimension of the cube along the y-axis.
	    height (float): Dimension of the cube along the z-axis.
	    cyl_center (Tuple[float, float, float]): The starting (x, y, z) coordinates of the cylinder.
	    cyl_vector (Tuple[float, float, float]): The direction and length vector (dx, dy, dz) of the cylinder.
	    cyl_radius (float): The radius of the cylindrical hole.
	"""

	dimension: ClassVar[int] = 3
	length: float
	width: float
	height: float
	cyl_center: Tuple[float, float, float]
	cyl_vector: Tuple[float, float, float]
	cyl_radius: float

	@property
	def identifiers(self) -> Sequence[Tuple[Marker, int, Identifier]]:
		"""Return the mapping of markers to geometric bounding boxes and edge counts.

		Returns:
		    Sequence[Tuple[Marker, int, Identifier]]: List containing markers,
		        dimensions (2 for surfaces, 3 for volumes), and their Identifiers.
		"""
		return [
			(CubeMinusCylinderMarker.LEFT, 2, BoundingBox((0, 0, 0), (0, self.width, self.height))),
			(
				CubeMinusCylinderMarker.RIGHT,
				2,
				BoundingBox((self.length, 0, 0), (self.length, self.width, self.height)),
			),
			(CubeMinusCylinderMarker.FRONT, 2, BoundingBox((0, 0, 0), (self.length, 0, self.height))),
			(CubeMinusCylinderMarker.BACK, 2, BoundingBox((0, self.width, 0), (self.length, self.width, self.height))),
			(CubeMinusCylinderMarker.BOTTOM, 2, BoundingBox((0, 0, 0), (self.length, self.width, 0))),
			(CubeMinusCylinderMarker.TOP, 2, BoundingBox((0, 0, self.height), (self.length, self.width, self.height))),
			(CubeMinusCylinderMarker.CYL_WALL, 2, NumberOfEdges(2)),  # Unique to the cylinder cut
			(CubeMinusCylinderMarker.DOMAIN, 3, Everything()),
		]

	@property
	def ref_lengths(self) -> Tuple[float, float, float]:
		"""Return the reference lengths for relative tolerance calculations."""
		return (self.length, self.width, self.height)


class CubeMinusCylinderMeshGenerator(MeshGenerator):
	"""Generate a 3D mesh for a cube containing a cylindrical hole.

	This generator utilizes boolean operations to cut a cylinder from a
	rectangular prism, allowing for complex internal boundary markers.
	"""

	geometry: CubeMinusCylinderGeometry

	def initialize(self) -> None:
		"""Initialize the Gmsh model using OpenCASCADE boolean operations.

		Steps:
		    1. Create a 3D box primitive.
		    2. Create a 3D cylinder primitive using a start point and direction vector.
		    3. Subtract the cylinder from the box to create the final volume.
		"""
		geom = self.geometry
		# Create primitives
		box = gmsh.model.occ.addBox(0, 0, 0, geom.length, geom.width, geom.height)
		cyl = gmsh.model.occ.addCylinder(*geom.cyl_center, *geom.cyl_vector, geom.cyl_radius)

		# Boolean cut: Box - Cylinder
		gmsh.model.occ.cut([(3, box)], [(3, cyl)])
