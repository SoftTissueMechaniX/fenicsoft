"""Cylinder-subtracted cube geometry and mesh generation.

This module provides the 3D primitives and GMSH logic to generate a mesh
for a box scaffold containing a cylindrical hole. Add a protection sleeve to help
local refinement.

.. image:: /_static/resources/cubeminuscylinder_geometry.png
   :align: center
   :alt: Cylinder Substracted Cube Geometry
   :width: 600px

"""

from dataclasses import dataclass
from enum import auto, unique
from typing import ClassVar, Sequence, Tuple

import gmsh

from .mesh_geometries import BoundingBox, CenterOfMass, Geometry, Identifier, Marker, MeshGenerator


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
	    sleeve_radius (float): The radius of the cylindrical shell for local refinement.
	"""

	dimension: ClassVar[int] = 3
	length: float
	width: float
	height: float
	cyl_center: Tuple[float, float, float]
	cyl_vector: Tuple[float, float, float]
	cyl_radius: float
	sleeve_radius: float

	@property
	def identifiers(self) -> Sequence[Tuple[Marker, int, Identifier]]:
		"""Return the mapping of markers to geometric bounding boxes and edge counts.

		Returns:
		    Sequence[Tuple[Marker, int, Identifier]]: List containing markers,
		        dimensions (2 for surfaces, 3 for volumes), and their Identifiers.
		"""
		# Utiliser une petite marge pour les plans
		y_c, z_c = self.cyl_center[1], self.cyl_center[2]
		r_in = self.cyl_radius
		r_out = self.sleeve_radius
		eps = (r_out - r_in) * 0.2
		mid_y, mid_z = self.width / 2, self.height / 2
		return [
			# Faces 2D - Using exact coordinates
			(CubeMinusCylinderMarker.LEFT, 2, CenterOfMass(0.0, y_c, z_c)),
			(CubeMinusCylinderMarker.LEFT, 2, CenterOfMass(0.0, mid_y, mid_z)),
			(CubeMinusCylinderMarker.RIGHT, 2, CenterOfMass(self.length, y_c, z_c)),
			(CubeMinusCylinderMarker.RIGHT, 2, CenterOfMass(self.length, mid_y, mid_z)),
			(CubeMinusCylinderMarker.FRONT, 2, CenterOfMass(self.length / 2, 0.0, self.height / 2)),
			(CubeMinusCylinderMarker.BACK, 2, CenterOfMass(self.length / 2, self.width, self.height / 2)),
			(CubeMinusCylinderMarker.BOTTOM, 2, CenterOfMass(self.length / 2, mid_y, 0.0)),
			(CubeMinusCylinderMarker.TOP, 2, CenterOfMass(self.length / 2, mid_y, self.height)),
			(
				CubeMinusCylinderMarker.CYL_WALL,
				2,
				BoundingBox(
					(0, y_c - r_in - eps / 2, z_c - r_in - eps / 2),
					(self.length, y_c + r_in + eps / 2, z_c + r_in + eps / 2),
				),
			),
			# Domain 3D
			(CubeMinusCylinderMarker.DOMAIN, 3, CenterOfMass(self.length / 2, y_c, z_c)),
			(CubeMinusCylinderMarker.DOMAIN, 3, CenterOfMass(self.length / 2, mid_y, mid_z)),
		]

	@property
	def ref_lengths(self) -> Tuple[float, float, float]:
		"""Return the reference lengths for relative tolerance calculations."""
		return (self.length, self.width, self.height)


class CubeMinusCylinderMeshGenerator(MeshGenerator):
	"""Generate a 3D mesh for a cube containing a cylindrical hole.

	This generator utilizes boolean operations to cut a cylinder from a
	rectangular prism, allowing for complex internal boundary markers.
	Use fragment to enforce a geometric refinement zone.
	"""

	geometry: CubeMinusCylinderGeometry

	def initialize(self) -> None:
		"""Create the geometry."""
		geom = self.geometry
		# 1. Create Primitives
		box = gmsh.model.occ.addBox(0, 0, 0, geom.length, geom.width, geom.height)
		sleeve = gmsh.model.occ.addCylinder(*geom.cyl_center, *geom.cyl_vector, geom.sleeve_radius)
		vessel = gmsh.model.occ.addCylinder(*geom.cyl_center, *geom.cyl_vector, geom.cyl_radius)

		# 2. Subtract the inner hole from both the sleeve and the box first
		# This ensures the internal boundary (CYL_WALL) is clearly defined
		remaining, _ = gmsh.model.occ.cut([(3, box), (3, sleeve)], [(3, vessel)], removeTool=True)

		# 3. Fragment the result to create the "Sleeve" zone inside the "Box" zone
		# 'remaining' now contains the box-with-hole and sleeve-with-hole
		gmsh.model.occ.fragment([remaining[0]], [remaining[1]], removeObject=True, removeTool=True)
