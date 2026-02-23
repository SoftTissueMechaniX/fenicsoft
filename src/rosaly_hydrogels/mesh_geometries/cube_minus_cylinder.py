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

from .mesh_geometries import BoundingBox, CenterOfMass, Geometry, Identifier, Marker, MeshGenerator, NumberOfEdges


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
	    SlEEVE_WALL: The intermediate curved surface created by the sleeve fragment.
	    DOMAIN: The remaining 3D volume of the cube.
	"""

	LEFT = auto()  # -x
	RIGHT = auto()  # +x
	FRONT = auto()  # -y
	BACK = auto()  # +y
	BOTTOM = auto()  # -z
	TOP = auto()  # +z
	CYL_WALL = auto()  # Internal hole
	SLEEVE_WALL = auto()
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
			(CubeMinusCylinderMarker.CYL_WALL, 2, NumberOfEdges(2)),
			# Sleeve interface - Using exact radius
			(
				CubeMinusCylinderMarker.SLEEVE_WALL,
				2,
				BoundingBox(
					(0, self.cyl_center[1] - self.sleeve_radius, self.cyl_center[2] - self.sleeve_radius),
					(self.length, self.cyl_center[1] + self.sleeve_radius, self.cyl_center[2] + self.sleeve_radius),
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
		box = gmsh.model.occ.addBox(0, 0, 0, geom.length, geom.width, geom.height)
		vessel = gmsh.model.occ.addCylinder(*geom.cyl_center, *geom.cyl_vector, geom.cyl_radius)
		sleeve_prim = gmsh.model.occ.addCylinder(*geom.cyl_center, *geom.cyl_vector, geom.sleeve_radius)

		# On fragmente : cela retourne les nouveaux volumes créés
		# out[0] contient les entités fusionnées/découpées
		_, _ = gmsh.model.occ.fragment([(3, box)], [(3, sleeve_prim)], removeObject=True, removeTool=True)
		gmsh.model.occ.synchronize()

		# On récupère tous les volumes présents (le manchon interne ET le reste du cube)
		all_volumes = gmsh.model.occ.getEntities(dim=3)

		# On coupe le vaisseau dans TOUS les volumes
		gmsh.model.occ.cut(all_volumes, [(3, vessel)])
		gmsh.model.occ.synchronize()
