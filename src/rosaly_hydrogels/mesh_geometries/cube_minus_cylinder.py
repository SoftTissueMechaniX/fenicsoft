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
import numpy

from .mesh_geometries import Everything, Geometry, Identifier, InBoundingBox, Marker, MeshGenerator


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
	    epsilon: Small tolerance for the bounding box "thickness"
	"""

	dimension: ClassVar[int] = 3
	length: float
	width: float
	height: float
	cyl_center: Tuple[float, float, float]
	cyl_vector: Tuple[float, float, float]
	cyl_radius: float
	sleeve_radius: float
	epsilon: float = 1e-4

	@property
	def identifiers(self) -> Sequence[Tuple[Marker, int, Identifier]]:
		"""Return the mapping of markers to geometric bounding boxes and edge counts.

		Returns:
		    Sequence[Tuple[Marker, int, Identifier]]: List containing markers,
		        dimensions (2 for surfaces, 3 for volumes), and their Identifiers.
		"""
		eps = self.epsilon  # Small tolerance for the bounding box "thickness"
		length, width, height = self.length, self.width, self.height

		ids: list[Tuple[Marker, int, Identifier]] = [
			# Exterior Faces: Define a thin box for each boundary plane
			(CubeMinusCylinderMarker.LEFT, 2, InBoundingBox(-eps, -eps, -eps, eps, width + eps, height + eps)),
			(
				CubeMinusCylinderMarker.RIGHT,
				2,
				InBoundingBox(length - eps, -eps, -eps, length + eps, width + eps, height + eps),
			),
			(CubeMinusCylinderMarker.FRONT, 2, InBoundingBox(-eps, -eps, -eps, length + eps, eps, height + eps)),
			(
				CubeMinusCylinderMarker.BACK,
				2,
				InBoundingBox(-eps, width - eps, -eps, length + eps, width + eps, height + eps),
			),
			(CubeMinusCylinderMarker.BOTTOM, 2, InBoundingBox(-eps, -eps, -eps, length + eps, width + eps, eps)),
			(
				CubeMinusCylinderMarker.TOP,
				2,
				InBoundingBox(-eps, -eps, height - eps, length + eps, width + eps, height + eps),
			),
		]

		# Internal Cylinder Wall:
		p0 = numpy.array(self.cyl_center)
		v = numpy.array(self.cyl_vector)
		p1 = p0 + v

		# Create a bounding box slightly larger than the inner cylinder
		# but strictly smaller than the sleeve radius.
		# We use the min/max of the start and end points to handle any orientation.
		pad = self.cyl_radius + (self.sleeve_radius - self.cyl_radius) / 2

		inner_cyl_bbox = InBoundingBox(
			min(p0[0], p1[0]) - pad,
			min(p0[1], p1[1]) - pad,
			min(p0[2], p1[2]) - pad,
			max(p0[0], p1[0]) + pad,
			max(p0[1], p1[1]) + pad,
			max(p0[2], p1[2]) + pad,
		)

		ids.append((CubeMinusCylinderMarker.CYL_WALL, 2, inner_cyl_bbox))
		# Domain: Tag all volumes (the box and the sleeve)
		ids.append((CubeMinusCylinderMarker.DOMAIN, 3, Everything()))

		return ids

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
	fraction_offset: float = 0.2

	def initialize(self) -> None:
		"""Create the geometry by intersecting over-extended cylinders with the box.

		This ensures the vessel and sleeve are perfectly clipped to the cube's
		dimensions before subtraction, creating clean apertures on the boundaries.
		"""
		geom = self.geometry

		# 1. Define vectors for over-extension to ensure clean pierces
		p0 = numpy.array(geom.cyl_center)
		v = numpy.array(geom.cyl_vector)
		p_receded = p0 - (v * self.fraction_offset)  # Recede start point to ensure it starts outside the box
		v_ext = v * (1.0 + self.fraction_offset)  # Extend length to ensure it ends outside the box

		# 2. Create the main box
		box = gmsh.model.occ.addBox(0, 0, 0, geom.length, geom.width, geom.height)

		# 3. Create temporary cylinders (over-extended)
		# addCylinder expects: x, y, z, dx, dy, dz, r
		temp_s = gmsh.model.occ.addCylinder(
			p_receded[0], p_receded[1], p_receded[2], v_ext[0], v_ext[1], v_ext[2], geom.sleeve_radius
		)
		temp_v = gmsh.model.occ.addCylinder(
			p_receded[0], p_receded[1], p_receded[2], v_ext[0], v_ext[1], v_ext[2], geom.cyl_radius
		)

		# 4. Intersect cylinders with a copy of the box to keep only the internal parts
		# Setting removeObject=False keeps the original 'box' for further subtraction
		s_vol, _ = gmsh.model.occ.intersect([(3, box)], [(3, temp_s)], removeObject=False)
		v_vol, _ = gmsh.model.occ.intersect([(3, box)], [(3, temp_v)], removeObject=False)

		# 5. Subtract the clipped vessel from the box and clipped sleeve
		# Use the tags returned by intersect: s_vol is a list of (dim, tag)
		remaining, _ = gmsh.model.occ.cut([(3, box), s_vol[0]], [v_vol[0]], removeTool=True)

		# 6. Fragment to ensure a conformal mesh between the zones
		gmsh.model.occ.fragment([remaining[0]], [remaining[1]], removeObject=True, removeTool=True)
