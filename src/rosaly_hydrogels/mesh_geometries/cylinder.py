"""Cylinder geometry and mesh generation for ROSALY.

This module defines the 3D cylinder primitives, boundary markers, and the
corresponding GMSH mesh generation logic using the OpenCASCADE kernel.

.. image:: /_static/resources/cylinder_geometry.png
   :align: center
   :alt: Cylinder Geometry
   :width: 600px

Author:
    Gaspard Deremble (LMS, Polytechnique)
"""

from dataclasses import dataclass
from enum import auto, unique
from typing import ClassVar, Sequence, Tuple

import gmsh

from .mesh_geometries import CenterOfMass, Everything, Geometry, Identifier, Marker, MeshGenerator, NumberOfEdges

# ----------------------------------- #
#           Configuration             #
# ----------------------------------- #


@unique
class CylinderMarker(Marker):
	"""Represent boundary and domain markers for a cylinder geometry.

	Attributes:
	    BOTTOM: Face facing -z (2D surface).
	    TOP: Face facing +z (2D surface).
	    WALL: The curved lateral surface (2D surface).
	    DOMAIN: The entire 3D volume.

	"""

	BOTTOM = auto()  # Face facing -z (2D)
	TOP = auto()  # Face facing +z (2D)
	WALL = auto()  # Wall face (x, y) (2D)

	DOMAIN = auto()  # Whole object (3D)


@dataclass(slots=True, frozen=True)
class CylinderGeometry(Geometry):
	"""Define the dimensions and markers for a cylinder.

	Args:
	    radius (float): Radius of the cylinder in the xy-plane.
	    height (float): Height of the cylinder along the z-axis.

	"""

	dimension: ClassVar[int] = 3

	radius: float  # Radius of the cylinder (normal to z)
	height: float  # Height of the cylinder (in the +z direction)

	@property
	def identifiers(self) -> Sequence[Tuple[Marker, int, Identifier]]:
		"""Return the mapping of markers to geometric identifiers.

		Returns:
		    Sequence[Tuple[Marker, int, Identifier]]: List of tuples containing
		        the marker, the topological dimension, and the Identifier.

		"""
		return [
			# Surfaces
			(CylinderMarker.BOTTOM, 2, CenterOfMass(0.0, 0.0, 0.0)),
			(CylinderMarker.TOP, 2, CenterOfMass(0.0, 0.0, self.height)),
			(CylinderMarker.WALL, 2, NumberOfEdges(2)),
			# Domain
			(CylinderMarker.DOMAIN, 3, Everything()),
		]

	@property
	def ref_lengths(self) -> Tuple[float, float, float]:
		"""Return the reference lengths for the geometry.

		Returns:
		    Tuple[float, float, float]: (radius, radius, height).

		"""
		return (self.radius, self.radius, self.height)


class CylinderMeshGenerator(MeshGenerator):
	"""Generate a mesh for a cylinder geometry.

	Attributes:
	    geometry (CylinderGeometry): The cylinder dimensions used for generation.

	"""

	geometry: CylinderGeometry

	def initialize(self) -> None:
		"""Initialize the GMSH model with the cylinder geometry.

		This uses the OpenCASCADE (OCC) kernel to add a cylinder primitive
		aligned with the z-axis, starting at the origin.
		"""
		gmsh.model.occ.addCylinder(0.0, 0.0, 0.0, 0.0, 0.0, self.geometry.height, self.geometry.radius)
