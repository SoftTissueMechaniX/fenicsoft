"""Rectangle geometry and mesh generation for ROSALY.

This module defines the 2D rectangle primitives, boundary markers, and the
corresponding GMSH mesh generation logic using the OpenCASCADE kernel.

.. image:: /_static/resources/rectangle_geometry.png
   :align: center
   :alt: Rectangle Geometry
   :width: 600px

Author:
    Thomas Lavigne & Gaspard Deremble (LMS, Polytechnique)
Date:
    18-12-2025
"""
# ----------------------------------- #
#             Libraries               #
# ----------------------------------- #

from dataclasses import dataclass
from enum import auto, unique
from typing import ClassVar, Sequence, Tuple

import gmsh

from .mesh_geometries import BoundingBox, Geometry, Identifier, Marker, MeshGenerator

# ----------------------------------- #
#           Configuration             #
# ----------------------------------- #


@unique
class RectangleMarker(Marker):
	"""Represent boundary and domain markers for a rectangle geometry.

	Attributes:
	    LEFT: Edge facing -x (1D).
	    RIGHT: Edge facing +x (1D).
	    FRONT: Edge facing -y (1D).
	    BACK: Edge facing +y (1D).
	    DOMAIN: The entire 2D surface area (2D).

	"""

	LEFT = auto()  # Face facing -x (1D)
	RIGHT = auto()  # Face facing +x (1D)
	FRONT = auto()  # Face facing -y (1D)
	BACK = auto()  # Face facing +y (1D)

	DOMAIN = auto()  # Whole object (3D)


@dataclass(slots=True, frozen=True)
class RectangleGeometry(Geometry):
	"""Define the dimensions and markers for a 2D rectangle.

	Args:
	    length (float): Dimension along the x-axis.
	    width (float): Dimension along the y-axis.

	"""

	dimension: ClassVar[int] = 2

	length: float  # Length in the +x direction
	width: float  # Length in the +y direction

	@property
	def identifiers(self) -> Sequence[Tuple[Marker, int, Identifier]]:
		"""Return the mapping of markers to geometric bounding boxes.

		Returns:
		    Sequence[Tuple[Marker, int, Identifier]]: List containing the marker,
		        the topological dimension (1 for edges, 2 for surface), and the
		        BoundingBox.

		"""
		return [
			# Surfaces
			(RectangleMarker.LEFT, 1, BoundingBox((0.0, 0.0, 0.0), (0.0, self.width, 0.0))),
			(RectangleMarker.RIGHT, 1, BoundingBox((self.length, 0.0, 0.0), (self.length, self.width, 0.0))),
			(RectangleMarker.FRONT, 1, BoundingBox((0.0, 0.0, 0.0), (self.length, 0.0, 0.0))),
			(RectangleMarker.BACK, 1, BoundingBox((0.0, self.width, 0.0), (self.length, self.width, 0.0))),
			# Domain
			(RectangleMarker.DOMAIN, 2, BoundingBox((0.0, 0.0, 0.0), (self.length, self.width, 0.0))),
		]

	@property
	def ref_lengths(self) -> Tuple[float, float, float]:
		"""Return the reference lengths for the geometry.

		Returns:
		    Tuple[float, float, float]: (length, width, characteristic_thickness).

		"""
		return (self.length, self.width, min(self.length, self.width))


class RectangleMeshGenerator(MeshGenerator):
	"""Generate a mesh for a rectangle geometry.

	Attributes:
	    geometry (RectangleGeometry): The rectangle dimensions used for generation.

	"""

	geometry: RectangleGeometry

	def initialize(self) -> None:
		"""Initialize the GMSH model with the rectangle geometry.

		This uses the OpenCASCADE (OCC) kernel to add a rectangular surface
		on the xy-plane starting at the origin.
		"""
		gmsh.model.occ.addRectangle(0.0, 0.0, 0.0, self.geometry.length, self.geometry.width)
