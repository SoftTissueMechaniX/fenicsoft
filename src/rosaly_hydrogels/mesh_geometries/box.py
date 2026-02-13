"""Module defining the 3D box primitives, boundary markers, and the corresponding GMSH mesh generation logic.

.. image:: /_static/resources/box_geometry.png
   :align: center
   :alt: Box Geometry
   :width: 600px

Author:
    Gaspard Deremble (LMS, Polytechnique)
"""

from dataclasses import dataclass
from enum import auto, unique
from typing import ClassVar, Sequence, Tuple

import gmsh

from .mesh_geometries import BoundingBox, Geometry, Identifier, Marker, MeshGenerator

# ----------------------------------- #
#           Configuration             #
# ----------------------------------- #


@unique
class BoxMarker(Marker):
	"""Represent boundary and domain markers for a box geometry.

	Attributes:
	    LEFT: Face facing -x.
	    RIGHT: Face facing +x.
	    FRONT: Face facing -y.
	    BACK: Face facing +y.
	    BOTTOM: Face facing -z.
	    TOP: Face facing +z.
	    DOMAIN: The entire 3D volume.

	"""

	LEFT = auto()  # Face facing -x (2D)
	RIGHT = auto()  # Face facing +x (2D)
	FRONT = auto()  # Face facing -y (2D)
	BACK = auto()  # Face facing +y (2D)
	BOTTOM = auto()  # Face facing -z (2D)
	TOP = auto()  # Face facing +z (2D)

	DOMAIN = auto()  # Whole object (3D)


@dataclass(slots=True, frozen=True)
class BoxGeometry(Geometry):
	"""Define the dimensions and identifiers for a rectangular box.

	Args:
	    length (float): Dimension along the x-axis.
	    width (float): Dimension along the y-axis.
	    height (float): Dimension along the z-axis.

	"""

	dimension: ClassVar[int] = 3

	length: float  # Length in the +x direction
	width: float  # Length in the +y direction
	height: float  # Length in the +z direction

	@property
	def identifiers(self) -> Sequence[Tuple[Marker, int, Identifier]]:
		"""Return the mapping of markers to geometric bounding boxes.

		Returns:
		    Sequence[Tuple[Marker, int, Identifier]]: List of tuples containing
		        the marker, the topological dimension, and the BoundingBox.

		"""
		return [
			# Surfaces
			(BoxMarker.LEFT, 2, BoundingBox((0.0, 0.0, 0.0), (0.0, self.width, self.height))),
			(BoxMarker.RIGHT, 2, BoundingBox((self.length, 0.0, 0.0), (self.length, self.width, self.height))),
			(BoxMarker.FRONT, 2, BoundingBox((0.0, 0.0, 0.0), (self.length, 0.0, self.height))),
			(BoxMarker.BACK, 2, BoundingBox((0.0, self.width, 0.0), (self.length, self.width, self.height))),
			(BoxMarker.BOTTOM, 2, BoundingBox((0.0, 0.0, 0.0), (self.length, self.width, 0.0))),
			(BoxMarker.TOP, 2, BoundingBox((0.0, 0.0, self.height), (self.length, self.width, self.height))),
			# Domain
			(BoxMarker.DOMAIN, 3, BoundingBox((0.0, 0.0, 0.0), (self.length, self.width, self.height))),
		]

	@property
	def ref_lengths(self) -> Tuple[float, float, float]:
		"""Return the reference lengths of the geometry.

		Returns:
		    Tuple[float, float, float]: (length, width, height).

		"""
		return (self.length, self.width, self.height)


class BoxMeshGenerator(MeshGenerator):
	"""Generate a tetrahedral or hexahedral mesh for a box geometry.

	Attributes:
	    geometry (BoxGeometry): The box dimensions used for mesh generation.

	"""

	geometry: BoxGeometry

	def initialize(self) -> None:
		"""Initialize the GMSH model with the box geometry.

		This uses the OpenCASCADE (OCC) kernel to add a volume primitive
		to the current GMSH model.
		"""
		gmsh.model.occ.addBox(0, 0, 0, self.geometry.length, self.geometry.width, self.geometry.height)
