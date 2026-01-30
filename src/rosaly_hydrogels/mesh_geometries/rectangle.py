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
	"""
	Markers of the rectangle geometry
	"""

	LEFT = auto()  # Face facing -x (1D)
	RIGHT = auto()  # Face facing +x (1D)
	FRONT = auto()  # Face facing -y (1D)
	BACK = auto()  # Face facing +y (1D)

	DOMAIN = auto()  # Whole object (3D)


@dataclass(slots=True, frozen=True)
class RectangleGeometry(Geometry):
	"""Defines the dimensions and markers for a rectangle."""

	dimension: ClassVar[int] = 2

	length: float  # Length in the +x direction
	width: float  # Length in the +y direction

	@property
	def identifiers(self) -> Sequence[Tuple[Marker, int, Identifier]]:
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
		return (self.length, self.width, min(self.length, self.width))


class RectangleMeshGenerator(MeshGenerator):
	geometry: RectangleGeometry

	def initialize(self) -> None:
		gmsh.model.occ.addRectangle(0.0, 0.0, 0.0, self.geometry.length, self.geometry.width)
