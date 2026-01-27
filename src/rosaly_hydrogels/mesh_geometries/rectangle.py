# ----------------------------------- #
#             Libraries               #
# ----------------------------------- #

from dataclasses import dataclass
from typing import ClassVar, Sequence, Tuple

import gmsh

from .mesh_geometries import BoundingBox, Geometry, Marker

# ----------------------------------- #
#           Configuration             #
# ----------------------------------- #


@dataclass(slots=True, frozen=True)
class Rectangle(Geometry):
	"""Defines the dimensions and markers for a rectangle."""

	dimension: ClassVar[int] = 2

	length: float  # Length in the +x direction
	width: float  # Length in the +y direction

	@property
	def identifiers(self) -> Sequence[Tuple[Marker, int, BoundingBox]]:
		return [
			# Surfaces
			(Marker.LEFT, 1, BoundingBox((0.0, 0.0, 0.0), (0.0, self.width, 0.0))),
			(Marker.RIGHT, 1, BoundingBox((self.length, 0.0, 0.0), (self.length, self.width, 0.0))),
			(Marker.FRONT, 1, BoundingBox((0.0, 0.0, 0.0), (self.length, 0.0, 0.0))),
			(Marker.BACK, 1, BoundingBox((0.0, self.width, 0.0), (self.length, self.width, 0.0))),
			# Domain
			(Marker.DOMAIN, 2, BoundingBox((0.0, 0.0, 0.0), (self.length, self.width, 0.0))),
		]

	@property
	def ref_lengths(self) -> Tuple[float, float, float]:
		return (self.length, self.width, min(self.length, self.width))

	def create(self):
		gmsh.model.occ.addRectangle(0, 0, 0, self.length, self.width)
