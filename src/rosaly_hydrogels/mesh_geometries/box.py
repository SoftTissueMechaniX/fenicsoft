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
	"""
	Markers of the box geometry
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
	"""Defines the dimensions and markers for a box."""

	dimension: ClassVar[int] = 3

	length: float  # Length in the +x direction
	width: float  # Length in the +y direction
	height: float  # Length in the +z direction

	@property
	def identifiers(self) -> Sequence[Tuple[Marker, int, Identifier]]:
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
		return (self.length, self.width, self.height)


class BoxMeshGenerator(MeshGenerator):
	geometry: BoxGeometry

	def initialize(self) -> None:
		gmsh.model.occ.addBox(0, 0, 0, self.geometry.length, self.geometry.width, self.geometry.height)
