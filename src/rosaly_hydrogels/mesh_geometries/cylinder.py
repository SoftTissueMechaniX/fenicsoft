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
	"""
	Markers of the rectangle cylinder
	"""

	BOTTOM = auto()  # Face facing -z (2D)
	TOP = auto()  # Face facing +z (2D)
	WALL = auto()  # Wall face (x, y) (2D)

	DOMAIN = auto()  # Whole object (3D)


@dataclass(slots=True, frozen=True)
class CylinderGeometry(Geometry):
	"""Defines the dimensions and markers for a rectangle."""

	dimension: ClassVar[int] = 3

	radius: float  # Radius of the cylinder (normal to z)
	height: float  # Height of the cylinder (in the +z direction)

	@property
	def identifiers(self) -> Sequence[Tuple[Marker, int, Identifier]]:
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
		return (self.radius, self.radius, self.height)


class CylinderMeshGenerator(MeshGenerator):
	geometry: CylinderGeometry

	def initialize(self) -> None:
		gmsh.model.occ.addCylinder(0.0, 0.0, 0.0, 0.0, 0.0, self.geometry.height, self.geometry.radius)
