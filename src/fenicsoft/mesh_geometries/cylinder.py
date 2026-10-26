r"""Cylinder of radius :math:`R` and height :math:`H`, axis z, base centered at the origin (3D).

.. image:: /_static/resources/cylinder_geometry.png
   :align: center
   :alt: Cylinder Geometry
   :width: 600px
"""

from dataclasses import dataclass
from enum import auto, unique
from typing import ClassVar, Sequence, Tuple

import gmsh

from .mesh_geometries import CenterOfMass, Everything, Geometry, Marker, MeshGenerator, NumberOfEdges, Tagger

# ----------------------------------- #
#           Configuration             #
# ----------------------------------- #


@unique
class CylinderMarker(Marker):
	r"""Cylinder markers.

	Attributes:
	    BOTTOM: Disc :math:`z = 0` (center of mass at the origin).
	    TOP: Disc :math:`z = H`.
	    WALL: Lateral surface (the surface with 2 boundary edges).
	    DOMAIN: Whole volume (3D).
	"""

	BOTTOM = auto()  # Face facing -z (2D)
	TOP = auto()  # Face facing +z (2D)
	WALL = auto()  # Wall face (x, y) (2D)

	DOMAIN = auto()  # Whole object (3D)


@dataclass(slots=True, frozen=True)
class CylinderGeometry(Geometry):
	r"""Cylinder dimensions.

	Args:
	    radius: :math:`R`, in the xy-plane.
	    height: :math:`H`, along z.
	"""

	dimension: ClassVar[int] = 3

	radius: float  # Radius of the cylinder (normal to z)
	height: float  # Height of the cylinder (in the +z direction)

	@property
	def identifiers(self) -> Sequence[Tagger]:
		r"""Return the taggers (center of mass for the discs, edge count for the wall)."""
		return [
			# Surfaces
			Tagger(CylinderMarker.BOTTOM, 2, CenterOfMass(0.0, 0.0, 0.0)),
			Tagger(CylinderMarker.TOP, 2, CenterOfMass(0.0, 0.0, self.height)),
			Tagger(CylinderMarker.WALL, 2, NumberOfEdges(2)),
			# Domain
			Tagger(CylinderMarker.DOMAIN, 3, Everything()),
		]

	@property
	def ref_lengths(self) -> Tuple[float, float, float]:
		r"""Return ``(radius, radius, height)``."""
		return (self.radius, self.radius, self.height)


class CylinderMeshGenerator(MeshGenerator):
	r"""Mesh a :class:`CylinderGeometry`."""

	geometry: CylinderGeometry

	def initialize(self) -> None:
		r"""Add the OCC cylinder from the origin along +z."""
		gmsh.model.occ.addCylinder(0.0, 0.0, 0.0, 0.0, 0.0, self.geometry.height, self.geometry.radius)
