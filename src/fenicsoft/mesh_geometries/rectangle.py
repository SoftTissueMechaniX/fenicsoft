r"""Rectangle :math:`[0, L] \times [0, W]` in the xy-plane (2D), with its edge markers.

.. image:: /_static/resources/rectangle_geometry.png
   :align: center
   :alt: Rectangle Geometry
   :width: 600px
"""
# ----------------------------------- #
#             Libraries               #
# ----------------------------------- #

from dataclasses import dataclass
from enum import auto, unique
from typing import ClassVar, Sequence, Tuple

import gmsh

from .mesh_geometries import BoundingBox, Geometry, Marker, MeshGenerator, Tagger

# ----------------------------------- #
#           Configuration             #
# ----------------------------------- #


@unique
class RectangleMarker(Marker):
	r"""Rectangle markers.

	Attributes:
	    LEFT: Edge :math:`x = 0` (1D).
	    RIGHT: Edge :math:`x = L` (1D).
	    FRONT: Edge :math:`y = 0` (1D).
	    BACK: Edge :math:`y = W` (1D).
	    DOMAIN: Whole surface (2D).
	"""

	LEFT = auto()  # Face facing -x (1D)
	RIGHT = auto()  # Face facing +x (1D)
	FRONT = auto()  # Face facing -y (1D)
	BACK = auto()  # Face facing +y (1D)

	DOMAIN = auto()  # Whole surface (2D)


@dataclass(slots=True, frozen=True)
class RectangleGeometry(Geometry):
	r"""Rectangle dimensions.

	Args:
	    length: :math:`L` along x.
	    width: :math:`W` along y.
	"""

	dimension: ClassVar[int] = 2

	length: float  # Length in the +x direction
	width: float  # Length in the +y direction

	@property
	def identifiers(self) -> Sequence[Tagger]:
		r"""Return the taggers (bounding boxes of each edge and of the surface)."""
		return [
			# Edges (1D boundary)
			Tagger(RectangleMarker.LEFT, 1, BoundingBox((0.0, 0.0, 0.0), (0.0, self.width, 0.0))),
			Tagger(RectangleMarker.RIGHT, 1, BoundingBox((self.length, 0.0, 0.0), (self.length, self.width, 0.0))),
			Tagger(RectangleMarker.FRONT, 1, BoundingBox((0.0, 0.0, 0.0), (self.length, 0.0, 0.0))),
			Tagger(RectangleMarker.BACK, 1, BoundingBox((0.0, self.width, 0.0), (self.length, self.width, 0.0))),
			# Domain
			Tagger(RectangleMarker.DOMAIN, 2, BoundingBox((0.0, 0.0, 0.0), (self.length, self.width, 0.0))),
		]

	@property
	def ref_lengths(self) -> Tuple[float, float, float]:
		r"""Return ``(length, width, min(length, width))``."""
		return (self.length, self.width, min(self.length, self.width))


class RectangleMeshGenerator(MeshGenerator):
	r"""Mesh a :class:`RectangleGeometry`."""

	geometry: RectangleGeometry

	def initialize(self) -> None:
		r"""Add the OCC rectangle with corner at the origin."""
		gmsh.model.occ.addRectangle(0.0, 0.0, 0.0, self.geometry.length, self.geometry.width)
