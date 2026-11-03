r"""Box :math:`[0, L] \times [0, W] \times [0, H]` (3D), with its face markers.

.. image:: /_static/resources/box_geometry.png
   :align: center
   :alt: Box Geometry
   :width: 600px
"""

from dataclasses import dataclass
from enum import auto, unique
from typing import ClassVar, Sequence, Tuple

import gmsh

from .mesh_geometries import BoundingBox, Geometry, Marker, MeshGenerator, Tagger

# ----------------------------------- #
#           Configuration             #
# ----------------------------------- #


@unique
class BoxMarker(Marker):
	r"""Box markers.

	Attributes:
	    LEFT: Face :math:`x = 0`.
	    RIGHT: Face :math:`x = L`.
	    FRONT: Face :math:`y = 0`.
	    BACK: Face :math:`y = W`.
	    BOTTOM: Face :math:`z = 0`.
	    TOP: Face :math:`z = H`.
	    DOMAIN: Whole volume (3D).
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
	r"""Box dimensions.

	Args:
	    length: :math:`L` along x.
	    width: :math:`W` along y.
	    height: :math:`H` along z.
	"""

	dimension: ClassVar[int] = 3

	length: float  # Length in the +x direction
	width: float  # Length in the +y direction
	height: float  # Length in the +z direction

	@property
	def identifiers(self) -> Sequence[Tagger]:
		r"""Return the taggers (bounding boxes of each face and of the volume)."""
		return [
			# Surfaces
			Tagger(BoxMarker.LEFT, 2, BoundingBox((0.0, 0.0, 0.0), (0.0, self.width, self.height))),
			Tagger(BoxMarker.RIGHT, 2, BoundingBox((self.length, 0.0, 0.0), (self.length, self.width, self.height))),
			Tagger(BoxMarker.FRONT, 2, BoundingBox((0.0, 0.0, 0.0), (self.length, 0.0, self.height))),
			Tagger(BoxMarker.BACK, 2, BoundingBox((0.0, self.width, 0.0), (self.length, self.width, self.height))),
			Tagger(BoxMarker.BOTTOM, 2, BoundingBox((0.0, 0.0, 0.0), (self.length, self.width, 0.0))),
			Tagger(BoxMarker.TOP, 2, BoundingBox((0.0, 0.0, self.height), (self.length, self.width, self.height))),
			# Domain
			Tagger(BoxMarker.DOMAIN, 3, BoundingBox((0.0, 0.0, 0.0), (self.length, self.width, self.height))),
		]

	@property
	def ref_lengths(self) -> Tuple[float, float, float]:
		r"""Return ``(length, width, height)``."""
		return (self.length, self.width, self.height)


class BoxMeshGenerator(MeshGenerator):
	r"""Mesh a :class:`BoxGeometry`."""

	geometry: BoxGeometry

	def initialize(self) -> None:
		r"""Add the OCC box with corner at the origin."""
		gmsh.model.occ.addBox(0, 0, 0, self.geometry.length, self.geometry.width, self.geometry.height)
