r"""Box :math:`[0, L] \times [0, W] \times [0, H]` with a cylindrical hole, plus a coaxial sleeve for local refinement.

The sleeve (radius ``sleeve_radius`` > ``cyl_radius``) is a separate volume fragmented with the box, so that a
:class:`~fenicsoft.mesh_geometries.mesh_geometries.RefinementZone` can target the hole.

.. image:: /_static/resources/cubeminuscylinder_geometry.png
   :align: center
   :alt: Cylinder Substracted Cube Geometry
   :width: 600px
"""

from dataclasses import dataclass
from enum import auto, unique
from typing import ClassVar, List, Sequence, Tuple

import gmsh
import numpy

from .mesh_geometries import Everything, Geometry, InBoundingBox, Marker, MeshGenerator, Tagger


@unique
class CubeMinusCylinderMarker(Marker):
	r"""Cube-minus-cylinder markers.

	Attributes:
	    LEFT: Face :math:`x = 0`.
	    RIGHT: Face :math:`x = L`.
	    FRONT: Face :math:`y = 0`.
	    BACK: Face :math:`y = W`.
	    BOTTOM: Face :math:`z = 0`.
	    TOP: Face :math:`z = H`.
	    CYL_WALL: Hole wall.
	    DOMAIN: All volumes (box remainder and sleeve).
	"""

	LEFT = auto()  # -x
	RIGHT = auto()  # +x
	FRONT = auto()  # -y
	BACK = auto()  # +y
	BOTTOM = auto()  # -z
	TOP = auto()  # +z
	CYL_WALL = auto()  # Internal hole
	DOMAIN = auto()


@dataclass(slots=True, frozen=True)
class CubeMinusCylinderGeometry(Geometry):
	r"""Box and hole dimensions.

	Args:
	    length: :math:`L` along x.
	    width: :math:`W` along y.
	    height: :math:`H` along z.
	    cyl_center: Start point (x, y, z) of the cylinder axis.
	    cyl_vector: Axis vector (dx, dy, dz); the axis ends at ``cyl_center + cyl_vector``.
	    cyl_radius: Hole radius.
	    sleeve_radius: Refinement sleeve radius (> ``cyl_radius``).
	    epsilon: Half-thickness of the face search boxes.
	"""

	dimension: ClassVar[int] = 3
	length: float
	width: float
	height: float
	cyl_center: Tuple[float, float, float]
	cyl_vector: Tuple[float, float, float]
	cyl_radius: float
	sleeve_radius: float
	epsilon: float = 1e-4

	@property
	def identifiers(self) -> Sequence[Tagger]:
		r"""Return the taggers.

		Faces: thin search boxes of half-thickness ``epsilon``. ``CYL_WALL``: axis-aligned box around the axis padded by
		:math:`(R_{cyl} + R_{sleeve})/2`, which keeps the hole wall and excludes the sleeve wall.
		"""
		eps = self.epsilon
		length, width, height = self.length, self.width, self.height

		ids: List[Tagger] = [
			# Exterior Faces: Define a thin box for each boundary plane
			Tagger(CubeMinusCylinderMarker.LEFT, 2, InBoundingBox(-eps, -eps, -eps, eps, width + eps, height + eps)),
			Tagger(
				CubeMinusCylinderMarker.RIGHT,
				2,
				InBoundingBox(length - eps, -eps, -eps, length + eps, width + eps, height + eps),
			),
			Tagger(CubeMinusCylinderMarker.FRONT, 2, InBoundingBox(-eps, -eps, -eps, length + eps, eps, height + eps)),
			Tagger(
				CubeMinusCylinderMarker.BACK,
				2,
				InBoundingBox(-eps, width - eps, -eps, length + eps, width + eps, height + eps),
			),
			Tagger(CubeMinusCylinderMarker.BOTTOM, 2, InBoundingBox(-eps, -eps, -eps, length + eps, width + eps, eps)),
			Tagger(
				CubeMinusCylinderMarker.TOP,
				2,
				InBoundingBox(-eps, -eps, height - eps, length + eps, width + eps, height + eps),
			),
		]

		p0 = numpy.array(self.cyl_center)
		v = numpy.array(self.cyl_vector)
		p1 = p0 + v

		pad = self.cyl_radius + (self.sleeve_radius - self.cyl_radius) / 2

		inner_cyl_bbox = InBoundingBox(
			min(p0[0], p1[0]) - pad,
			min(p0[1], p1[1]) - pad,
			min(p0[2], p1[2]) - pad,
			max(p0[0], p1[0]) + pad,
			max(p0[1], p1[1]) + pad,
			max(p0[2], p1[2]) + pad,
		)

		ids.append(Tagger(CubeMinusCylinderMarker.CYL_WALL, 2, inner_cyl_bbox))
		# Domain: Tag all volumes (the box and the sleeve)
		ids.append(Tagger(CubeMinusCylinderMarker.DOMAIN, 3, Everything()))

		return ids

	@property
	def ref_lengths(self) -> Tuple[float, float, float]:
		r"""Return ``(length, width, height)``."""
		return (self.length, self.width, self.height)


class CubeMinusCylinderMeshGenerator(MeshGenerator):
	r"""Mesh a :class:`CubeMinusCylinderGeometry` (OCC intersect, cut and fragment).

	Attributes:
	    fraction_offset: The cylinders are extended by ``fraction_offset * cyl_vector`` at both ends (start before
	        ``cyl_center``, end after ``cyl_center + cyl_vector``), so that an axis ending on a box face gives no
	        coplanar cut; the extension is then clipped by the intersection with the box.
	"""

	geometry: CubeMinusCylinderGeometry
	fraction_offset: float = 0.2

	def initialize(self) -> None:
		r"""Build box minus hole, fragmented with the sleeve.

		Hole and sleeve cylinders are first intersected with the box (clipped to it), then the hole is cut from the box
		and the sleeve, and the two remaining volumes are fragmented (conforming interface).
		"""
		geom = self.geometry

		p0 = numpy.array(geom.cyl_center)
		v = numpy.array(geom.cyl_vector)
		# Extended at both ends: from p0 - f v to p0 + (1 + f) v
		p_receded = p0 - (v * self.fraction_offset)
		v_ext = v * (1.0 + 2.0 * self.fraction_offset)

		box = gmsh.model.occ.addBox(0, 0, 0, geom.length, geom.width, geom.height)

		temp_s = gmsh.model.occ.addCylinder(
			p_receded[0], p_receded[1], p_receded[2], v_ext[0], v_ext[1], v_ext[2], geom.sleeve_radius
		)
		temp_v = gmsh.model.occ.addCylinder(
			p_receded[0], p_receded[1], p_receded[2], v_ext[0], v_ext[1], v_ext[2], geom.cyl_radius
		)

		s_vol, _ = gmsh.model.occ.intersect([(3, box)], [(3, temp_s)], removeObject=False)
		v_vol, _ = gmsh.model.occ.intersect([(3, box)], [(3, temp_v)], removeObject=False)

		remaining, _ = gmsh.model.occ.cut([(3, box), s_vol[0]], [v_vol[0]], removeTool=True)

		gmsh.model.occ.fragment([remaining[0]], [remaining[1]], removeObject=True, removeTool=True)
