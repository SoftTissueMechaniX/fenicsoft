r"""Gel slab on 12 micropillars, split into three patches, for the biaxial-to-uniaxial release experiment.

Reproduces the FE model of Mostert et al. (2026), Commun Biol, https://doi.org/10.1038/s42003-026-10121-2
(Suppl. Fig. S3). Releasing the two side patches (Stage A to Stage B) turns the biaxial constraint into a uniaxial
one carried by the core pillars.

**Patches.** Three boxes concatenated along x, :math:`L_x = 2 L_{side} + L_{core}`:

.. math::
	x \in [0, L_{side}] \cup [L_{side}, L_{side} + L_{core}] \cup [L_{side} + L_{core}, L_x], \quad
	y \in [0, W], \quad z \in [0, T]

**Pillar layout.** Inset :math:`m` from the outer edges of :math:`[0, L_x] \times [0, W]`, four evenly spaced
posts per edge, :math:`s_x = (L_x - 2m)/3`, :math:`s_y = (W - 2m)/3`:

- ``GEL_SIDE_LEFT``: :math:`x = m`, :math:`y \in \{m, m + s_y, W - m - s_y, W - m\}`;
- ``GEL_SIDE_RIGHT``: same at :math:`x = L_x - m`;
- ``GEL_CORE``: :math:`x \in \{m + s_x, L_x - m - s_x\}`, :math:`y \in \{m, W - m\}`.

**Pillars.** Cylinder of radius :math:`r_p` through the gel (cut as a through-hole), clamped at its base
:math:`z_b < 0` (free leg below the gel). With ``create_lids``, a disc lid of radius :math:`r_l > r_p` and
thickness :math:`t_l` sits on the gel top:

.. math::
	\text{shaft: } z \in [z_b, T], \quad \text{lid: } z \in [T, T + t_l], \quad z_b = T - (h_p - t_l)

Without lids, the shaft spans :math:`[T - h_p, T]`. Paper values: :math:`2 r_p = 75\,\mu m`,
:math:`2 r_l = 125\,\mu m`, :math:`h_p = 200\,\mu m`; :math:`t_l` is not given (placeholder).

**Tagging.** All volumes (3 patches, 12 pillars) are disjoint touching OCC solids, fragmented together: conformal
interfaces, separately taggable volumes. Order of :attr:`MicrotissuePillarsGeometry.identifiers` (required by
:class:`~fenicsoft.mesh_geometries.mesh_geometries.InBoundingBoxExcludingClaimed`): per patch, pillar volume,
base, lid top, pillar side (by exclusion); then the six envelope faces; then the gel volumes (by exclusion,
since a holed box keeps the bounding box of the full box).

- ``PILLAR_BASE_*``: clamp (Dirichlet) target.
- ``PILLAR_LID_TOP_*``: refinement target only: attach a
  :class:`~fenicsoft.mesh_geometries.mesh_geometries.RefinementZone` so the thin lid gets several element layers
  without a small global size.
- ``SIDE_PILLARS_*``: rest of the pillar boundary, containing the gel/pillar interface (e.g. ``Phi_c = 0`` in
  porous extensions: cells cannot enter the pillar).
- ``*_GEL`` faces: free exterior boundary of the slab; pillar footprints never reach :math:`x \in \{0, L_x\}`,
  :math:`y \in \{0, W\}` (:math:`m > r_l`); at :math:`z = T` the pillar faces already claimed are excluded.

.. image:: /_static/resources/microtissue_pillars_geometry.png
   :align: center
   :alt: Microtissue Pillars Geometry
   :width: 600px
"""

from dataclasses import dataclass
from enum import auto, unique
from itertools import combinations
from typing import ClassVar, Dict, List, Sequence, Tuple

import gmsh

from .mesh_geometries import (
	Geometry,
	InBoundingBox,
	InBoundingBoxExcludingClaimed,
	Marker,
	MeshGenerator,
	Tagger,
)


@unique
class MicrotissuePillarsMarker(Marker):
	r"""Microtissue markers (module docstring for the layout and tagging order).

	Attributes:
	    GEL_SIDE_LEFT: Gel of the patch at :math:`x \in [0, L_{side}]` (released in Stage B), without its holes.
	    GEL_CORE: Gel of the central patch (kept in Stage B), without its holes.
	    GEL_SIDE_RIGHT: Gel of the patch at :math:`x \in [L_x - L_{side}, L_x]` (released in Stage B).
	    PILLAR_SIDE_LEFT: The four pillars (shaft + lid) of ``GEL_SIDE_LEFT``.
	    PILLAR_CORE: The four pillars of ``GEL_CORE``.
	    PILLAR_SIDE_RIGHT: The four pillars of ``GEL_SIDE_RIGHT``.
	    PILLAR_BASE_SIDE_LEFT: Base discs :math:`z = z_b` of ``PILLAR_SIDE_LEFT`` (clamp).
	    PILLAR_BASE_CORE: Base discs of ``PILLAR_CORE``.
	    PILLAR_BASE_SIDE_RIGHT: Base discs of ``PILLAR_SIDE_RIGHT``.
	    PILLAR_LID_TOP_SIDE_LEFT: Top discs of ``PILLAR_SIDE_LEFT`` (:math:`z = T + t_l` with lids, :math:`T`
	        without); refinement target only.
	    PILLAR_LID_TOP_CORE: Top discs of ``PILLAR_CORE``.
	    PILLAR_LID_TOP_SIDE_RIGHT: Top discs of ``PILLAR_SIDE_RIGHT``.
	    SIDE_PILLARS_LEFT: Boundary of ``PILLAR_SIDE_LEFT`` minus base and top discs: shaft wall (gel interface for
	        :math:`0 \le z \le T`, free leg below) and, with lids, lid rim and shoulder annulus on the gel top.
	    SIDE_PILLARS_CORE: Same for ``PILLAR_CORE``.
	    SIDE_PILLARS_RIGHT: Same for ``PILLAR_SIDE_RIGHT``.
	    LEFT_GEL: Face :math:`x = 0` (``GEL_SIDE_LEFT`` only).
	    RIGHT_GEL: Face :math:`x = L_x` (``GEL_SIDE_RIGHT`` only).
	    FRONT_GEL: Face :math:`y = 0`, all patches.
	    BACK_GEL: Face :math:`y = W`, all patches.
	    TOP_GEL: Face :math:`z = T`, all patches, minus the pillar faces claimed before (shoulder annuli with lids,
	        shaft-top discs without).
	    BOTTOM_GEL: Face :math:`z = 0`, all patches (with the shaft holes).
	"""

	GEL_SIDE_LEFT = auto()
	GEL_CORE = auto()
	GEL_SIDE_RIGHT = auto()

	PILLAR_SIDE_LEFT = auto()
	PILLAR_CORE = auto()
	PILLAR_SIDE_RIGHT = auto()

	PILLAR_BASE_SIDE_LEFT = auto()
	PILLAR_BASE_CORE = auto()
	PILLAR_BASE_SIDE_RIGHT = auto()

	PILLAR_LID_TOP_SIDE_LEFT = auto()
	PILLAR_LID_TOP_CORE = auto()
	PILLAR_LID_TOP_SIDE_RIGHT = auto()

	SIDE_PILLARS_LEFT = auto()
	SIDE_PILLARS_CORE = auto()
	SIDE_PILLARS_RIGHT = auto()

	LEFT_GEL = auto()
	RIGHT_GEL = auto()
	FRONT_GEL = auto()
	BACK_GEL = auto()
	TOP_GEL = auto()
	BOTTOM_GEL = auto()


_PILLAR_VOLUME_FOR_PATCH: Dict[MicrotissuePillarsMarker, MicrotissuePillarsMarker] = {
	MicrotissuePillarsMarker.GEL_SIDE_LEFT: MicrotissuePillarsMarker.PILLAR_SIDE_LEFT,
	MicrotissuePillarsMarker.GEL_CORE: MicrotissuePillarsMarker.PILLAR_CORE,
	MicrotissuePillarsMarker.GEL_SIDE_RIGHT: MicrotissuePillarsMarker.PILLAR_SIDE_RIGHT,
}
"""Maps each gel-patch volume marker to its supporting pillars' marker."""

_PILLAR_BASE_FOR_VOLUME: Dict[MicrotissuePillarsMarker, MicrotissuePillarsMarker] = {
	MicrotissuePillarsMarker.PILLAR_SIDE_LEFT: MicrotissuePillarsMarker.PILLAR_BASE_SIDE_LEFT,
	MicrotissuePillarsMarker.PILLAR_CORE: MicrotissuePillarsMarker.PILLAR_BASE_CORE,
	MicrotissuePillarsMarker.PILLAR_SIDE_RIGHT: MicrotissuePillarsMarker.PILLAR_BASE_SIDE_RIGHT,
}
"""Maps each pillar volume marker to the boundary marker of its bottom (base) faces."""


_PILLAR_LID_TOP_FOR_VOLUME: Dict[MicrotissuePillarsMarker, MicrotissuePillarsMarker] = {
	MicrotissuePillarsMarker.PILLAR_SIDE_LEFT: MicrotissuePillarsMarker.PILLAR_LID_TOP_SIDE_LEFT,
	MicrotissuePillarsMarker.PILLAR_CORE: MicrotissuePillarsMarker.PILLAR_LID_TOP_CORE,
	MicrotissuePillarsMarker.PILLAR_SIDE_RIGHT: MicrotissuePillarsMarker.PILLAR_LID_TOP_SIDE_RIGHT,
}
"""Maps each pillar volume marker to the boundary marker of its top faces.

Lid top at :math:`z = T + t_l` with ``create_lids``, shaft top at :math:`z = T` (coincident with ``TOP_GEL``)
without.

Used only as a local mesh-refinement target (see
:class:`~fenicsoft.mesh_geometries.mesh_geometries.RefinementZone`): no BC or constraint
targets these faces.
"""


_SIDE_PILLARS_FOR_VOLUME: Dict[MicrotissuePillarsMarker, MicrotissuePillarsMarker] = {
	MicrotissuePillarsMarker.PILLAR_SIDE_LEFT: MicrotissuePillarsMarker.SIDE_PILLARS_LEFT,
	MicrotissuePillarsMarker.PILLAR_CORE: MicrotissuePillarsMarker.SIDE_PILLARS_CORE,
	MicrotissuePillarsMarker.PILLAR_SIDE_RIGHT: MicrotissuePillarsMarker.SIDE_PILLARS_RIGHT,
}
"""Maps each pillar volume marker to the boundary marker of its own lateral (gel-facing) surface.

This is the gel/pillar interface: the target of a ``Phi_c = 0`` Dirichlet BC in the
porous extension of the demo (cells cannot cross into the rigid, impermeable pillar).
"""


@dataclass(slots=True, frozen=True)
class MicrotissuePillarsGeometry(Geometry):
	r"""Microtissue dimensions and pillar layout (module docstring).

	Args:
	    side_length_x: :math:`L_{side}`, x-extent of each side patch.
	    core_length_x: :math:`L_{core}`, x-extent of the core patch.
	    width_y: :math:`W`.
	    gel_thickness_z: :math:`T`.
	    pillar_radius: :math:`r_p`, shaft radius.
	    pillar_lid_radius: :math:`r_l > r_p`, lid radius.
	    lid_thickness: :math:`t_l < h_p`.
	    pillar_height: :math:`h_p`, pillar length from base to top (lid included), with :attr:`shaft_height`
	        :math:`> T` (:math:`h_p - t_l > T` with lids, :math:`h_p > T` without).
	    pillar_edge_margin: :math:`m \in (r_l, W/2)`, inset of the pillar centers from the outer edges.
	    epsilon: Padding of the tagging boxes. Must exceed the OCC enlargement of the bounding boxes of cut shapes
	        (~1e-7 observed), otherwise an identifier matches nothing.
	    create_lids: Add the lids.

	Raises:
	    ValueError: If a length is <= 0, :math:`m \notin (0, W/2)`, :math:`r_p \ge r_l`, :math:`h_p \le t_l`,
	        :attr:`shaft_height` :math:`\le T` (no free leg: :math:`z_b \ge 0`), :math:`r_l \ge m`, a core lid
	        crosses into a side patch,
	        :math:`m + r_l \ge L_{side}`, or two lids of a patch overlap (center distance :math:`\le 2 r_l`).
	"""

	dimension: ClassVar[int] = 3

	side_length_x: float
	core_length_x: float
	width_y: float
	gel_thickness_z: float
	pillar_radius: float
	pillar_lid_radius: float
	lid_thickness: float
	pillar_height: float
	pillar_edge_margin: float
	epsilon: float = 1e-6
	create_lids: bool = True

	def __post_init__(self) -> None:
		r"""Check the parameters (see Raises in the class docstring)."""
		for name, value in (
			("side_length_x", self.side_length_x),
			("core_length_x", self.core_length_x),
			("width_y", self.width_y),
			("gel_thickness_z", self.gel_thickness_z),
			("pillar_radius", self.pillar_radius),
			("pillar_lid_radius", self.pillar_lid_radius),
			("lid_thickness", self.lid_thickness),
			("pillar_height", self.pillar_height),
			("pillar_edge_margin", self.pillar_edge_margin),
		):
			if value <= 0:
				raise ValueError(f"'{name}' must be strictly positive (got {value}).")

		if not (0.0 < self.pillar_edge_margin < self.width_y / 2.0):
			raise ValueError(
				f"'pillar_edge_margin' ({self.pillar_edge_margin}) must be strictly between 0 "
				f"and width_y / 2 ({self.width_y / 2.0}) so the two edge rows on each side "
				"remain distinct and every pillar stays within the patch."
			)

		if not (self.pillar_radius < self.pillar_lid_radius):
			raise ValueError(
				f"'pillar_radius' ({self.pillar_radius}) must be strictly less than "
				f"'pillar_lid_radius' ({self.pillar_lid_radius}): the lid must be wider than the shaft."
			)

		if self.pillar_height <= self.lid_thickness:
			raise ValueError(
				f"'pillar_height' ({self.pillar_height}) must be strictly greater than "
				f"'lid_thickness' ({self.lid_thickness}) so the shaft has a positive length."
			)

		# The lid sits on top of the gel (z in [T, T + t_l]): only the shaft reaches below the gel
		if self.shaft_height <= self.gel_thickness_z:
			raise ValueError(
				f"The shaft height ({self.shaft_height}: 'pillar_height' minus 'lid_thickness' with lids, "
				f"'pillar_height' without) must be strictly greater than 'gel_thickness_z' "
				f"({self.gel_thickness_z}) so the pillar has a nonzero free length below the gel "
				"(the compliant support leg)."
			)

		if self.pillar_lid_radius >= self.pillar_edge_margin:
			raise ValueError(
				f"'pillar_lid_radius' ({self.pillar_lid_radius}) must be strictly less than "
				f"'pillar_edge_margin' ({self.pillar_edge_margin}) so every pillar's lid stays "
				"within [0, width_y] along y and within its own side patch's x-extent."
			)

		core_pillar_marker = _PILLAR_VOLUME_FOR_PATCH[MicrotissuePillarsMarker.GEL_CORE]
		front_back_x = sorted({x for x, _, marker in self.pillar_centers() if marker == core_pillar_marker})
		core_x0, core_x1 = self.patch_x_bounds()[MicrotissuePillarsMarker.GEL_CORE]
		core_front_ok = core_x0 + self.pillar_lid_radius < front_back_x[0]
		core_back_ok = front_back_x[-1] + self.pillar_lid_radius < core_x1
		if not (core_front_ok and core_back_ok):
			raise ValueError(
				f"GEL_CORE's own front/back pillars (at x = {front_back_x}) and their lids "
				f"(radius {self.pillar_lid_radius}) must fall strictly inside GEL_CORE's own "
				f"x-extent ({core_x0}, {core_x1}), not a side patch's. Check side_length_x, "
				"core_length_x, pillar_edge_margin and pillar_lid_radius."
			)

		if self.pillar_edge_margin + self.pillar_lid_radius >= self.side_length_x:
			raise ValueError(
				f"'pillar_edge_margin' + 'pillar_lid_radius' "
				f"({self.pillar_edge_margin} + {self.pillar_lid_radius}) must be strictly "
				f"less than 'side_length_x' ({self.side_length_x}) so the side patches' own "
				"pillar lids stay within their own x-extent, not crossing into GEL_CORE."
			)

		min_spacing = 2.0 * self.pillar_lid_radius
		for gel_marker, points in self.patch_pillar_centers().items():
			for (x1, y1), (x2, y2) in combinations(points, 2):
				distance = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5
				if distance <= min_spacing:
					raise ValueError(
						f"Pillars at ({x1}, {y1}) and ({x2}, {y2}), both within the "
						f"'{gel_marker.name}' patch, are too close together: their lids "
						f"(radius {self.pillar_lid_radius}) would overlap (center distance "
						f"{distance} <= {min_spacing})."
					)

	@property
	def total_length_x(self) -> float:
		r""":math:`L_x = 2 L_{side} + L_{core}`."""
		return 2.0 * self.side_length_x + self.core_length_x

	@property
	def shaft_height(self) -> float:
		r"""Shaft length: :math:`h_p - t_l` with lids, :math:`h_p` without."""
		if self.create_lids:
			return self.pillar_height - self.lid_thickness
		return self.pillar_height

	@property
	def pillar_base_z(self) -> float:
		r"""Base height :math:`z_b = T -` :attr:`shaft_height` (negative when the leg is free)."""
		return self.gel_thickness_z - self.shaft_height

	def patch_x_bounds(self) -> Dict[MicrotissuePillarsMarker, Tuple[float, float]]:
		r"""Return the x-bounds of the patches, left to right, contiguous.

		Returns:
		    ``{GEL_SIDE_LEFT: (0, L_side), GEL_CORE: (...), GEL_SIDE_RIGHT: (..., L_x)}``.
		"""
		x0 = 0.0
		bounds: Dict[MicrotissuePillarsMarker, Tuple[float, float]] = {}
		for marker, length in (
			(MicrotissuePillarsMarker.GEL_SIDE_LEFT, self.side_length_x),
			(MicrotissuePillarsMarker.GEL_CORE, self.core_length_x),
			(MicrotissuePillarsMarker.GEL_SIDE_RIGHT, self.side_length_x),
		):
			bounds[marker] = (x0, x0 + length)
			x0 += length
		return bounds

	def pillar_centers(self) -> List[Tuple[float, float, MicrotissuePillarsMarker]]:
		r"""Return the 12 pillar centers (module docstring layout).

		Returns:
		    List of ``(x, y, pillar volume marker)``.
		"""
		m = self.pillar_edge_margin
		lx = self.total_length_x
		w = self.width_y

		s_x = (lx - 2.0 * m) / 3.0
		s_y = (w - 2.0 * m) / 3.0

		side_left = _PILLAR_VOLUME_FOR_PATCH[MicrotissuePillarsMarker.GEL_SIDE_LEFT]
		side_right = _PILLAR_VOLUME_FOR_PATCH[MicrotissuePillarsMarker.GEL_SIDE_RIGHT]
		core = _PILLAR_VOLUME_FOR_PATCH[MicrotissuePillarsMarker.GEL_CORE]

		return [
			# GEL_SIDE_LEFT: corner + own-edge column at x = m, evenly spaced along y.
			(m, m, side_left),
			(m, w - m, side_left),
			(m, m + s_y, side_left),
			(m, w - m - s_y, side_left),
			# GEL_SIDE_RIGHT: corner + own-edge column at x = Lx - m, evenly spaced along y.
			(lx - m, m, side_right),
			(lx - m, w - m, side_right),
			(lx - m, m + s_y, side_right),
			(lx - m, w - m - s_y, side_right),
			# GEL_CORE: front/back mid-edge posts, evenly spaced along x.
			(m + s_x, m, core),
			(lx - m - s_x, m, core),
			(m + s_x, w - m, core),
			(lx - m - s_x, w - m, core),
		]

	def patch_pillar_centers(self) -> Dict[MicrotissuePillarsMarker, List[Tuple[float, float]]]:
		r"""Return :meth:`pillar_centers` grouped by gel patch.

		Returns:
		    ``{gel patch marker: [(x, y)] * 4}``.
		"""
		gel_for_pillar_volume = {v: k for k, v in _PILLAR_VOLUME_FOR_PATCH.items()}
		grouped: Dict[MicrotissuePillarsMarker, List[Tuple[float, float]]] = {
			marker: [] for marker in self.patch_x_bounds()
		}
		for x, y, pillar_marker in self.pillar_centers():
			grouped[gel_for_pillar_volume[pillar_marker]].append((x, y))
		return grouped

	@property
	def identifiers(self) -> Sequence[Tagger]:
		r"""Return the taggers in the required order (module docstring).

		Pillar-related boxes enclose the patch's four pillars padded by :math:`r_l` (:math:`r_p` without lids, and
		always :math:`r_p` for the bases) plus ``epsilon``.
		"""
		eps = self.epsilon
		localized_ids: List[Tagger] = []
		gel_ids: List[Tagger] = []

		patch_pillars = self.patch_pillar_centers()

		eff_radius = self.pillar_lid_radius if self.create_lids else self.pillar_radius
		eff_top_z = self.gel_thickness_z + self.lid_thickness if self.create_lids else self.gel_thickness_z

		for gel_marker, (x0, x1) in self.patch_x_bounds().items():
			points = patch_pillars[gel_marker]
			xs = [p[0] for p in points]
			ys = [p[1] for p in points]

			# Pillar volume (shaft + lid) and its base (bottom) face.
			pillar_marker = _PILLAR_VOLUME_FOR_PATCH[gel_marker]
			base_marker = _PILLAR_BASE_FOR_VOLUME[pillar_marker]

			px_min = min(xs) - eff_radius - eps
			px_max = max(xs) + eff_radius + eps
			py_min = min(ys) - eff_radius - eps
			py_max = max(ys) + eff_radius + eps
			localized_ids.append(
				Tagger(
					pillar_marker,
					3,
					InBoundingBox(
						px_min,
						py_min,
						self.pillar_base_z - eps,
						px_max,
						py_max,
						eff_top_z + eps,
					),
				)
			)

			base_px_min = min(xs) - self.pillar_radius - eps
			base_px_max = max(xs) + self.pillar_radius + eps
			base_py_min = min(ys) - self.pillar_radius - eps
			base_py_max = max(ys) + self.pillar_radius + eps
			localized_ids.append(
				Tagger(
					base_marker,
					2,
					InBoundingBox(
						base_px_min,
						base_py_min,
						self.pillar_base_z - eps,
						base_px_max,
						base_py_max,
						self.pillar_base_z + eps,
					),
				)
			)

			# Pillar top face (z = eff_top_z: T + t_l with lids, T without), footprint padded by
			# eff_radius (lid radius with lids, shaft radius without): a purely local mesh-refinement
			# target, never a BC or constraint (see the *Tagging* paragraph of the module docstring
			# and _PILLAR_LID_TOP_FOR_VOLUME).
			lid_top_marker = _PILLAR_LID_TOP_FOR_VOLUME[pillar_marker]
			lid_px_min = min(xs) - eff_radius - eps
			lid_px_max = max(xs) + eff_radius + eps
			lid_py_min = min(ys) - eff_radius - eps
			lid_py_max = max(ys) + eff_radius + eps
			localized_ids.append(
				Tagger(
					lid_top_marker,
					2,
					InBoundingBox(
						lid_px_min,
						lid_py_min,
						eff_top_z - eps,
						lid_px_max,
						lid_py_max,
						eff_top_z + eps,
					),
				)
			)

			# Lateral (gel/pillar interface) surface: whatever 2D entities remain in this
			# pillar's own padded bounding box once its base and lid-top faces (both flat,
			# thin-slab queries above) have already claimed theirs -- the curved shaft wall,
			# plus (when create_lids is True) the flat shaft/lid shoulder annulus, which is
			# not separately claimed by anything and is folded in here as part of the
			# pillar's own "side" (see _SIDE_PILLARS_FOR_VOLUME's own docstring).
			side_marker = _SIDE_PILLARS_FOR_VOLUME[pillar_marker]
			localized_ids.append(
				Tagger(
					side_marker,
					2,
					InBoundingBoxExcludingClaimed(
						px_min, py_min, self.pillar_base_z - eps, px_max, py_max, eff_top_z + eps
					),
				)
			)

			# Gel patch: whatever remains of this patch's own bounding box
			# once the pillar taggers above have claimed theirs.
			gel_ids.append(
				Tagger(
					gel_marker,
					3,
					InBoundingBoxExcludingClaimed(
						x0 - eps, -eps, -eps, x1 + eps, self.width_y + eps, self.gel_thickness_z + eps
					),
				)
			)

		# Gel envelope faces: the six outer faces of the assembled 3-patch rectangular
		# box, each queried once across all three patches (not per-patch), claimed by
		# exclusion so PILLAR_LID_TOP_* (coincident with TOP_GEL only when create_lids is
		# False -- see the *Pillars* paragraph of the module docstring) is correctly excluded. No
		# exclusion is strictly required for the other five (pillar footprints never
		# reach the lateral x/y envelope, and nothing else is tagged at z=0), but
		# InBoundingBoxExcludingClaimed is used uniformly here for robustness/consistency.
		lx = self.total_length_x
		w = self.width_y
		t = self.gel_thickness_z
		envelope_ids: List[Tagger] = [
			Tagger(
				MicrotissuePillarsMarker.LEFT_GEL,
				2,
				InBoundingBoxExcludingClaimed(-eps, -eps, -eps, eps, w + eps, t + eps),
			),
			Tagger(
				MicrotissuePillarsMarker.RIGHT_GEL,
				2,
				InBoundingBoxExcludingClaimed(lx - eps, -eps, -eps, lx + eps, w + eps, t + eps),
			),
			Tagger(
				MicrotissuePillarsMarker.FRONT_GEL,
				2,
				InBoundingBoxExcludingClaimed(-eps, -eps, -eps, lx + eps, eps, t + eps),
			),
			Tagger(
				MicrotissuePillarsMarker.BACK_GEL,
				2,
				InBoundingBoxExcludingClaimed(-eps, w - eps, -eps, lx + eps, w + eps, t + eps),
			),
			Tagger(
				MicrotissuePillarsMarker.TOP_GEL,
				2,
				InBoundingBoxExcludingClaimed(-eps, -eps, t - eps, lx + eps, w + eps, t + eps),
			),
			Tagger(
				MicrotissuePillarsMarker.BOTTOM_GEL,
				2,
				InBoundingBoxExcludingClaimed(-eps, -eps, -eps, lx + eps, w + eps, eps),
			),
		]

		return localized_ids + envelope_ids + gel_ids

	@property
	def ref_lengths(self) -> Tuple[float, float, float]:
		r"""Return ``(L_x, W, h_p)``; :math:`h_p` is the z-extent of the assembly."""
		return (self.total_length_x, self.width_y, self.pillar_height)


class MicrotissuePillarsMeshGenerator(MeshGenerator):
	r"""Mesh a :class:`MicrotissuePillarsGeometry` (OCC cut and fragment, conformal interfaces)."""

	geometry: MicrotissuePillarsGeometry

	def initialize(self) -> None:
		r"""Build the patches with their through-holes and the 12 pillars, then fragment all 15 solids.

		Each pillar (shaft fused with its lid) is cut from its patch box with ``removeTool=False`` so it survives as its
		own volume.
		"""
		geom = self.geometry
		patch_pillars = geom.patch_pillar_centers()

		final_patch_tags: List[int] = []
		pillar_tags: List[int] = []

		for gel_marker, (x0, x1) in geom.patch_x_bounds().items():
			patch_box = gmsh.model.occ.addBox(x0, 0.0, 0.0, x1 - x0, geom.width_y, geom.gel_thickness_z)

			for x, y in patch_pillars[gel_marker]:
				shaft = gmsh.model.occ.addCylinder(
					x, y, geom.pillar_base_z, 0.0, 0.0, geom.shaft_height, geom.pillar_radius
				)
				if geom.create_lids:
					lid = gmsh.model.occ.addCylinder(
						x,
						y,
						geom.gel_thickness_z,
						0.0,
						0.0,
						geom.lid_thickness,
						geom.pillar_lid_radius,
					)
					pillar_fused, _ = gmsh.model.occ.fuse([(3, shaft)], [(3, lid)], removeObject=True, removeTool=True)
					pillar_tag = pillar_fused[0][1]
				else:
					pillar_tag = shaft

				after_cut, _ = gmsh.model.occ.cut(
					[(3, patch_box)], [(3, pillar_tag)], removeObject=True, removeTool=False
				)
				patch_box = after_cut[0][1]

				pillar_tags.append(pillar_tag)

			final_patch_tags.append(patch_box)

		all_dimtags = [(3, tag) for tag in final_patch_tags + pillar_tags]
		gmsh.model.occ.fragment(all_dimtags[:1], all_dimtags[1:], removeObject=True, removeTool=True)
