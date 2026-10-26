r"""Three-patch micropillar-constrained microtissue geometry and mesh generation.

This module builds the constrained-microtissue geometry used to reproduce the
biaxial-to-uniaxial micropillar release experiment of Mostert et al. (2026),
*Restoration of structural organization in engineered cardiac microtissues is
promoted by cardiomyocyte beating*, Commun Biol,
https://doi.org/10.1038/s42003-026-10121-2 (see the Supplementary Information,
Fig. S3, for the finite element schematic this geometry mirrors).

1. Geometric layout
--------------------
The gel slab is built as three axis-aligned rectangular patches concatenated
along :math:`x`:

.. math::

    \Omega_{gel} = \Omega_{side,-} \cup \Omega_{core} \cup \Omega_{side,+}

with :math:`\Omega_{side,-} = [0, L_{side}] \times [0, W] \times [0, T]`,
:math:`\Omega_{core} = [L_{side}, L_{side} + L_{core}] \times [0, W] \times [0, T]`
and :math:`\Omega_{side,+} = [L_{side} + L_{core}, 2 L_{side} + L_{core}]
\times [0, W] \times [0, T]`, where :math:`L_{side}` is
:attr:`MicrotissuePillarsGeometry.side_length_x`, :math:`L_{core}` is
:attr:`MicrotissuePillarsGeometry.core_length_x`, :math:`W` is
:attr:`MicrotissuePillarsGeometry.width_y` and :math:`T` is
:attr:`MicrotissuePillarsGeometry.gel_thickness_z`.

Each patch is supported by four cylindrical micropillars, inset by a margin
:math:`m` = :attr:`MicrotissuePillarsGeometry.pillar_edge_margin` from every
outer edge of the assembled 3-patch rectangle :math:`[0, L_x] \times [0, W]`
(never from a patch's own, possibly interior, boundary), reproducing the
paper's 12-pillar (4 corner + 8 edge-post) biaxial layout (Suppl. Fig. S3B-C).
Along any one edge, the 4 posts on it (2 corners + 2 edge-posts) are spaced
**evenly**: writing :math:`s = (L - 2m) / 3` for the equal spacing along an
edge of length :math:`L` (:math:`L_x` for the front/back edges, :math:`W` for
the left/right edges), the four points along that edge sit at
:math:`m,\ m+s,\ m+2s,\ L-m` -- by construction :math:`m + 2s = L - m - s`,
so all three gaps equal :math:`s`:

.. math::

    \text{corners:}\quad (m, m),\ (m, W-m),\ (L_x - m, m),\ (L_x - m, W - m)

.. math::

    \text{front/back edges:}\quad (m + s_x, m),\ (L_x - m - s_x, m),\
    (m + s_x, W - m),\ (L_x - m - s_x, W - m), \quad s_x = (L_x - 2m)/3

.. math::

    \text{left/right edges:}\quad (m, m + s_y),\ (m, W - m - s_y),\
    (L_x - m, m + s_y),\ (L_x - m, W - m - s_y), \quad s_y = (W - 2m)/3

where :math:`L_x` is :attr:`MicrotissuePillarsGeometry.total_length_x`. Each
of the three patches ends up owning exactly 4 of these 12 points: the two
corner and two own-edge points at :math:`x = m` belong to ``GEL_SIDE_LEFT``,
those at :math:`x = L_x - m` belong to ``GEL_SIDE_RIGHT``, and the four
front/back mid-edge points at :math:`x \in \{m + s_x, L_x - m - s_x\}`
belong to ``GEL_CORE`` (validated, in
:meth:`MicrotissuePillarsGeometry.__post_init__`, to fall strictly inside
``GEL_CORE``'s own :math:`x`-extent with clearance to spare for the lid's own
footprint -- see :attr:`MicrotissuePillarsGeometry.pillar_lid_radius`
below). This mirrors the paper's own quarter-symmetry FE model (Suppl. Fig.
S3B), which decomposes the gel into a **core** region carrying the pillar
row that survives the release (the retained, uniaxial-constraint axis) and
two **side** regions each carrying a pillar row that is released when going
from the biaxially constrained ("BMT") to the uniaxially constrained
("BUMT") configuration.



2. Micropillars: through-holes with an anchoring lid
--------------------------------------------------------
Each micropillar is a **mushroom-shaped** rigid support that passes fully
through the gel thickness, matching the manuscript's own description
(a cylindrical post of diameter :math:`2 r_p` = 75 :math:`\mu m` and length
:math:`h_p` = 200 :math:`\mu m`, capped with a disc-shaped lid of diameter
:math:`2 r_l` = 125 :math:`\mu m` "to avoid tissue detachment") and the finite
element schematic (Suppl. Fig. S3C-E), where each pillar's lid is the only
part visible from the gel's top face:

.. math::

    z \in [z_{base}, z_{base} + h_p - t_l]: \quad \text{shaft, radius } r_p

.. math::

    z \in [z_{base} + h_p - t_l, z_{base} + h_p]: \quad \text{lid, radius } r_l > r_p

where :math:`z_{base} = T - h_p` is the pillar's clamped base (the
``PILLAR_BASE_*`` boundary, where the Dirichlet clamp to the rigid support is
applied) and :math:`t_l` is :attr:`MicrotissuePillarsGeometry.lid_thickness`.
Since :math:`h_p > T` (the shaft is longer than the gel is thick, validated in
:meth:`MicrotissuePillarsGeometry.__post_init__`), :math:`z_{base} < 0`: the
pillar protrudes :math:`h_p - T` below the gel's own bottom face
(:math:`z = 0`) as the free-standing, compliant support leg that actually
bends under tissue traction, while the lid's top face sits flush with the
gel's top face at :math:`z = T` — exactly the "small circles on the gel's top
surface" appearance of Suppl. Fig. S3C. Each pillar is cut directly from its
patch's gel box as a plain through-hole: there is no separate geometric
buffer volume around it (see the note below on why not).

.. note::
    **Unconfirmed placeholder: lid thickness.** The manuscript gives the
    lid's *diameter* but not its thickness along :math:`z`; :attr:`
    MicrotissuePillarsGeometry.lid_thickness` is a geometric placeholder
    (thin relative to :math:`h_p`).


3. Physical group tagging
--------------------------
Because every volume (gel patch, pillar) is built as a genuine, disjoint OCC
solid (mutually touching, never overlapping) and then run through a single
:func:`gmsh.model.occ.fragment` call, they remain distinct, independently
taggable volumes while sharing conformal mesh nodes at every interface — the
property the "Stage A to Stage B" solution-transfer step depends on.

Since a gel patch's own bounding box coincides with the *entire* original
patch box (removing four small pillar holes from a box does not change its
outer extent), it cannot be distinguished from its own pillar volumes by an
axis-aligned bounding-box query alone. :attr:`MicrotissuePillarsGeometry.identifiers`
tags each ``GEL_*`` marker with
:class:`~fenicsoft.mesh_geometries.mesh_geometries.InBoundingBoxExcludingClaimed`
— a plain "rest of the patch's own bounding box, minus whatever an
earlier-listed Tagger already claimed" query — which requires the pillar and
pillar-base Taggers to be listed *before* any ``GEL_*`` Tagger in the
sequence :attr:`identifiers` returns (see that property's own implementation
for the exact ordering). The pillar volumes, being small and localized, are
tagged by an ordinary padded bounding box instead.

The gel's top face (``GEL_TOP`` in earlier versions of this module) is
**no longer tagged**: it served only as the target of a placeholder surface
pressure load, since removed in favor of cell-contraction-driven loading (see
``demos/.../playground_biaxial.py``'s module docstring), and a naive
z-slice bounding-box query for it would ambiguously also match the twelve
lid-top faces (flush with the gel's top face at the same :math:`z = T`),
which genuinely belong to the ``PILLAR_*`` volumes, not the gel. Rather than
introduce a new exclusion-aware identifier for a marker with no remaining
use, it is simply dropped; the corresponding facets are left untagged
(physical id 0), which is harmless since no operator or constraint targets
them.

The twelve lid-top faces themselves (:math:`z = T`, footprint padded by
:attr:`MicrotissuePillarsGeometry.pillar_lid_radius`) *are* tagged, grouped
by patch into ``PILLAR_LID_TOP_SIDE_LEFT``/``PILLAR_LID_TOP_CORE``/
``PILLAR_LID_TOP_SIDE_RIGHT`` -- not for any BC or constraint (unlike
``PILLAR_BASE_*``), but purely as a local mesh-refinement target: a
disc-shaped lid this thin (see :attr:`MicrotissuePillarsGeometry.lid_thickness`)
needs several element layers through its own thickness to avoid degenerate
tetrahedra, which would be prohibitively expensive to enforce with a small
*global* element size over the whole gel. Instead,
``demos/.../playground_biaxial.py``'s :func:`build_mesh` attaches a
:class:`~fenicsoft.mesh_geometries.mesh_geometries.RefinementZone` to each of
these three markers, so the mesh only refines down near each pillar's lid
and relaxes back to the coarser global size a short distance away (see that
function's own implementation for the exact distance/size parameters).

Each pillar's own **lateral surface** -- the curved shaft wall, plus (when
``create_lids`` is True) the flat shoulder annulus where the shaft meets its
wider lid -- is tagged by patch into ``SIDE_PILLARS_LEFT``/``SIDE_PILLARS_CORE``/
``SIDE_PILLARS_RIGHT``: this is the genuine gel/pillar *interface*, the
target of a poromechanics ``Phi_c = 0`` Dirichlet BC in porous extensions of
the demo (cells cannot cross into the rigid, impermeable pillar). It is
tagged the same way as the ``GEL_*`` volumes -- by exclusion over the
pillar's own padded bounding box, once ``PILLAR_BASE_*``/``PILLAR_LID_TOP_*``
have already claimed their own flat end-cap faces from within that same box
-- since an axis-aligned bounding-box query cannot otherwise distinguish a
cylinder's curved lateral face from its flat end caps (they share
essentially the same 3D extent).

Finally, the six outer faces of the assembled 3-patch rectangular box are
tagged as ``LEFT_GEL``/``RIGHT_GEL`` (:math:`x=0`/:math:`x=L_x`),
``FRONT_GEL``/``BACK_GEL`` (:math:`y=0`/:math:`y=W`), and
``TOP_GEL``/``BOTTOM_GEL`` (:math:`z=T`/:math:`z=0`) -- the gel's own *free*
exterior boundary. Each is a single marker spanning every patch that reaches that
plane (all three for ``FRONT_GEL``/``BACK_GEL``/``TOP_GEL``/``BOTTOM_GEL``;
only ``GEL_SIDE_LEFT``/``GEL_SIDE_RIGHT`` respectively for
``LEFT_GEL``/``RIGHT_GEL``, since the two side patches are the only ones that
reach :math:`x=0`/:math:`x=L_x`). No pillar footprint ever reaches the four
lateral planes (validated in :meth:`MicrotissuePillarsGeometry.__post_init__`:
``pillar_edge_margin`` exceeds ``pillar_lid_radius``), and none reaches
:math:`z=0` either (a pillar shaft's own bounding box always spans well past
that plane, so it never sits *within* a thin bounding-box slice there); only
``TOP_GEL`` needs the exclusion (``InBoundingBoxExcludingClaimed``) to matter
in practice, for the ``create_lids=False`` case where a lid's own top cap
sits exactly at :math:`z=T`, coincident with the gel top.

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
	r"""Represent volume and boundary markers for the 3-patch microtissue geometry.

	Attributes:
	    GEL_SIDE_LEFT: Gel volume of the patch nearest :math:`x = 0` (released
	        in Stage B), excluding its own four pillar holes.
	    GEL_CORE: Gel volume of the central patch (kept in Stage B), excluding
	        its own four pillar holes.
	    GEL_SIDE_RIGHT: Gel volume of the patch nearest :math:`x = x_{max}`
	        (released in Stage B), excluding its own four pillar holes.
	    PILLAR_SIDE_LEFT: Volume (shaft + anchoring lid) of the four micropillars
	        supporting the ``GEL_SIDE_LEFT`` patch.
	    PILLAR_CORE: Volume of the four micropillars supporting ``GEL_CORE``.
	    PILLAR_SIDE_RIGHT: Volume of the four micropillars supporting ``GEL_SIDE_RIGHT``.
	    PILLAR_BASE_SIDE_LEFT: Bottom (:math:`z = T - h_p`) faces of the ``PILLAR_SIDE_LEFT``
	        micropillars -- where the Dirichlet clamp to the rigid support is applied.
	    PILLAR_BASE_CORE: Bottom faces of the ``PILLAR_CORE`` micropillars.
	    PILLAR_BASE_SIDE_RIGHT: Bottom faces of the ``PILLAR_SIDE_RIGHT`` micropillars.
	    PILLAR_LID_TOP_SIDE_LEFT: Top (:math:`z = T`) faces of the ``PILLAR_SIDE_LEFT``
	        micropillars' lids -- flush with the gel's own top face, used only as a
	        local mesh-refinement target (see
	        :class:`~fenicsoft.mesh_geometries.mesh_geometries.RefinementZone`), not for
	        any BC or constraint.
	    PILLAR_LID_TOP_CORE: Top faces of the ``PILLAR_CORE`` micropillars' lids.
	    PILLAR_LID_TOP_SIDE_RIGHT: Top faces of the ``PILLAR_SIDE_RIGHT`` micropillars' lids.
	    SIDE_PILLARS_LEFT: Lateral (curved shaft, plus the shaft/lid shoulder
	        annulus when ``create_lids`` is True) surface of the ``PILLAR_SIDE_LEFT``
	        micropillars -- i.e. the pillar's own boundary minus its base and lid-top
	        faces. This is the gel/pillar *interface* wherever a pillar's shaft
	        (radius ``pillar_radius``) passes through the gel slab, for
	        :math:`0 \le z \le T`; tagged by exclusion over the same padded
	        bounding box as ``PILLAR_SIDE_LEFT``'s own volume, once
	        ``PILLAR_BASE_SIDE_LEFT``/``PILLAR_LID_TOP_SIDE_LEFT`` have already
	        claimed their own (flat) faces.
	    SIDE_PILLARS_CORE: Lateral surface of the ``PILLAR_CORE`` micropillars.
	    SIDE_PILLARS_RIGHT: Lateral surface of the ``PILLAR_SIDE_RIGHT`` micropillars.
	    LEFT_GEL: The gel's own exterior face at :math:`x = 0` (only
	        ``GEL_SIDE_LEFT`` reaches this plane; pillar footprints never do, see
	        the module docstring, section 1).
	    RIGHT_GEL: The gel's own exterior face at :math:`x = L_x` (``total_length_x``;
	        only ``GEL_SIDE_RIGHT`` reaches this plane).
	    FRONT_GEL: The gel's own exterior face at :math:`y = 0`, across all three
	        patches (this module's own "front" convention, matching
	        :meth:`MicrotissuePillarsGeometry.pillar_centers`'s own front/back
	        terminology).
	    BACK_GEL: The gel's own exterior face at :math:`y = W` (``width_y``),
	        across all three patches.
	    TOP_GEL: The gel's own exterior face at :math:`z = T` (``gel_thickness_z``),
	        across all three patches, excluding every ``PILLAR_LID_TOP_*`` footprint
	        (relevant only when ``create_lids`` is False -- see the module docstring,
	        section 2 -- since a lid's own exterior cap otherwise sits strictly above
	        this plane).
	    BOTTOM_GEL: The gel's own exterior face at :math:`z = 0`, across all three
	        patches, excluding every pillar-shaft footprint there (the hole each
	        pillar passes through).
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
"""Maps each pillar volume marker to the boundary marker of its lid's top (z = T) faces.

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
	r"""Define the dimensions, pillar layout and identifiers for the 3-patch microtissue.

	Args:
	    side_length_x (float): Extent along :math:`x` of each of the two side patches
	        (``GEL_SIDE_LEFT``, ``GEL_SIDE_RIGHT``) — the patches discarded in Stage B.
	    core_length_x (float): Extent along :math:`x` of the central patch (``GEL_CORE``)
	        — the patch kept in Stage B.
	    width_y (float): Extent along :math:`y` of all three patches.
	    gel_thickness_z (float): Extent along :math:`z` (thickness) of the gel slab, :math:`T`.
	    pillar_radius (float): Shaft radius :math:`r_p` of each micropillar.
	    pillar_lid_radius (float): Radius :math:`r_l` of each micropillar's
	        anchoring disc lid, embedded flush with the gel's top face.
	        Must be strictly greater than ``pillar_radius``.
	    lid_thickness (float): Thickness :math:`t_l` (along :math:`z`) of the
	        disc lid. Must be strictly less than ``pillar_height``.
	    pillar_height (float): Total length :math:`h_p` of each micropillar
	        (shaft + lid), measured from its clamped base up to the gel's top
	        face. Must be strictly greater than ``gel_thickness_z`` (so the
	        pillar has a nonzero free length below the gel, the compliant
	        support leg) and strictly greater than ``lid_thickness``.
	    pillar_edge_margin (float): Inset distance :math:`m` from every outer
	        edge of the assembled 3-patch rectangle (:math:`x \in \{0, L_x\}`
	        and :math:`y \in \{0, W\}`) to the nearest pillar center --
	        shared by all 12 pillars (corners and edge posts alike). Must be
	        strictly greater than ``pillar_lid_radius`` (so every lid stays
	        within :math:`[0, W]` along :math:`y`, and the two side patches'
	        own lids stay within their own :math:`x`-extent) and strictly less
	        than ``width_y / 2`` (so the two edge rows on a given side remain
	        distinct).
	    epsilon (float): Tolerance used to pad the bounding boxes used for
	        physical-group tagging (see :attr:`identifiers`), in the same length
	        unit as the other dimensions. Defaults to ``1e-6``. Must safely
	        exceed GMSH/OCC's own internal geometric tolerance: confirmed
	        against a real Gmsh run that ``gmsh.model.occ.getBoundingBox``
	        reports boolean-cut (non-primitive) shapes' extents enlarged by
	        roughly that tolerance (empirically ~1e-7 m here) relative to
	        their exact analytic extent, so a padding of the *same* order of
	        magnitude (a previous default, ``1e-7``) could be entirely
	        cancelled out, leaving :func:`gmsh.model.occ.getEntitiesInBoundingBox`
	        unable to confirm containment and raising "Couldn't match the
	        identifier".
	    create_lids (bool): Create the lids or not. Deafults to True.

	Raises:
	    ValueError: If any length is not strictly positive, if ``pillar_edge_margin``
	        is not in :math:`(0, W/2)`, if the pillar radii are not strictly
	        increasing (``pillar_radius < pillar_lid_radius``), if
	        ``pillar_height`` does not exceed both ``gel_thickness_z`` and
	        ``lid_thickness``, if ``pillar_lid_radius`` is not strictly less
	        than ``pillar_edge_margin``, if ``GEL_CORE``'s own front/back
	        pillar lids would not fall strictly inside ``GEL_CORE``'s own
	        :math:`x`-extent, if the side patches' own pillar lids would not
	        stay within their own :math:`x`-extent, or if any two pillars
	        within the same patch sit closer together than
	        ``2 * pillar_lid_radius`` (their lids would overlap).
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
		"""Validate the geometry parameters upon initialization."""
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

		if self.pillar_height <= self.gel_thickness_z:
			raise ValueError(
				f"'pillar_height' ({self.pillar_height}) must be strictly greater than "
				f"'gel_thickness_z' ({self.gel_thickness_z}) so the pillar has a nonzero free "
				"length below the gel (the compliant support leg)."
			)

		if self.pillar_height <= self.lid_thickness:
			raise ValueError(
				f"'pillar_height' ({self.pillar_height}) must be strictly greater than "
				f"'lid_thickness' ({self.lid_thickness}) so the shaft has a positive length."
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
		"""Total extent along :math:`x` of the assembled 3-patch gel slab."""
		return 2.0 * self.side_length_x + self.core_length_x

	@property
	def shaft_height(self) -> float:
		"""Length of each pillar's cylindrical shaft, excluding its lid: :math:`h_p - t_l`."""
		if self.create_lids:
			return self.pillar_height - self.lid_thickness
		return self.pillar_height

	@property
	def pillar_base_z(self) -> float:
		"""The :math:`z` coordinate of each pillar's clamped base: :math:`T - h_p`."""
		return self.gel_thickness_z - self.shaft_height

	def patch_x_bounds(self) -> Dict[MicrotissuePillarsMarker, Tuple[float, float]]:
		"""Return the :math:`(x_{min}, x_{max})` extent of each gel patch.

		Returns:
		    Dict[MicrotissuePillarsMarker, Tuple[float, float]]: Ordered mapping
		    (``GEL_SIDE_LEFT``, ``GEL_CORE``, ``GEL_SIDE_RIGHT``) to their
		    :math:`x`-bounds, concatenated left to right with no gap or overlap.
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
		r"""Return the :math:`(x, y)` center and target volume marker of every pillar.

		Each of the three patches is supported by exactly four pillars (12
		total), reproducing the paper's 4-corner + 8-edge-post biaxial layout,
		with all four posts along any one edge **evenly spaced** (see the
		module docstring, section 1, for the full derivation):
		``GEL_SIDE_LEFT`` owns the two domain corners and two own-edge
		midpoints at :math:`x = m`, ``GEL_SIDE_RIGHT`` owns the analogous
		four points at :math:`x = L_x - m`, and ``GEL_CORE`` owns the four
		front/back mid-edge points at :math:`x \in \{m + s_x, L_x - m - s_x\}`,
		:math:`s_x = (L_x - 2m) / 3`.

		Returns:
		    List[Tuple[float, float, MicrotissuePillarsMarker]]: One entry per
		    pillar (12 total), giving its :math:`(x, y)` center and the volume
		    marker it should be tagged with.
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
		"""Return each gel patch's own four pillar :math:`(x, y)` centers.

		The same information as :meth:`pillar_centers`, regrouped by gel-patch
		marker instead of pillar-volume marker -- the shape
		:meth:`MicrotissuePillarsMeshGenerator.initialize` needs to iterate
		"for each patch, for each of its own pillars".

		Returns:
		    Dict[MicrotissuePillarsMarker, List[Tuple[float, float]]]: Mapping
		    from ``GEL_SIDE_LEFT``/``GEL_CORE``/``GEL_SIDE_RIGHT`` to a
		    length-4 list of :math:`(x, y)` pillar centers.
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
		"""Return the mapping of markers to geometric identifiers.

		The pillar-volume, pillar-base, pillar-lid-top and pillar-side taggers
		(localized, padded-bounding-box queries) are returned first, followed by
		the six gel-envelope face taggers and then the three gel-patch volume
		taggers (all ``InBoundingBoxExcludingClaimed`` queries). This ordering is
		required: ``InBoundingBoxExcludingClaimed`` only excludes entities claimed
		by *earlier*-listed taggers, so every localized (pillar-related) tagger
		must precede both the envelope-face and the gel-patch taggers for its
		exclusion to take effect.

		Returns:
		    Sequence[Tagger]: Volume taggers for the three pillar groups (by padded
		    bounding box); boundary taggers for the three pillar-base groups
		    (Dirichlet clamp target), the three pillar-lid-top groups (local
		    mesh-refinement target only), and the three pillar-side groups (the
		    gel/pillar interface, by exclusion over each pillar's own box); the six
		    gel-envelope face taggers (also by exclusion, over the assembled
		    3-patch box's own six outer planes); and finally the three gel-patch
		    volume taggers (by exclusion from what every earlier tagger already
		    claimed).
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

			# Lid top face (z = T), footprint padded by the *lid* radius (not the
			# shaft radius): a purely local mesh-refinement target, never a BC or
			# constraint (see the module docstring, section 2, and _PILLAR_LID_TOP_FOR_VOLUME).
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
		# False -- see the module docstring, section 2) is correctly excluded. No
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
		"""Return the reference lengths for relative tolerance calculations.

		Returns:
		    Tuple[float, float, float]: (total length along x, width along y,
		    total pillar length along z -- which equals the full assembly's
		    z-extent, since the gel is nested within each pillar's z-span).
		"""
		return (self.total_length_x, self.width_y, self.pillar_height)


class MicrotissuePillarsMeshGenerator(MeshGenerator):
	"""Generate the conformal 3-patch gel + micropillar mesh via GMSH/OCC.

	Every volume (the three gel patches and the twelve -- fused shaft+lid --
	pillars) is built as a mutually touching, never-overlapping OCC solid,
	then fused into a single conformal mesh with :func:`gmsh.model.occ.fragment`,
	so every interface shares mesh nodes while the volumes remain
	independently taggable (see :class:`MicrotissuePillarsMarker`).

	Attributes:
	    geometry (MicrotissuePillarsGeometry): The microtissue geometry to mesh.
	"""

	geometry: MicrotissuePillarsGeometry

	def initialize(self) -> None:
		r"""Build the 3-patch gel slab and its through-pillars.

		For each gel patch, and for each of its four pillars in turn: build
		the pillar's solid (shaft cylinder fused with its wider lid cylinder)
		-- this becomes the final ``PILLAR_*`` volume -- then cut it directly
		from the patch box, keeping the pillar itself alive
		(``removeTool=False``) since it must survive as its own, independently
		tagged volume. After all four pillars of a patch are processed this
		way, the patch box has become the final ``GEL_*`` volume.

		All resulting volumes (3 gel patches + 12 pillars = 15 raw OCC solids,
		tagged into 6 distinct volume markers) are then fragmented together in
		one call so every touching interface becomes mesh-conformal.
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
