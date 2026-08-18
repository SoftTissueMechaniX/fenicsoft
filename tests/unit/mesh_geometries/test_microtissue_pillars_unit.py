"""Unit tests for the 3-patch microtissue-pillars geometry definition.

This module validates the pure-Python patch/pillar layout calculations
(:meth:`MicrotissuePillarsGeometry.patch_x_bounds`,
:meth:`MicrotissuePillarsGeometry.pillar_centers`,
:meth:`MicrotissuePillarsGeometry.patch_pillar_centers`, :attr:`identifiers`,
:attr:`ref_lengths`), the dataclass validation guarding against
degenerate/overlapping pillar layouts, and the full Gmsh/OCC boolean
pipeline (physical group counts and conformal-volume conservation) for the
12-pillar (4 corner + 8 edge-post), evenly-spaced, through-pillar design
(no separate quiescent-buffer subdomain -- see the module docstring,
section 2, for why cell exclusion near pillars is now a material-layer
concern, not a geometric one), mirroring the conventions of
``test_box_unit.py`` and ``test_cube_minus_cylinder_unit.py``.

.. warning::
    This module's ``gmsh``-executing tests (:func:`test_mesh_generation_flow`,
    :func:`test_conformal_fragmentation_preserves_volume`) have not yet been
    run against a real Gmsh installation (unavailable in the sandbox this
    module was written in -- see ``ISSUE_64_description.md``). A prior,
    quiescent-buffer-based version of this geometry *was* run for real and
    surfaced two genuine GMSH/OCC bugs (a ``copy()``-triggered tag-binding
    failure, and an ``epsilon``-vs-OCC-tolerance tagging failure), both
    fixed and documented in ``ISSUE_64_description.md`` -- but the
    subsequent simplification (dropping the quiescent buffer, fixing the
    pillar spacing) has not itself been re-run yet. Run these tests first,
    in isolation, in the devcontainer before trusting the rest of the
    microtissue pipeline against the new geometry.
"""

import math
from pathlib import Path

import gmsh
import pytest

from fenicsoft.mesh_geometries.mesh_geometries import InBoundingBoxExcludingClaimed, MeshOptions
from fenicsoft.mesh_geometries.microtissue_pillars import (
	MicrotissuePillarsGeometry,
	MicrotissuePillarsMarker,
	MicrotissuePillarsMeshGenerator,
)

SIDE = 200e-6
CORE = 475e-6
WIDTH = 875e-6
THICKNESS = 100e-6
PILLAR_RADIUS = 37.5e-6
PILLAR_LID_RADIUS = 62.5e-6
LID_THICKNESS = 20e-6
PILLAR_HEIGHT = 200e-6
PILLAR_EDGE_MARGIN = 110e-6


def _kwargs(**overrides) -> dict:
	"""Build a full set of constructor kwargs, with optional per-field overrides."""
	kwargs = dict(
		side_length_x=SIDE,
		core_length_x=CORE,
		width_y=WIDTH,
		gel_thickness_z=THICKNESS,
		pillar_radius=PILLAR_RADIUS,
		pillar_lid_radius=PILLAR_LID_RADIUS,
		lid_thickness=LID_THICKNESS,
		pillar_height=PILLAR_HEIGHT,
		pillar_edge_margin=PILLAR_EDGE_MARGIN,
	)
	kwargs.update(overrides)
	return kwargs


@pytest.fixture
def sample_geom() -> MicrotissuePillarsGeometry:
	"""Create a sample geometry sized after the paper's confirmed BMT footprint and pillar dimensions."""
	return MicrotissuePillarsGeometry(**_kwargs())


def test_geometry_dimensions_and_ref_lengths(sample_geom: MicrotissuePillarsGeometry) -> None:
	"""Verify dimensions, total length, derived z-quantities and reference lengths."""
	assert sample_geom.side_length_x == SIDE
	assert sample_geom.core_length_x == CORE
	assert sample_geom.width_y == WIDTH
	assert sample_geom.gel_thickness_z == THICKNESS
	assert sample_geom.total_length_x == pytest.approx(2 * SIDE + CORE)
	assert sample_geom.shaft_height == pytest.approx(PILLAR_HEIGHT - LID_THICKNESS)
	assert sample_geom.pillar_base_z == pytest.approx(THICKNESS - PILLAR_HEIGHT)
	# The gel is nested within each pillar's z-span (pillar_height > gel_thickness_z),
	# so the assembly's total z-extent equals pillar_height exactly.
	assert sample_geom.ref_lengths == (
		pytest.approx(2 * SIDE + CORE),
		pytest.approx(WIDTH),
		pytest.approx(PILLAR_HEIGHT),
	)


def test_patch_x_bounds_are_contiguous_and_ordered(sample_geom: MicrotissuePillarsGeometry) -> None:
	"""Verify the three gel patches are concatenated left-to-right with no gap or overlap."""
	bounds = sample_geom.patch_x_bounds()

	left = bounds[MicrotissuePillarsMarker.GEL_SIDE_LEFT]
	core = bounds[MicrotissuePillarsMarker.GEL_CORE]
	right = bounds[MicrotissuePillarsMarker.GEL_SIDE_RIGHT]

	assert left == (0.0, SIDE)
	assert core == (SIDE, SIDE + CORE)
	assert right == (SIDE + CORE, 2 * SIDE + CORE)

	assert left[1] == core[0]
	assert core[1] == right[0]
	assert right[1] == sample_geom.total_length_x


def test_pillar_centers_layout(sample_geom: MicrotissuePillarsGeometry) -> None:
	"""Verify the 12-pillar (4 corner + 8 edge-post) layout, evenly spaced along every edge."""
	centers = sample_geom.pillar_centers()
	assert len(centers) == 12

	by_marker: dict = {}
	for x, y, marker in centers:
		by_marker.setdefault(marker, []).append((x, y))

	assert set(by_marker) == {
		MicrotissuePillarsMarker.PILLAR_SIDE_LEFT,
		MicrotissuePillarsMarker.PILLAR_CORE,
		MicrotissuePillarsMarker.PILLAR_SIDE_RIGHT,
	}

	lx = sample_geom.total_length_x
	m = PILLAR_EDGE_MARGIN
	s = (lx - 2.0 * m) / 3.0  # WIDTH == total_length_x for these dimensions, so s_x == s_y.

	expected = {
		MicrotissuePillarsMarker.PILLAR_SIDE_LEFT: sorted([(m, m), (m, WIDTH - m), (m, m + s), (m, WIDTH - m - s)]),
		MicrotissuePillarsMarker.PILLAR_SIDE_RIGHT: sorted(
			[(lx - m, m), (lx - m, WIDTH - m), (lx - m, m + s), (lx - m, WIDTH - m - s)]
		),
		MicrotissuePillarsMarker.PILLAR_CORE: sorted(
			[(m + s, m), (lx - m - s, m), (m + s, WIDTH - m), (lx - m - s, WIDTH - m)]
		),
	}

	for marker, expected_points in expected.items():
		got_points = sorted(by_marker[marker])
		assert len(got_points) == 4
		for got, exp in zip(got_points, expected_points):
			assert got == pytest.approx(exp)


def test_pillar_centers_are_evenly_spaced_along_each_edge(sample_geom: MicrotissuePillarsGeometry) -> None:
	"""Verify the 4 posts along any one edge are equally spaced (the bug fixed this session)."""
	m = PILLAR_EDGE_MARGIN

	# Front edge (y = m): x in {m, m+s, Lx-m-s, Lx-m}.
	front_xs = sorted(x for x, y, _ in sample_geom.pillar_centers() if y == pytest.approx(m))
	assert len(front_xs) == 4
	gaps = [b - a for a, b in zip(front_xs, front_xs[1:])]
	assert gaps[0] == pytest.approx(gaps[1])
	assert gaps[1] == pytest.approx(gaps[2])

	# Left edge (x = m): y in {m, m+s, W-m-s, W-m}.
	left_ys = sorted(y for x, y, _ in sample_geom.pillar_centers() if x == pytest.approx(m))
	assert len(left_ys) == 4
	gaps_y = [b - a for a, b in zip(left_ys, left_ys[1:])]
	assert gaps_y[0] == pytest.approx(gaps_y[1])
	assert gaps_y[1] == pytest.approx(gaps_y[2])


def test_patch_pillar_centers_groups_by_gel_marker(sample_geom: MicrotissuePillarsGeometry) -> None:
	"""Verify patch_pillar_centers regroups the same 12 pillars by gel-patch marker."""
	grouped = sample_geom.patch_pillar_centers()

	assert set(grouped) == {
		MicrotissuePillarsMarker.GEL_SIDE_LEFT,
		MicrotissuePillarsMarker.GEL_CORE,
		MicrotissuePillarsMarker.GEL_SIDE_RIGHT,
	}
	for _, pairs in grouped.items():
		assert len(pairs) == 4

	# Cross-check against pillar_centers(): same total set of (x, y) pairs.
	flat_from_grouped = sorted(pair for pairs in grouped.values() for pair in pairs)
	flat_from_centers = sorted((x, y) for x, y, _ in sample_geom.pillar_centers())
	assert len(flat_from_grouped) == len(flat_from_centers) == 12
	for got, expected in zip(flat_from_grouped, flat_from_centers):
		assert got == pytest.approx(expected)


def test_identifiers_completeness_and_dimensions(sample_geom: MicrotissuePillarsGeometry) -> None:
	"""Ensure every marker is present exactly once, with the expected topological dimension."""
	taggers = sample_geom.identifiers
	markers = [t.marker for t in taggers]

	assert len(markers) == len(set(markers)) == len(MicrotissuePillarsMarker)
	assert set(markers) == set(MicrotissuePillarsMarker)

	dims = {t.marker: t.dimension for t in taggers}

	for marker in (
		MicrotissuePillarsMarker.GEL_SIDE_LEFT,
		MicrotissuePillarsMarker.GEL_CORE,
		MicrotissuePillarsMarker.GEL_SIDE_RIGHT,
		MicrotissuePillarsMarker.PILLAR_SIDE_LEFT,
		MicrotissuePillarsMarker.PILLAR_CORE,
		MicrotissuePillarsMarker.PILLAR_SIDE_RIGHT,
	):
		assert dims[marker] == 3

	for marker in (
		MicrotissuePillarsMarker.PILLAR_BASE_SIDE_LEFT,
		MicrotissuePillarsMarker.PILLAR_BASE_CORE,
		MicrotissuePillarsMarker.PILLAR_BASE_SIDE_RIGHT,
		MicrotissuePillarsMarker.PILLAR_LID_TOP_SIDE_LEFT,
		MicrotissuePillarsMarker.PILLAR_LID_TOP_CORE,
		MicrotissuePillarsMarker.PILLAR_LID_TOP_SIDE_RIGHT,
	):
		assert dims[marker] == 2


def test_identifiers_ordering_localized_before_gel(sample_geom: MicrotissuePillarsGeometry) -> None:
	"""Verify pillar/base taggers precede the gel-patch taggers (required for exclusion)."""
	taggers = sample_geom.identifiers
	markers_in_order = [t.marker for t in taggers]

	gel_markers = {
		MicrotissuePillarsMarker.GEL_SIDE_LEFT,
		MicrotissuePillarsMarker.GEL_CORE,
		MicrotissuePillarsMarker.GEL_SIDE_RIGHT,
	}
	localized_markers = set(MicrotissuePillarsMarker) - gel_markers

	last_localized_index = max(i for i, m in enumerate(markers_in_order) if m in localized_markers)
	first_gel_index = min(i for i, m in enumerate(markers_in_order) if m in gel_markers)

	assert last_localized_index < first_gel_index


def test_gel_top_marker_no_longer_exists() -> None:
	"""Verify GEL_TOP was intentionally removed (see the module docstring, section 3)."""
	assert not hasattr(MicrotissuePillarsMarker, "GEL_TOP")


def test_quiescent_markers_no_longer_exist() -> None:
	"""Verify the GEL_*_QUIESCENT markers were removed (see the module docstring, section 2)."""
	for name in ("GEL_SIDE_LEFT_QUIESCENT", "GEL_CORE_QUIESCENT", "GEL_SIDE_RIGHT_QUIESCENT"):
		assert not hasattr(MicrotissuePillarsMarker, name)


def test_pillar_base_identifiers_sit_at_pillar_bottom(sample_geom: MicrotissuePillarsGeometry) -> None:
	"""Verify the pillar-base bounding boxes are located at z = pillar_base_z = T - h_p."""
	ids = {t.marker: t.identifier for t in sample_geom.identifiers}

	base = ids[MicrotissuePillarsMarker.PILLAR_BASE_CORE]
	assert base.z_min == pytest.approx(sample_geom.pillar_base_z - sample_geom.epsilon)
	assert base.z_max == pytest.approx(sample_geom.pillar_base_z + sample_geom.epsilon)

	pillar_vol = ids[MicrotissuePillarsMarker.PILLAR_CORE]
	assert pillar_vol.z_min == pytest.approx(sample_geom.pillar_base_z - sample_geom.epsilon)
	assert pillar_vol.z_max == pytest.approx(THICKNESS + sample_geom.epsilon)


def test_pillar_lid_top_identifiers_sit_at_gel_top(sample_geom: MicrotissuePillarsGeometry) -> None:
	"""Verify the lid-top bounding boxes sit at z = gel_thickness_z, padded by pillar_lid_radius."""
	ids = {t.marker: t.identifier for t in sample_geom.identifiers}

	lid_top = ids[MicrotissuePillarsMarker.PILLAR_LID_TOP_CORE]
	assert lid_top.z_min == pytest.approx(THICKNESS - sample_geom.epsilon)
	assert lid_top.z_max == pytest.approx(THICKNESS + sample_geom.epsilon)

	# Footprint padded by the *lid* radius (wider than the shaft radius used
	# for PILLAR_BASE_*), since the tagged face is the lid's own top disc.
	core_pillar_xs = sorted(
		{x for x, _, marker in sample_geom.pillar_centers() if marker == MicrotissuePillarsMarker.PILLAR_CORE}
	)
	expected_x_min = min(core_pillar_xs) - PILLAR_LID_RADIUS - sample_geom.epsilon
	expected_x_max = max(core_pillar_xs) + PILLAR_LID_RADIUS + sample_geom.epsilon
	assert lid_top.x_min == pytest.approx(expected_x_min)
	assert lid_top.x_max == pytest.approx(expected_x_max)


def test_gel_identifier_is_patch_bounding_box_excluding_claimed(sample_geom: MicrotissuePillarsGeometry) -> None:
	"""Verify each gel-patch marker is tagged by exclusion over its own full patch box."""
	ids = {t.marker: t.identifier for t in sample_geom.identifiers}
	core = ids[MicrotissuePillarsMarker.GEL_CORE]

	assert isinstance(core, InBoundingBoxExcludingClaimed)
	eps = sample_geom.epsilon
	assert core.x_min == pytest.approx(SIDE - eps)
	assert core.x_max == pytest.approx(SIDE + CORE + eps)
	assert core.y_min == pytest.approx(-eps)
	assert core.y_max == pytest.approx(WIDTH + eps)
	assert core.z_min == pytest.approx(-eps)
	assert core.z_max == pytest.approx(THICKNESS + eps)


def test_marker_uniqueness() -> None:
	"""Ensure all MicrotissuePillarsMarker values are unique and distinct from base Marker."""
	markers = list(MicrotissuePillarsMarker)
	assert len(markers) == len(set(markers))
	assert MicrotissuePillarsMarker.GEL_CORE != MicrotissuePillarsMarker.GEL_SIDE_LEFT


@pytest.mark.parametrize(
	"overrides",
	[
		{"side_length_x": -1.0},
		{"core_length_x": 0.0},
		{"width_y": -1e-6},
		{"gel_thickness_z": 0.0},
		{"pillar_radius": -1e-6},
		{"pillar_lid_radius": 0.0},
		{"lid_thickness": -1e-6},
		{"pillar_height": 0.0},
		{"pillar_edge_margin": 0.0},
	],
)
def test_non_positive_dimensions_raise(overrides: dict) -> None:
	"""Every geometric length must be strictly positive."""
	with pytest.raises(ValueError):
		MicrotissuePillarsGeometry(**_kwargs(**overrides))


def test_pillar_edge_margin_out_of_range_raises() -> None:
	"""pillar_edge_margin must be strictly between 0 and width_y / 2."""
	with pytest.raises(ValueError):
		MicrotissuePillarsGeometry(**_kwargs(pillar_edge_margin=WIDTH))
	with pytest.raises(ValueError):
		MicrotissuePillarsGeometry(**_kwargs(pillar_edge_margin=0.0))


def test_lid_must_be_wider_than_shaft() -> None:
	"""pillar_radius must be strictly less than pillar_lid_radius."""
	with pytest.raises(ValueError):
		MicrotissuePillarsGeometry(**_kwargs(pillar_lid_radius=PILLAR_RADIUS))


def test_pillar_height_must_exceed_gel_thickness() -> None:
	"""pillar_height must be strictly greater than gel_thickness_z (nonzero free leg length)."""
	with pytest.raises(ValueError):
		MicrotissuePillarsGeometry(**_kwargs(pillar_height=THICKNESS))


def test_pillar_height_must_exceed_lid_thickness() -> None:
	"""pillar_height must be strictly greater than lid_thickness (positive shaft length)."""
	with pytest.raises(ValueError):
		MicrotissuePillarsGeometry(**_kwargs(pillar_height=LID_THICKNESS, gel_thickness_z=1e-6))


def test_lid_radius_crossing_y_edge_raises() -> None:
	"""pillar_lid_radius must be strictly less than pillar_edge_margin."""
	with pytest.raises(ValueError):
		MicrotissuePillarsGeometry(**_kwargs(pillar_lid_radius=PILLAR_EDGE_MARGIN))


def test_core_pillars_too_close_to_side_patch_raises() -> None:
	"""GEL_CORE's own front/back pillar lids must fall strictly inside GEL_CORE's own x-extent."""
	# With pillar_edge_margin=150e-6, s_x=(875-300)/3=191.67e-6, so the front
	# post sits at x=341.67e-6; core_x0=200e-6. A 145e-6 lid radius
	# (< the 150e-6 margin, so it doesn't trip the margin check first)
	# reaches 200+145=345e-6, crossing the 341.67e-6 post.
	with pytest.raises(ValueError):
		MicrotissuePillarsGeometry(**_kwargs(pillar_edge_margin=150e-6, pillar_lid_radius=145e-6))


def test_side_pillars_too_close_to_core_patch_raises() -> None:
	"""pillar_edge_margin + pillar_lid_radius must be strictly less than side_length_x."""
	# 110e-6 + 95e-6 = 205e-6 >= side_length_x = 200e-6.
	with pytest.raises(ValueError):
		MicrotissuePillarsGeometry(**_kwargs(pillar_lid_radius=95e-6))


def test_pillars_within_same_patch_overlap_raises() -> None:
	"""Pillars within the same patch must be more than 2 * pillar_lid_radius apart."""
	# With width_y = 500e-6, SIDE_LEFT's own y-gap ((width_y - 2*margin)/3)
	# shrinks to ~93.3e-6, while 2 * pillar_lid_radius = 125e-6 > 93.3e-6.
	with pytest.raises(ValueError):
		MicrotissuePillarsGeometry(**_kwargs(width_y=500e-6))


def test_mesh_generation_flow(tmp_path: Path) -> None:
	"""Test the complete generation and tagging of the 3-patch through-pillar mesh.

	Ensures all 6 volume physical groups (3 gel patches + 3 pillar groups)
	and all 6 surface physical groups (3 pillar-base + 3 pillar-lid-top groups
	-- GEL_TOP was removed, see the module docstring) are identified.
	"""
	geom = MicrotissuePillarsGeometry(**_kwargs())
	opts = MeshOptions(min_size=PILLAR_RADIUS, max_size=4 * PILLAR_RADIUS)

	generator = MicrotissuePillarsMeshGenerator(geom, opts, tmp_path)

	with generator:
		msh_path = generator.generate("unit_microtissue_pillars")

		assert msh_path.exists()

		vol_groups = gmsh.model.getPhysicalGroups(dim=3)
		surf_groups = gmsh.model.getPhysicalGroups(dim=2)

		assert len(vol_groups) == 6
		assert len(surf_groups) == 6

		vol_names = {gmsh.model.getPhysicalName(3, tag) for _, tag in vol_groups}
		surf_names = {gmsh.model.getPhysicalName(2, tag) for _, tag in surf_groups}

		assert vol_names == {
			"GEL_SIDE_LEFT",
			"GEL_CORE",
			"GEL_SIDE_RIGHT",
			"PILLAR_SIDE_LEFT",
			"PILLAR_CORE",
			"PILLAR_SIDE_RIGHT",
		}
		assert surf_names == {
			"PILLAR_BASE_SIDE_LEFT",
			"PILLAR_BASE_CORE",
			"PILLAR_BASE_SIDE_RIGHT",
			"PILLAR_LID_TOP_SIDE_LEFT",
			"PILLAR_LID_TOP_CORE",
			"PILLAR_LID_TOP_SIDE_RIGHT",
		}


def test_conformal_fragmentation_preserves_volume(tmp_path: Path) -> None:
	r"""Verify the fragment operation preserves the total (gel + pillar-leg) volume.

	Each of the 12 pillars genuinely displaces gel material over
	:math:`z \in [0, T]` (its footprint there is cut away, becoming part of
	the pillar volume, not the gel). Only the portion of each pillar's shaft
	*below* the gel (:math:`z \in [T - h_p, 0]`, length :math:`h_p - T`, at
	the plain shaft radius :math:`r_p` -- the lid sits entirely above
	:math:`z = 0`) adds genuinely new material outside the original patch
	boxes. So the expected total is::

	    V = V_gel_boxes + 12 * (pi * r_p ^ 2 * (h_p - T))

	not ``V_gel_boxes + 12 * full_pillar_volume``.
	"""
	geom = MicrotissuePillarsGeometry(**_kwargs())
	opts = MeshOptions(min_size=PILLAR_RADIUS, max_size=4 * PILLAR_RADIUS)
	generator = MicrotissuePillarsMeshGenerator(geom, opts, tmp_path)

	with generator:
		generator.initialize()
		gmsh.model.occ.synchronize()

		vols = gmsh.model.occ.getEntities(dim=3)
		# 3 gel patches + 12 pillars = 15 distinct volume entities,
		# collapsing into 6 physical groups (see test_mesh_generation_flow)
		# since each patch's 4 pillars share one marker.
		assert len(vols) == 15

		total_volume = sum(gmsh.model.occ.getMass(v[0], v[1]) for v in vols)

		expected_gel_volume = geom.total_length_x * geom.width_y * geom.gel_thickness_z
		leg_length = geom.pillar_height - geom.gel_thickness_z
		expected_leg_volume = 12 * math.pi * PILLAR_RADIUS**2 * leg_length
		expected_volume = expected_gel_volume + expected_leg_volume

		assert total_volume == pytest.approx(expected_volume, rel=1e-3)


def test_deform_placeholder(tmp_path: Path) -> None:
	"""Ensure the inherited deform() no-op doesn't break the generation flow."""
	geom = MicrotissuePillarsGeometry(**_kwargs())
	opts = MeshOptions(PILLAR_RADIUS, 4 * PILLAR_RADIUS)
	generator = MicrotissuePillarsMeshGenerator(geom, opts, tmp_path)

	generator.deform()
