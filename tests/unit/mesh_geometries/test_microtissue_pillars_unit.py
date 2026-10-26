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

REL_TOL = 1e-12
ABS_TOL = REL_TOL * LID_THICKNESS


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
	"""Verify dimensions, total length, derived z-quantities and reference lengths.

	All floating-point comparisons use the explicit relative tolerance :data:`REL_TOL`.
	"""
	assert sample_geom.side_length_x == pytest.approx(SIDE, rel=REL_TOL)
	assert sample_geom.core_length_x == pytest.approx(CORE, rel=REL_TOL)
	assert sample_geom.width_y == pytest.approx(WIDTH, rel=REL_TOL)
	assert sample_geom.gel_thickness_z == pytest.approx(THICKNESS, rel=REL_TOL)
	assert sample_geom.total_length_x == pytest.approx(2 * SIDE + CORE, rel=REL_TOL)
	assert sample_geom.shaft_height == pytest.approx(PILLAR_HEIGHT - LID_THICKNESS, rel=REL_TOL)
	assert sample_geom.pillar_base_z == pytest.approx(THICKNESS - sample_geom.shaft_height, rel=REL_TOL)
	# The gel is nested within each pillar's z-span (pillar_height > gel_thickness_z),
	# so the assembly's total z-extent equals pillar_height exactly.
	assert sample_geom.ref_lengths == pytest.approx((2 * SIDE + CORE, WIDTH, PILLAR_HEIGHT), rel=REL_TOL)


def test_patch_x_bounds_are_contiguous_and_ordered(sample_geom: MicrotissuePillarsGeometry) -> None:
	"""Verify the three gel patches are concatenated left-to-right with no gap or overlap."""
	bounds = sample_geom.patch_x_bounds()

	left = bounds[MicrotissuePillarsMarker.GEL_SIDE_LEFT]
	core = bounds[MicrotissuePillarsMarker.GEL_CORE]
	right = bounds[MicrotissuePillarsMarker.GEL_SIDE_RIGHT]

	assert left[0] == pytest.approx(0.0, abs=ABS_TOL)
	assert left[1] == pytest.approx(SIDE, rel=REL_TOL)
	assert core == pytest.approx((SIDE, SIDE + CORE), rel=REL_TOL)
	assert right == pytest.approx((SIDE + CORE, 2 * SIDE + CORE), rel=REL_TOL)

	assert left[1] == pytest.approx(core[0], rel=REL_TOL)
	assert core[1] == pytest.approx(right[0], rel=REL_TOL)
	assert right[1] == pytest.approx(sample_geom.total_length_x, rel=REL_TOL)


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
		assert len(got_points) == len(expected_points), f"Mauvais nombre de points pour {marker}"
		assert got_points == pytest.approx(expected_points, rel=REL_TOL)


def test_pillar_centers_are_evenly_spaced_along_each_edge(sample_geom: MicrotissuePillarsGeometry) -> None:
	"""Verify the 4 posts along any one edge are equally spaced (the bug fixed this session)."""
	m = PILLAR_EDGE_MARGIN

	# Front edge (y = m): x in {m, m+s, Lx-m-s, Lx-m}.
	front_xs = sorted(x for x, y, _ in sample_geom.pillar_centers() if y == pytest.approx(m, rel=REL_TOL))
	assert len(front_xs) == 4
	gaps = [b - a for a, b in zip(front_xs, front_xs[1:])]
	assert gaps[0] == pytest.approx(gaps[1], rel=REL_TOL)
	assert gaps[1] == pytest.approx(gaps[2], rel=REL_TOL)

	# Left edge (x = m): y in {m, m+s, W-m-s, W-m}.
	left_ys = sorted(y for x, y, _ in sample_geom.pillar_centers() if x == pytest.approx(m, rel=REL_TOL))
	assert len(left_ys) == 4
	gaps_y = [b - a for a, b in zip(left_ys, left_ys[1:])]
	assert gaps_y[0] == pytest.approx(gaps_y[1], rel=REL_TOL)
	assert gaps_y[1] == pytest.approx(gaps_y[2], rel=REL_TOL)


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
		assert got == pytest.approx(expected, rel=REL_TOL)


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
		MicrotissuePillarsMarker.SIDE_PILLARS_LEFT,
		MicrotissuePillarsMarker.SIDE_PILLARS_CORE,
		MicrotissuePillarsMarker.SIDE_PILLARS_RIGHT,
		MicrotissuePillarsMarker.LEFT_GEL,
		MicrotissuePillarsMarker.RIGHT_GEL,
		MicrotissuePillarsMarker.FRONT_GEL,
		MicrotissuePillarsMarker.BACK_GEL,
		MicrotissuePillarsMarker.TOP_GEL,
		MicrotissuePillarsMarker.BOTTOM_GEL,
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
	"""Verify the pillar-base bounding boxes are located at z = pillar_base_z."""
	ids = {t.marker: t.identifier for t in sample_geom.identifiers}

	base = ids[MicrotissuePillarsMarker.PILLAR_BASE_CORE]
	assert base.z_min == pytest.approx(sample_geom.pillar_base_z - sample_geom.epsilon, rel=REL_TOL)
	assert base.z_max == pytest.approx(sample_geom.pillar_base_z + sample_geom.epsilon, rel=REL_TOL)

	pillar_vol = ids[MicrotissuePillarsMarker.PILLAR_CORE]
	assert pillar_vol.z_min == pytest.approx(sample_geom.pillar_base_z - sample_geom.epsilon, rel=REL_TOL)

	eff_top_z = THICKNESS + LID_THICKNESS if sample_geom.create_lids else THICKNESS
	assert pillar_vol.z_max == pytest.approx(eff_top_z + sample_geom.epsilon, rel=REL_TOL)


def test_pillar_lid_top_identifiers_sit_at_gel_top(sample_geom: MicrotissuePillarsGeometry) -> None:
	"""Verify the lid-top bounding boxes sit at top z, padded properly."""
	ids = {t.marker: t.identifier for t in sample_geom.identifiers}

	lid_top = ids[MicrotissuePillarsMarker.PILLAR_LID_TOP_CORE]
	eff_top_z = THICKNESS + LID_THICKNESS if sample_geom.create_lids else THICKNESS
	assert lid_top.z_min == pytest.approx(eff_top_z - sample_geom.epsilon, rel=REL_TOL)
	assert lid_top.z_max == pytest.approx(eff_top_z + sample_geom.epsilon, rel=REL_TOL)

	core_pillar_xs = sorted(
		{x for x, _, marker in sample_geom.pillar_centers() if marker == MicrotissuePillarsMarker.PILLAR_CORE}
	)
	expected_x_min = min(core_pillar_xs) - PILLAR_LID_RADIUS - sample_geom.epsilon
	expected_x_max = max(core_pillar_xs) + PILLAR_LID_RADIUS + sample_geom.epsilon
	assert lid_top.x_min == pytest.approx(expected_x_min, rel=REL_TOL)
	assert lid_top.x_max == pytest.approx(expected_x_max, rel=REL_TOL)


def test_gel_identifier_is_patch_bounding_box_excluding_claimed(sample_geom: MicrotissuePillarsGeometry) -> None:
	"""Verify each gel-patch marker is tagged by exclusion over its own full patch box."""
	ids = {t.marker: t.identifier for t in sample_geom.identifiers}
	core = ids[MicrotissuePillarsMarker.GEL_CORE]

	assert isinstance(core, InBoundingBoxExcludingClaimed)
	eps = sample_geom.epsilon
	assert core.x_min == pytest.approx(SIDE - eps, rel=REL_TOL)
	assert core.x_max == pytest.approx(SIDE + CORE + eps, rel=REL_TOL)
	assert core.y_min == pytest.approx(-eps, rel=REL_TOL)
	assert core.y_max == pytest.approx(WIDTH + eps, rel=REL_TOL)
	assert core.z_min == pytest.approx(-eps, rel=REL_TOL)
	assert core.z_max == pytest.approx(THICKNESS + eps, rel=REL_TOL)


def test_side_pillars_identifier_matches_pillar_volume_box(sample_geom: MicrotissuePillarsGeometry) -> None:
	"""Verify each SIDE_PILLARS_* marker is tagged by exclusion over its own pillar's own padded box."""
	ids = {t.marker: t.identifier for t in sample_geom.identifiers}

	side = ids[MicrotissuePillarsMarker.SIDE_PILLARS_CORE]
	pillar_vol = ids[MicrotissuePillarsMarker.PILLAR_CORE]

	assert isinstance(side, InBoundingBoxExcludingClaimed)
	assert side.x_min == pytest.approx(pillar_vol.x_min)
	assert side.x_max == pytest.approx(pillar_vol.x_max)
	assert side.y_min == pytest.approx(pillar_vol.y_min)
	assert side.y_max == pytest.approx(pillar_vol.y_max)
	assert side.z_min == pytest.approx(pillar_vol.z_min)
	assert side.z_max == pytest.approx(pillar_vol.z_max)


def test_side_pillars_ordered_after_base_and_lid_top(sample_geom: MicrotissuePillarsGeometry) -> None:
	"""Verify each patch's SIDE_PILLARS_* tagger comes after its own base/lid-top taggers.

	Required for InBoundingBoxExcludingClaimed's own exclusion to actually
	exclude the (already-claimed) flat base/lid-top faces from the lateral
	surface.
	"""
	markers_in_order = [t.marker for t in sample_geom.identifiers]

	for base, lid_top, side in (
		(
			MicrotissuePillarsMarker.PILLAR_BASE_CORE,
			MicrotissuePillarsMarker.PILLAR_LID_TOP_CORE,
			MicrotissuePillarsMarker.SIDE_PILLARS_CORE,
		),
		(
			MicrotissuePillarsMarker.PILLAR_BASE_SIDE_LEFT,
			MicrotissuePillarsMarker.PILLAR_LID_TOP_SIDE_LEFT,
			MicrotissuePillarsMarker.SIDE_PILLARS_LEFT,
		),
		(
			MicrotissuePillarsMarker.PILLAR_BASE_SIDE_RIGHT,
			MicrotissuePillarsMarker.PILLAR_LID_TOP_SIDE_RIGHT,
			MicrotissuePillarsMarker.SIDE_PILLARS_RIGHT,
		),
	):
		side_index = markers_in_order.index(side)
		assert markers_in_order.index(base) < side_index
		assert markers_in_order.index(lid_top) < side_index


def test_gel_envelope_identifiers_span_assembled_box(sample_geom: MicrotissuePillarsGeometry) -> None:
	"""Verify the six gel-envelope face taggers sit on the assembled box's own six planes."""
	ids = {t.marker: t.identifier for t in sample_geom.identifiers}
	eps = sample_geom.epsilon
	lx = sample_geom.total_length_x

	for marker in (
		MicrotissuePillarsMarker.LEFT_GEL,
		MicrotissuePillarsMarker.RIGHT_GEL,
		MicrotissuePillarsMarker.FRONT_GEL,
		MicrotissuePillarsMarker.BACK_GEL,
		MicrotissuePillarsMarker.TOP_GEL,
		MicrotissuePillarsMarker.BOTTOM_GEL,
	):
		assert isinstance(ids[marker], InBoundingBoxExcludingClaimed)

	left = ids[MicrotissuePillarsMarker.LEFT_GEL]
	assert left.x_min == pytest.approx(-eps)
	assert left.x_max == pytest.approx(eps)
	assert left.y_min == pytest.approx(-eps)
	assert left.y_max == pytest.approx(WIDTH + eps)
	assert left.z_min == pytest.approx(-eps)
	assert left.z_max == pytest.approx(THICKNESS + eps)

	right = ids[MicrotissuePillarsMarker.RIGHT_GEL]
	assert right.x_min == pytest.approx(lx - eps)
	assert right.x_max == pytest.approx(lx + eps)

	front = ids[MicrotissuePillarsMarker.FRONT_GEL]
	assert front.y_min == pytest.approx(-eps)
	assert front.y_max == pytest.approx(eps)
	assert front.x_min == pytest.approx(-eps)
	assert front.x_max == pytest.approx(lx + eps)

	back = ids[MicrotissuePillarsMarker.BACK_GEL]
	assert back.y_min == pytest.approx(WIDTH - eps)
	assert back.y_max == pytest.approx(WIDTH + eps)

	top = ids[MicrotissuePillarsMarker.TOP_GEL]
	assert top.z_min == pytest.approx(THICKNESS - eps)
	assert top.z_max == pytest.approx(THICKNESS + eps)

	bottom = ids[MicrotissuePillarsMarker.BOTTOM_GEL]
	assert bottom.z_min == pytest.approx(-eps)
	assert bottom.z_max == pytest.approx(eps)


def test_gel_envelope_ordered_after_pillar_lid_top(sample_geom: MicrotissuePillarsGeometry) -> None:
	"""Verify TOP_GEL comes after every PILLAR_LID_TOP_* tagger (needed when create_lids=False)."""
	markers_in_order = [t.marker for t in sample_geom.identifiers]
	top_index = markers_in_order.index(MicrotissuePillarsMarker.TOP_GEL)

	for lid_top in (
		MicrotissuePillarsMarker.PILLAR_LID_TOP_SIDE_LEFT,
		MicrotissuePillarsMarker.PILLAR_LID_TOP_CORE,
		MicrotissuePillarsMarker.PILLAR_LID_TOP_SIDE_RIGHT,
	):
		assert markers_in_order.index(lid_top) < top_index


def test_marker_uniqueness() -> None:
	"""Ensure all MicrotissuePillarsMarker values are unique and distinct from base Marker."""
	markers = list(MicrotissuePillarsMarker)
	assert len(markers) == len(set(markers))
	assert MicrotissuePillarsMarker.GEL_CORE != MicrotissuePillarsMarker.GEL_SIDE_LEFT
	assert MicrotissuePillarsMarker.SIDE_PILLARS_CORE != MicrotissuePillarsMarker.PILLAR_SIDE_LEFT
	assert len(markers) == 21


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

	Ensures all 6 volume physical groups (3 gel patches + 3 pillar groups) and
	all 15 surface physical groups (3 pillar-base + 3 pillar-lid-top +
	3 pillar-side (gel/pillar interface) + 6 gel-envelope-face groups) are
	identified.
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
		assert len(surf_groups) == 15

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
			"SIDE_PILLARS_LEFT",
			"SIDE_PILLARS_CORE",
			"SIDE_PILLARS_RIGHT",
			"LEFT_GEL",
			"RIGHT_GEL",
			"FRONT_GEL",
			"BACK_GEL",
			"TOP_GEL",
			"BOTTOM_GEL",
		}


def test_conformal_fragmentation_preserves_volume(tmp_path: Path) -> None:
	r"""Verify the fragment operation preserves the total (gel + pillar-leg + lid) volume."""
	geom = MicrotissuePillarsGeometry(**_kwargs())
	opts = MeshOptions(min_size=PILLAR_RADIUS, max_size=4 * PILLAR_RADIUS)
	generator = MicrotissuePillarsMeshGenerator(geom, opts, tmp_path)

	with generator:
		generator.initialize()
		gmsh.model.occ.synchronize()

		vols = gmsh.model.occ.getEntities(dim=3)
		assert len(vols) == 15

		total_volume = sum(gmsh.model.occ.getMass(v[0], v[1]) for v in vols)

		expected_gel_volume = geom.total_length_x * geom.width_y * geom.gel_thickness_z

		leg_length = -geom.pillar_base_z
		expected_leg_volume = 12 * math.pi * PILLAR_RADIUS**2 * leg_length

		expected_lid_volume = 0.0
		if geom.create_lids:
			expected_lid_volume = 12 * math.pi * PILLAR_LID_RADIUS**2 * geom.lid_thickness

		expected_volume = expected_gel_volume + expected_leg_volume + expected_lid_volume

		assert total_volume == pytest.approx(expected_volume, rel=1e-3)


def test_deform_placeholder(tmp_path: Path) -> None:
	"""Ensure the inherited deform() no-op doesn't break the generation flow."""
	geom = MicrotissuePillarsGeometry(**_kwargs())
	opts = MeshOptions(PILLAR_RADIUS, 4 * PILLAR_RADIUS)
	generator = MicrotissuePillarsMeshGenerator(geom, opts, tmp_path)

	generator.deform()


def test_no_lids_properties() -> None:
	"""Verify geometry bounds and parameters fallback correctly when create_lids=False."""
	geom = MicrotissuePillarsGeometry(**_kwargs(create_lids=False))

	# The shaft becomes the full pillar height
	assert geom.shaft_height == PILLAR_HEIGHT
	assert geom.pillar_base_z == THICKNESS - PILLAR_HEIGHT

	# Identifiers should adapt to the standard radius, not the lid radius
	ids = {t.marker: t.identifier for t in geom.identifiers}
	pillar_vol = ids[MicrotissuePillarsMarker.PILLAR_CORE]

	core_pillar_xs = sorted(
		{x for x, _, marker in geom.pillar_centers() if marker == MicrotissuePillarsMarker.PILLAR_CORE}
	)
	expected_x_max = max(core_pillar_xs) + PILLAR_RADIUS + geom.epsilon

	assert pillar_vol.x_max == pytest.approx(expected_x_max)
	assert pillar_vol.z_max == pytest.approx(THICKNESS + geom.epsilon)


def test_mesh_generation_flow_without_lids(tmp_path: Path) -> None:
	"""Ensure mesh generation flow works properly (hitting the correct OCC branch) when create_lids is False."""
	geom = MicrotissuePillarsGeometry(**_kwargs(create_lids=False))
	opts = MeshOptions(min_size=PILLAR_RADIUS, max_size=4 * PILLAR_RADIUS)
	generator = MicrotissuePillarsMeshGenerator(geom, opts, tmp_path)

	with generator:
		generator.initialize()
		gmsh.model.occ.synchronize()
		vols = gmsh.model.occ.getEntities(dim=3)
		# Should still output 15 distinct OCC volumes prior to fragment
		assert len(vols) == 15


def test_top_gel_excludes_pillar_lid_top_without_lids(tmp_path: Path) -> None:
	"""Verify TOP_GEL correctly excludes the (coincident, z=T) PILLAR_LID_TOP_* caps when create_lids=False.

	This is the one case (module docstring, section 3) where a naive,
	non-exclusion-aware bounding-box query at z=T would incorrectly also grab
	each pillar's own flat top cap.
	"""
	geom = MicrotissuePillarsGeometry(**_kwargs(create_lids=False))
	opts = MeshOptions(min_size=PILLAR_RADIUS, max_size=4 * PILLAR_RADIUS)
	generator = MicrotissuePillarsMeshGenerator(geom, opts, tmp_path)

	with generator:
		generator.generate("unit_microtissue_pillars_no_lids")

		surf_groups = gmsh.model.getPhysicalGroups(dim=2)
		assert len(surf_groups) == 15

		surf_names = {gmsh.model.getPhysicalName(2, tag) for _, tag in surf_groups}
		assert "TOP_GEL" in surf_names
		assert "PILLAR_LID_TOP_CORE" in surf_names

		top_gel_tag = next(tag for _, tag in surf_groups if gmsh.model.getPhysicalName(2, tag) == "TOP_GEL")
		lid_top_tag = next(tag for _, tag in surf_groups if gmsh.model.getPhysicalName(2, tag) == "PILLAR_LID_TOP_CORE")
		top_gel_entities = set(gmsh.model.getEntitiesForPhysicalGroup(2, top_gel_tag))
		lid_top_entities = set(gmsh.model.getEntitiesForPhysicalGroup(2, lid_top_tag))

		# The two groups must not share a single facet, even though they sit on the same z=T plane.
		assert top_gel_entities.isdisjoint(lid_top_entities)
