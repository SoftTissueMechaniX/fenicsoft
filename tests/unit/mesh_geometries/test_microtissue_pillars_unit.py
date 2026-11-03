r"""Unit tests for :mod:`fenicsoft.mesh_geometries.microtissue_pillars`.

3-patch gel with 12 through-pillars: layout, identifiers and their order, dataclass validation, gmsh group counts
and volume conservation.
"""

import math
from pathlib import Path

import gmsh
import pytest

from fenicsoft.mesh_geometries.mesh_geometries import InBoundingBoxExcludingClaimed, MeshGenerator, MeshOptions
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
	r"""Constructor kwargs with per-field overrides."""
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
	r"""Geometry with the paper's BMT footprint and pillar dimensions."""
	return MicrotissuePillarsGeometry(**_kwargs())


def test_geometry_dimensions_and_ref_lengths(sample_geom: MicrotissuePillarsGeometry) -> None:
	r"""Dimensions, total length, shaft height, base z and ``ref_lengths`` match (rel. tol. ``REL_TOL``)."""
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
	r"""The three gel patches are contiguous left to right (no gap, no overlap)."""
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
	r"""12 pillars (4 corners + 8 edge posts), evenly spaced along every edge."""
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
	r"""The 4 posts along each edge are equally spaced."""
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
	r"""``patch_pillar_centers`` regroups the 12 pillars by gel-patch marker."""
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
	r"""Every marker appears once (21 in total) with its topological dimension."""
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
	r"""Pillar/base taggers precede the gel-patch taggers (needed by the exclusion)."""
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
	r"""``MicrotissuePillarsMarker`` has no ``GEL_TOP``."""
	assert not hasattr(MicrotissuePillarsMarker, "GEL_TOP")


def test_quiescent_markers_no_longer_exist() -> None:
	r"""``MicrotissuePillarsMarker`` has no ``GEL_*_QUIESCENT`` marker."""
	for name in ("GEL_SIDE_LEFT_QUIESCENT", "GEL_CORE_QUIESCENT", "GEL_SIDE_RIGHT_QUIESCENT"):
		assert not hasattr(MicrotissuePillarsMarker, name)


def test_pillar_base_identifiers_sit_at_pillar_bottom(sample_geom: MicrotissuePillarsGeometry) -> None:
	r"""Pillar-base bounding boxes sit at ``z = pillar_base_z``."""
	ids = {t.marker: t.identifier for t in sample_geom.identifiers}

	base = ids[MicrotissuePillarsMarker.PILLAR_BASE_CORE]
	assert base.z_min == pytest.approx(sample_geom.pillar_base_z - sample_geom.epsilon, rel=REL_TOL)
	assert base.z_max == pytest.approx(sample_geom.pillar_base_z + sample_geom.epsilon, rel=REL_TOL)

	pillar_vol = ids[MicrotissuePillarsMarker.PILLAR_CORE]
	assert pillar_vol.z_min == pytest.approx(sample_geom.pillar_base_z - sample_geom.epsilon, rel=REL_TOL)

	eff_top_z = THICKNESS + LID_THICKNESS if sample_geom.create_lids else THICKNESS
	assert pillar_vol.z_max == pytest.approx(eff_top_z + sample_geom.epsilon, rel=REL_TOL)


def test_pillar_lid_top_identifiers_sit_at_gel_top(sample_geom: MicrotissuePillarsGeometry) -> None:
	r"""Lid-top bounding boxes sit at the top z, padded by ``epsilon``."""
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
	r"""Each gel patch is tagged by exclusion over its full patch box."""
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
	r"""Each ``SIDE_PILLARS_*`` is tagged by exclusion over its pillar group's padded box."""
	ids = {t.marker: t.identifier for t in sample_geom.identifiers}

	side = ids[MicrotissuePillarsMarker.SIDE_PILLARS_CORE]
	pillar_vol = ids[MicrotissuePillarsMarker.PILLAR_CORE]

	assert isinstance(side, InBoundingBoxExcludingClaimed)
	assert side.x_min == pytest.approx(pillar_vol.x_min, rel=1e-12, abs=0.0)
	assert side.x_max == pytest.approx(pillar_vol.x_max, rel=1e-12, abs=0.0)
	assert side.y_min == pytest.approx(pillar_vol.y_min, rel=1e-12, abs=0.0)
	assert side.y_max == pytest.approx(pillar_vol.y_max, rel=1e-12, abs=0.0)
	assert side.z_min == pytest.approx(pillar_vol.z_min, rel=1e-12, abs=0.0)
	assert side.z_max == pytest.approx(pillar_vol.z_max, rel=1e-12, abs=0.0)


def test_side_pillars_ordered_after_base_and_lid_top(sample_geom: MicrotissuePillarsGeometry) -> None:
	r"""Each ``SIDE_PILLARS_*`` tagger follows its base/lid-top taggers, so flat faces are excluded."""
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
	r"""The six gel-envelope taggers sit on the six planes of the assembled box."""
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
	assert left.x_min == pytest.approx(-eps, rel=1e-12, abs=0.0)
	assert left.x_max == pytest.approx(eps, rel=1e-12, abs=0.0)
	assert left.y_min == pytest.approx(-eps, rel=1e-12, abs=0.0)
	assert left.y_max == pytest.approx(WIDTH + eps, rel=1e-12, abs=0.0)
	assert left.z_min == pytest.approx(-eps, rel=1e-12, abs=0.0)
	assert left.z_max == pytest.approx(THICKNESS + eps, rel=1e-12, abs=0.0)

	right = ids[MicrotissuePillarsMarker.RIGHT_GEL]
	assert right.x_min == pytest.approx(lx - eps, rel=1e-12, abs=0.0)
	assert right.x_max == pytest.approx(lx + eps, rel=1e-12, abs=0.0)

	front = ids[MicrotissuePillarsMarker.FRONT_GEL]
	assert front.y_min == pytest.approx(-eps, rel=1e-12, abs=0.0)
	assert front.y_max == pytest.approx(eps, rel=1e-12, abs=0.0)
	assert front.x_min == pytest.approx(-eps, rel=1e-12, abs=0.0)
	assert front.x_max == pytest.approx(lx + eps, rel=1e-12, abs=0.0)

	back = ids[MicrotissuePillarsMarker.BACK_GEL]
	assert back.y_min == pytest.approx(WIDTH - eps, rel=1e-12, abs=0.0)
	assert back.y_max == pytest.approx(WIDTH + eps, rel=1e-12, abs=0.0)

	top = ids[MicrotissuePillarsMarker.TOP_GEL]
	assert top.z_min == pytest.approx(THICKNESS - eps, rel=1e-12, abs=0.0)
	assert top.z_max == pytest.approx(THICKNESS + eps, rel=1e-12, abs=0.0)

	bottom = ids[MicrotissuePillarsMarker.BOTTOM_GEL]
	assert bottom.z_min == pytest.approx(-eps, rel=1e-12, abs=0.0)
	assert bottom.z_max == pytest.approx(eps, rel=1e-12, abs=0.0)


def test_gel_envelope_ordered_after_pillar_lid_top(sample_geom: MicrotissuePillarsGeometry) -> None:
	r"""TOP_GEL follows every ``PILLAR_LID_TOP_*`` tagger (needed when ``create_lids=False``)."""
	markers_in_order = [t.marker for t in sample_geom.identifiers]
	top_index = markers_in_order.index(MicrotissuePillarsMarker.TOP_GEL)

	for lid_top in (
		MicrotissuePillarsMarker.PILLAR_LID_TOP_SIDE_LEFT,
		MicrotissuePillarsMarker.PILLAR_LID_TOP_CORE,
		MicrotissuePillarsMarker.PILLAR_LID_TOP_SIDE_RIGHT,
	):
		assert markers_in_order.index(lid_top) < top_index


def test_marker_uniqueness() -> None:
	r"""``MicrotissuePillarsMarker`` values are unique."""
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
	r"""A non-positive length raises ``ValueError``."""
	with pytest.raises(ValueError):
		MicrotissuePillarsGeometry(**_kwargs(**overrides))


def test_pillar_edge_margin_out_of_range_raises() -> None:
	r"""``pillar_edge_margin`` outside ``(0, width_y / 2)`` raises ``ValueError``."""
	with pytest.raises(ValueError):
		MicrotissuePillarsGeometry(**_kwargs(pillar_edge_margin=WIDTH))
	with pytest.raises(ValueError):
		MicrotissuePillarsGeometry(**_kwargs(pillar_edge_margin=0.0))


def test_lid_must_be_wider_than_shaft() -> None:
	r"""``pillar_radius >= pillar_lid_radius`` raises ``ValueError``."""
	with pytest.raises(ValueError):
		MicrotissuePillarsGeometry(**_kwargs(pillar_lid_radius=PILLAR_RADIUS))


def test_pillar_height_must_exceed_gel_thickness() -> None:
	r"""``pillar_height <= gel_thickness_z`` (no free leg) raises ``ValueError``."""
	with pytest.raises(ValueError):
		MicrotissuePillarsGeometry(**_kwargs(pillar_height=THICKNESS))


@pytest.mark.parametrize(
	"pillar_height",
	[THICKNESS + 0.5 * LID_THICKNESS, THICKNESS + LID_THICKNESS],
)
def test_shaft_must_exceed_gel_thickness_with_lids(pillar_height: float) -> None:
	r"""With lids, :math:`T < h_p \le T + t_l` leaves no free leg (:math:`z_b \ge 0`) and raises ``ValueError``."""
	with pytest.raises(ValueError, match="free length below the gel"):
		MicrotissuePillarsGeometry(**_kwargs(pillar_height=pillar_height))


def test_pillar_height_between_t_and_t_plus_lid_is_valid_without_lids() -> None:
	r"""Without lids, :math:`h_p = T + t_l/2` keeps a free leg: valid, :math:`z_b = -t_l/2 < 0`."""
	geom = MicrotissuePillarsGeometry(**_kwargs(pillar_height=THICKNESS + 0.5 * LID_THICKNESS, create_lids=False))

	assert geom.pillar_base_z == pytest.approx(-0.5 * LID_THICKNESS, rel=REL_TOL, abs=ABS_TOL)


def test_pillar_height_must_exceed_lid_thickness() -> None:
	r"""``pillar_height <= lid_thickness`` (no shaft) raises ``ValueError``."""
	with pytest.raises(ValueError):
		MicrotissuePillarsGeometry(**_kwargs(pillar_height=LID_THICKNESS, gel_thickness_z=1e-6))


def test_lid_radius_crossing_y_edge_raises() -> None:
	r"""``pillar_lid_radius >= pillar_edge_margin`` raises ``ValueError``."""
	with pytest.raises(ValueError):
		MicrotissuePillarsGeometry(**_kwargs(pillar_lid_radius=PILLAR_EDGE_MARGIN))


def test_core_pillars_too_close_to_side_patch_raises() -> None:
	r"""GEL_CORE front/back pillar lids outside the GEL_CORE x-extent raise ``ValueError``."""
	# With pillar_edge_margin=150e-6, s_x=(875-300)/3=191.67e-6, so the front
	# post sits at x=341.67e-6; core_x0=200e-6. A 145e-6 lid radius
	# (< the 150e-6 margin, so it doesn't trip the margin check first)
	# reaches 200+145=345e-6, crossing the 341.67e-6 post.
	with pytest.raises(ValueError):
		MicrotissuePillarsGeometry(**_kwargs(pillar_edge_margin=150e-6, pillar_lid_radius=145e-6))


def test_side_pillars_too_close_to_core_patch_raises() -> None:
	r"""``pillar_edge_margin + pillar_lid_radius >= side_length_x`` raises ``ValueError``."""
	# 110e-6 + 95e-6 = 205e-6 >= side_length_x = 200e-6.
	with pytest.raises(ValueError):
		MicrotissuePillarsGeometry(**_kwargs(pillar_lid_radius=95e-6))


def test_pillars_within_same_patch_overlap_raises() -> None:
	r"""Pillars of one patch closer than ``2 * pillar_lid_radius`` raise ``ValueError``."""
	# With width_y = 500e-6, SIDE_LEFT's own y-gap ((width_y - 2*margin)/3)
	# shrinks to ~93.3e-6, while 2 * pillar_lid_radius = 125e-6 > 93.3e-6.
	with pytest.raises(ValueError):
		MicrotissuePillarsGeometry(**_kwargs(width_y=500e-6))


def test_mesh_generation_flow(tmp_path: Path) -> None:
	r"""The mesh has 6 volume groups (3 gel + 3 pillar) and 15 surface groups, with the expected names."""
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
	r"""Fragmentation gives 15 volumes and preserves gel + leg + lid volume (rel. 1e-3)."""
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


def test_deform_is_the_inherited_no_op(tmp_path: Path) -> None:
	r"""``deform`` is not overridden: the base-class no-op, returning ``None``."""
	geom = MicrotissuePillarsGeometry(**_kwargs())
	opts = MeshOptions(PILLAR_RADIUS, 4 * PILLAR_RADIUS)
	generator = MicrotissuePillarsMeshGenerator(geom, opts, tmp_path)

	assert MicrotissuePillarsMeshGenerator.deform is MeshGenerator.deform
	assert generator.deform() is None


def test_no_lids_properties() -> None:
	r"""With ``create_lids=False``, shaft = pillar height and pillar boxes use ``pillar_radius``."""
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

	assert pillar_vol.x_max == pytest.approx(expected_x_max, rel=1e-12, abs=0.0)
	assert pillar_vol.z_max == pytest.approx(THICKNESS + geom.epsilon, rel=1e-12, abs=0.0)


def test_mesh_generation_flow_without_lids(tmp_path: Path) -> None:
	r"""With ``create_lids=False``, initialization still gives 15 OCC volumes."""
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
	r"""With ``create_lids=False``, TOP_GEL and the coplanar ``PILLAR_LID_TOP_CORE`` share no facet."""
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
