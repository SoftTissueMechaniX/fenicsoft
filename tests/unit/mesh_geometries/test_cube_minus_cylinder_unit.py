"""Unit tests for the CubeMinusCylinder geometry definition.

This module validates the geometric calculations for the cylindrical cut
and ensure identifiers are correctly mapped.
"""

import pytest

from rosaly_hydrogels.mesh_geometries.cube_minus_cylinder import CubeMinusCylinderGeometry, CubeMinusCylinderMarker


@pytest.fixture
def sample_geom() -> CubeMinusCylinderGeometry:
	"""Create a sample geometry: 10x10x10 cube with a central hole."""
	return CubeMinusCylinderGeometry(
		length=10.0,
		width=10.0,
		height=10.0,
		cyl_center=(5.0, 0.0, 5.0),
		cyl_vector=(0.0, 10.0, 0.0),
		cyl_radius=1.0,
		sleeve_radius=2.0,
	)


def test_cylinder_bounding_box_logic(sample_geom: CubeMinusCylinderGeometry) -> None:
	"""Verify the internal cylinder wall bounding box calculation."""
	ids = {m: ref for m, _dim, ref in sample_geom.identifiers}

	cyl_ref = ids[CubeMinusCylinderMarker.CYL_WALL]

	# The padding should be (1.0 + 2.0)/2 = 1.5 away from the center
	# Center is (5, y, 5). With radius 1.0 and pad at 1.5:
	assert cyl_ref.x_min < 5.0 - 1.0
	assert cyl_ref.x_max > 5.0 + 1.0
	assert cyl_ref.x_max < 5.0 + 2.0  # Must be smaller than sleeve


def test_markers_completeness(sample_geom: CubeMinusCylinderGeometry) -> None:
	"""Ensure all 8 markers are present in the identifiers."""
	markers = [m for m, _d, _r in sample_geom.identifiers]
	assert len(markers) == 8
	assert CubeMinusCylinderMarker.CYL_WALL in markers
	assert CubeMinusCylinderMarker.DOMAIN in markers


def test_cube_minus_cylinder_ref_lengths(sample_geom: CubeMinusCylinderGeometry) -> None:
	"""Verify that reference lengths match the cube dimensions."""
	# ref_lengths should return (length, width, height)
	assert sample_geom.ref_lengths == (10.0, 10.0, 10.0)
