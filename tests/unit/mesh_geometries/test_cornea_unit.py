"""Unit tests for cornea geometry and bicone math.

This module validates the biconic surface calculations and the
elliptical frustum geometry parameters.
"""

import pytest

from rosaly_hydrogels.mesh_geometries.cornea import Bicone, CorneaGeometry, CorneaMarker


@pytest.fixture
def standard_bicone() -> Bicone:
	"""Create a standard bicone for testing."""
	return Bicone(r_x=7.8, r_y=7.7, q_x=-0.25, q_y=-0.25)


def test_bicone_validation() -> None:
	"""Verify that invalid bicone parameters raise ValueError."""
	with pytest.raises(ValueError, match="strictly positive"):
		Bicone(r_x=0, r_y=7.8, q_x=0, q_y=0)

	with pytest.raises(ValueError, match="greater than -1"):
		Bicone(r_x=7.8, r_y=7.8, q_x=-1.5, q_y=0)


def test_bicone_get_z(standard_bicone: Bicone) -> None:
	"""Verify height calculation at the apex and a known point."""
	# At apex (0,0), z must be 0
	assert standard_bicone.get_z(0.0, 0.0) == 0.0

	# Check a symmetric point
	z_val = standard_bicone.get_z(1.0, 1.0)
	assert z_val > 0
	assert isinstance(z_val, float)


def test_cornea_geometry_ref_lengths() -> None:
	"""Verify that reference lengths are correctly identified."""
	b = Bicone(7.8, 7.8, 0, 0)
	geom = CorneaGeometry(bicone_bot=b, bicone_top=b, a0=5.0, b0=5.0, a1=6.0, b1=6.0, spacing=0.5)
	# ref_lengths: (min(a0, a1), min(b0, b1), spacing)
	assert geom.ref_lengths == (5.0, 5.0, 0.5)


def test_cornea_identifiers_structure() -> None:
	"""Ensure all required markers are present in the identifiers list."""
	b = Bicone(7.8, 7.8, 0, 0)
	geom = CorneaGeometry(b, b, 5, 5, 5, 5, 0.5)

	markers = [item[0] for item in geom.identifiers]
	assert CorneaMarker.BOTTOM in markers
	assert CorneaMarker.TOP in markers
	assert CorneaMarker.WALL in markers
	assert CorneaMarker.DOMAIN in markers


def test_cornea_geometry_validation() -> None:
	"""Verify that invalid cornea geometry parameters raise ValueError."""
	b = Bicone(7.8, 7.8, 0, 0)

	# Test non-positive radii (Line 212)
	with pytest.raises(ValueError, match="must be strictly positive"):
		CorneaGeometry(b, b, a0=0, b0=5, a1=5, b1=5, spacing=0.5)

	# Test non-positive spacing (Line 214)
	with pytest.raises(ValueError, match="spacing .* must be strictly positive"):
		CorneaGeometry(b, b, 5, 5, 5, 5, spacing=-1.0)
